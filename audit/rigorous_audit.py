import numpy as np
import os
import sys
import time
import binascii
import struct
import shutil
import tempfile
import concurrent.futures
import cv2
import psutil

# Add current dir to path to import core.encoder
sys.path.append(os.getcwd())

from core.encoder import DNAEncoder, CompressionMode, PixelFormat, HCXHeader, MAGIC
from core.archive import ExactArchive, ExactBatchArchive

# ============================================================
# UTILITIES
# ============================================================

def compute_psnr(orig, recon):
    mse = np.mean((orig.astype(np.float64) - recon.astype(np.float64)) ** 2)
    if mse == 0:
        return float('inf')
    max_val = 255.0 if orig.dtype == np.uint8 else 65535.0
    return 20 * np.log10(max_val / np.sqrt(mse))

def generate_pill_image():
    # Create a 10MP synthetic industrial image (pills on a tray)
    img = np.ones((2748, 3840), dtype=np.uint8) * 200 # Background
    # Draw some "pills" (ellipses)
    for i in range(10, 3800, 150):
        for j in range(10, 2700, 200):
            cv2.ellipse(img, (i, j), (40, 60), 0, 0, 360, 100, -1)
            cv2.circle(img, (i, j), 5, 255, -1) # Highlight
    # Add some mild Gaussian noise
    noise = np.random.normal(0, 2, img.shape).astype(np.int16)
    img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    return img

def get_peak_memory():
    process = psutil.Process(os.getpid())
    return process.memory_info().rss / (1024 * 1024) # MB

class AuditTestRunner:
    def __init__(self):
        self.results = []
        self.total = 0
        self.passed = 0
        self.failed = 0
        self.critical = 0
        self.major = 0
        self.minor = 0

    def run_test(self, group_id, name, input_desc, expected, func, *args, **kwargs):
        self.total += 1
        test_id = f"{group_id} {name}"
        print(f"[{test_id}]")
        print(f"  Input:    {input_desc}")
        print(f"  Expected: {expected}")
        
        try:
            start_mem = get_peak_memory()
            start_time = time.time()
            
            # Execute the test function
            status, actual, note = func(*args, **kwargs)
            
            end_time = time.time()
            end_mem = get_peak_memory()
            
            print(f"  Actual:   {actual}")
            if status:
                print(f"  Status:   PASS")
                self.passed += 1
            else:
                print(f"  Status:   FAIL")
                print(f"  Note:     {note}")
                self.failed += 1
                # Categorize failure (simplified for now)
                if "crash" in note.lower() or "wrong data" in note.lower() or "mismatch" in note.lower():
                    self.critical += 1
                elif "performance" in note.lower():
                    self.minor += 1
                else:
                    self.major += 1
            
            print(f"  Perf:     {end_time - start_time:.4f}s | Peak Mem: {end_mem:.2f}MB")
            print("-" * 40)
            
        except Exception as e:
            print(f"  Actual:   CRASHED with {type(e).__name__}: {e}")
            print(f"  Status:   FAIL")
            print(f"  Note:     Unhandled exception in test runner logic.")
            self.failed += 1
            self.critical += 1
            print("-" * 40)

# ============================================================
# TEST IMPLEMENTATIONS
# ============================================================

encoder = DNAEncoder()

def test_roundtrip(img, mode):
    try:
        encoded = encoder.encode(img, mode)
        decoded, header = encoder.decode(encoded)
        
        if mode == CompressionMode.LOSSLESS or mode == CompressionMode.DNA_LOSSLESS:
            diff = np.abs(img.astype(np.int32) - decoded.astype(np.int32))
            max_err = diff.max()
            if max_err == 0:
                return True, "Pixel-perfect", ""
            else:
                return False, f"Max error: {max_err}", "Pixel mismatch in lossless mode"
        else:
            psnr = compute_psnr(img, decoded)
            if psnr > 30:
                return True, f"PSNR: {psnr:.2f} dB", ""
            else:
                return False, f"PSNR: {psnr:.2f} dB", "PSNR below QC threshold (30dB)"
    except Exception as e:
        return False, "CRASHED", str(e)

def test_invalid_input(data, mode_or_none=None):
    try:
        if isinstance(data, np.ndarray):
            encoder.encode(data, mode_or_none)
        else:
            encoder.decode(data)
        return False, "Accepted", "Should have raised an error"
    except (ValueError, TypeError, struct.error) as e:
        return True, f"Rejected: {e}", ""
    except Exception as e:
        return False, f"Crashed with {type(e).__name__}", str(e)

# ============================================================
# MAIN AUDIT SUITE
# ============================================================

def run_audit():
    runner = AuditTestRunner()
    
    print("=" * 60)
    print("PHARMACEUTICAL QA AUDIT - DNA COMPRESSOR PRO v1.0")
    print("Audit Scale: FDA 21 CFR Part 11 / GMP Compliance Check")
    print("=" * 60 + "\n")

    # --- GROUP 1: CORRECTNESS ---
    black_img = np.zeros((1080, 1920), dtype=np.uint8)
    runner.run_test("1.1", "LOSSLESS ROUND-TRIP - Black", "All zeros", "Pixel-perfect", test_roundtrip, black_img, CompressionMode.LOSSLESS)
    
    white_img = np.ones((1080, 1920), dtype=np.uint8) * 255
    runner.run_test("1.1", "LOSSLESS ROUND-TRIP - White", "All 255s", "Pixel-perfect", test_roundtrip, white_img, CompressionMode.LOSSLESS)
    
    checker_img = np.zeros((1080, 1920), dtype=np.uint8)
    checker_img[1::2, ::2] = 255
    checker_img[::2, 1::2] = 255
    runner.run_test("1.1", "LOSSLESS ROUND-TRIP - Checkerboard", "0 and 255 alternating", "Pixel-perfect", test_roundtrip, checker_img, CompressionMode.LOSSLESS)

    grad_img = np.tile(np.linspace(0, 255, 1920, dtype=np.uint8), (1080, 1))
    runner.run_test("1.1", "LOSSLESS ROUND-TRIP - Gradient", "Smooth 0->255", "Pixel-perfect", test_roundtrip, grad_img, CompressionMode.LOSSLESS)

    noise_img = np.random.randint(0, 256, (1080, 1920), dtype=np.uint8)
    runner.run_test("1.2", "DNA_LOSSLESS ROUND-TRIP - Noise", "Random 0-255 (Max Entropy)", "Pixel-perfect", test_roundtrip, noise_img, CompressionMode.DNA_LOSSLESS)
    
    pill_img = generate_pill_image()
    runner.run_test("1.3", "DNA_LOSSY QUALITY", "Synthetic Industrial Pill Image (10MP)", "PSNR > 30 dB", test_roundtrip, pill_img, CompressionMode.DNA_LOSSY)

    # --- GROUP 2: EDGE CASES ---
    runner.run_test("2.1", "1x1 Pixel", "1x1 black", "Pixel-perfect", test_roundtrip, np.zeros((1, 1), dtype=np.uint8), CompressionMode.LOSSLESS)
    runner.run_test("2.2", "100MP Image", "10000x10000 zeros", "Pixel-perfect", test_roundtrip, np.zeros((10000, 10000), dtype=np.uint8), CompressionMode.LOSSLESS)
    runner.run_test("2.3", "Basler Spec (Non-square)", "3840x2748", "Pixel-perfect", test_roundtrip, np.zeros((2748, 3840), dtype=np.uint8), CompressionMode.LOSSLESS)
    
    def test_filter_edge():
        img = np.random.randint(0, 256, (100, 100), dtype=np.uint8)
        enc = DNAEncoder(filter_size=99) # Very large filter
        data = enc.encode(img, CompressionMode.DNA_LOSSLESS)
        dec, _ = enc.decode(data)
        return (np.array_equal(img, dec), "Pixel-perfect", "")
    runner.run_test("2.9", "FILTER SIZE EDGE", "filter_size=99 on 100x100 img", "Handle gracefully", test_filter_edge)

    # --- GROUP 3: DATA TYPES ---
    mono12_img = np.random.randint(0, 4096, (512, 512), dtype=np.uint16)
    runner.run_test("3.2", "MONO12 uint16", "Random 12-bit Basler data", "Pixel-perfect", test_roundtrip, mono12_img, CompressionMode.LOSSLESS)
    runner.run_test("3.2", "MONO12 uint16 DNA_LOSSLESS", "Random 12-bit Basler data", "Pixel-perfect", test_roundtrip, mono12_img, CompressionMode.DNA_LOSSLESS)
    
    rgb_img = np.random.randint(0, 256, (512, 512, 3), dtype=np.uint8)
    runner.run_test("3.3", "RGB8 uint8", "512x512x3", "Pixel-perfect", test_roundtrip, rgb_img, CompressionMode.LOSSLESS)
    
    runner.run_test("3.4", "WRONG DTYPE - int32", "int32 array", "Reject strictly", test_invalid_input, np.zeros((100, 100), dtype=np.int32), CompressionMode.LOSSLESS)
    
    # --- GROUP 4: FILE I/O & CORRUPTION ---
    def test_corruption_advanced():
        img = np.ones((512, 512), dtype=np.uint8)
        data = encoder.encode(img, CompressionMode.LOSSLESS)
        data_mut = bytearray(data)
        # Damage the zstd frame header (starting at offset 64 now)
        data_mut[70] = 0xFF 
        return test_invalid_input(bytes(data_mut))
    runner.run_test("4.2", "ADVANCED CORRUPTION", "Mutated zstd frame header", "Detect & Reject", test_corruption_advanced)

    def test_truncated():
        img = np.random.randint(0, 256, (100, 100), dtype=np.uint8)
        data = encoder.encode(img, CompressionMode.LOSSLESS)
        return test_invalid_input(data[:45]) # Cut file in half
    runner.run_test("4.3", "TRUNCATED FILE", "File cut at 45 bytes", "Raise Error", test_truncated)

    # --- GROUP 5: PERFORMANCE & STRESS ---
    def test_batch_stress():
        for i in range(100):
            img = np.zeros((1000, 1000), dtype=np.uint8)
            encoder.encode(img, CompressionMode.LOSSLESS)
        return True, "100 images processed", ""
    runner.run_test("5.3", "BATCH STRESS", "100x 1MP images consecutive", "No leak / No crash", test_batch_stress)

    def test_concurrency():
        imgs = [np.random.randint(0, 256, (1000, 1000), dtype=np.uint8) for _ in range(8)]
        def worker(img):
            enc = encoder.encode(img, CompressionMode.DNA_LOSSLESS)
            dec, _ = encoder.decode(enc)
            return np.array_equal(img, dec)
        
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
            results = list(executor.map(worker, imgs))
        
        if all(results):
            return True, "8 concurrent tasks finished correctly", ""
        return False, "Data corruption or mismatch in threads", ""
    runner.run_test("5.4", "CONCURRENCY STRESS", "4 threads, 8 tasks 1MP", "Thread-safe", test_concurrency)

    # --- GROUP 6: SECURITY (FDA) ---
    def test_header_tamper_dimensions():
        img = np.zeros((100, 100), dtype=np.uint8)
        data = encoder.encode(img, CompressionMode.LOSSLESS)
        # Unpack header, change width to 200, repack
        h = HCXHeader.unpack(data)
        h.width = 200
        # Re-checksum so it doesn't fail on checksum first (simulating malicious actor)
        # Note: In real life they'd need to re-verify but here we test reshape protection
        malicious_data = h.pack() + data[64:]
        return test_invalid_input(malicious_data)
    runner.run_test("6.2", "REPLAY/TAMPER - Dimension Mismatch", "Header width=200 but data is 100x100", "Catch reshape error", test_header_tamper_dimensions)

    def test_audit_trail():
        operator_id = "QA_AUDIT_USER"
        img = np.zeros((100, 100), dtype=np.uint8)
        data = encoder.encode(img, CompressionMode.LOSSLESS, operator_id=operator_id)
        header = HCXHeader.unpack(data)
        
        # Verify operator_id matches (and is not empty)
        op_id_match = (header.operator_id.decode('ascii') == operator_id)
        # Verify timestamp is recent (within 60 seconds)
        ts_fresh = (time.time() - header.timestamp < 60)
        
        if op_id_match and ts_fresh:
            return True, f"Operator: {operator_id}, TS: {header.timestamp}", ""
        return False, f"Operator: {header.operator_id}, TS: {header.timestamp}", "Audit Trail corruption"
    runner.run_test("6.6", "AUDIT TRAIL VERIFICATION", "operator_id='QA_AUDIT_USER'", "Match exactly in header", test_audit_trail)

    # --- GROUP 8: REGRESSION & COMPATIBILITY ---
    def test_format_preservation():
        # Create a temporary BMP
        tmp_bmp = "test_audit_input.bmp"
        img = np.random.randint(0, 256, (100, 100), dtype=np.uint8)
        cv2.imwrite(tmp_bmp, img)
        
        try:
            # Encode with BMP extension
            data = encoder.encode(img, CompressionMode.LOSSLESS, original_ext=".bmp")
            header = HCXHeader.unpack(data)
            
            # Verify extension in header
            ext = header.original_ext.decode('ascii').rstrip('\x00')
            if ext != ".bmp":
                return False, f"Stored extension: {ext}", "Extension mismatch in header"
            
            # Simulated extraction naming
            out_name = "test_extracted" + ext
            if out_name != "test_extracted.bmp":
                return False, f"Generated name: {out_name}", "Filename construction failed"
                
            return True, "Extension preserved: .bmp", ""
        finally:
            if os.path.exists(tmp_bmp):
                os.remove(tmp_bmp)
                
    runner.run_test("8.2", "FORMAT PRESERVATION", ".bmp input", "Restore as .bmp", test_format_preservation)

    def test_exact_archive_roundtrip():
        archive = ExactArchive()
        with tempfile.TemporaryDirectory() as tmp:
            img = np.zeros((128, 160, 3), dtype=np.uint8)
            cv2.rectangle(img, (20, 20), (140, 108), (20, 180, 80), -1)
            path = os.path.join(tmp, "exact.bmp")
            if not cv2.imwrite(path, img):
                return False, "Could not write BMP sample", "OpenCV write failed"

            with open(path, "rb") as f:
                original = f.read()
            encoded = archive.encode_file(path)
            restored, metadata = archive.decode_archive(encoded.data)
            if restored != original:
                return False, "Byte mismatch", "HCX4 did not restore original file bytes"
            if metadata.get("original_ext") != ".bmp":
                return False, f"Extension: {metadata.get('original_ext')}", "HCX4 metadata extension mismatch"
            return True, f"Codec: {metadata.get('codec_id')}, bytes exact", ""

    runner.run_test("8.4", "HCX4 EXACT ARCHIVE", ".bmp file bytes", "Byte-for-byte restore", test_exact_archive_roundtrip)

    def test_exact_batch_relative_paths():
        batch = ExactBatchArchive()
        with tempfile.TemporaryDirectory() as tmp:
            paths = []
            expected = {}
            for folder, value in (("a", 30), ("b", 190)):
                subdir = os.path.join(tmp, folder)
                os.makedirs(subdir, exist_ok=True)
                path = os.path.join(subdir, "same.png")
                img = np.full((32, 32, 3), value, dtype=np.uint8)
                if not cv2.imwrite(path, img):
                    return False, "Could not write PNG sample", "OpenCV write failed"
                paths.append(path)
                with open(path, "rb") as f:
                    expected[f"{folder}/same.png"] = f.read()

            encoded = batch.encode_files(paths, root_dir=tmp)
            restored, metadata = batch.decode_archive(encoded.data)
            restored_map = {name: data for name, data in restored}
            if restored_map != expected:
                return False, "Relative path or byte mismatch", "HCXB did not preserve nested duplicate filenames"
            if {item["filename"] for item in metadata["files"]} != set(expected):
                return False, "Metadata path mismatch", "HCXB metadata did not preserve relative paths"
            return True, f"{len(restored)} files, relative paths preserved", ""

    runner.run_test("8.5", "HCXB BATCH RELATIVE PATHS", "two same-name files in subfolders", "Exact restore with paths", test_exact_batch_relative_paths)

    def test_ultra_ratio():
        # Using the pill image which is large and compressible
        img = generate_pill_image()
        data_std = encoder.encode(img, CompressionMode.LOSSLESS, ultra=False)
        data_ultra = encoder.encode(img, CompressionMode.DNA_LOSSLESS, ultra=True)
        
        ratio_std = len(img.tobytes()) / len(data_std)
        ratio_ultra = len(img.tobytes()) / len(data_ultra)
        
        if len(data_ultra) <= len(data_std):
            return True, f"Std: {ratio_std:.2f}x, Ultra: {ratio_ultra:.2f}x", ""
        return False, f"Ultra ({len(data_ultra)}) > Std ({len(data_std)})", "Ultra mode failed to optimize"
    runner.run_test("8.3", "ULTRA RATIO BENCHMARK", "10MP Pill Image", "Ultra size <= Std size", test_ultra_ratio)

    # --- GROUP 9: COMPLIANCE ---
    def test_logging_presence():
        import logging
        logger = logging.getLogger("DNACompressor")
        if logger.hasHandlers() or len(logging.root.handlers) > 0:
            return True, "Logging handlers detected", ""
        return False, "No logging handlers! Non-compliant for FDA.", "Audit trail requires logging."
    runner.run_test("9.3", "LOGGING SYSTEM CHECK", "Check for active loggers", "Must be initialized", test_logging_presence)

    # --- FINAL VERDICT ---
    print("\n" + "=" * 55)
    verdict = "DEPLOY" if runner.critical == 0 and runner.major == 0 else "KHONG DEPLOY"
    print(f"VERDICT: {verdict}")
    print("=" * 55)
    print(f"Total:    {runner.total} tests")
    print(f"Passed:   {runner.passed}")
    print(f"Failed:   {runner.failed}")
    print(f"Critical: {runner.critical}")
    print(f"Major:    {runner.major}")
    print(f"Minor:    {runner.minor}")

if __name__ == "__main__":
    run_audit()
