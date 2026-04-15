import numpy as np
import os
import struct
import binascii
from core.encoder import DNAEncoder, HCXHeader, CompressionMode, PixelFormat, MAGIC

def run_adversarial_tests():
    print("🚀 Starting Adversarial Tests for DNAEncoder...\n")
    encoder = DNAEncoder()
    os.makedirs("adversarial_tmp", exist_ok=True)
    
    tests = [
        ("Empty File", b""),
        ("Short Header", b"HCX1" + b"\x00" * 10),
        ("Invalid Magic", b"FAKE" + b"\x01" * 26),
        ("Huge Resolution (OOM Trap)", generate_huge_header()),
        ("Truncated Payload", generate_truncated_payload(encoder)),
        ("Tampered Data (Checksum Trap)", generate_tampered_data(encoder)),
    ]
    
    passed = 0
    total = len(tests)
    
    for name, data in tests:
        print(f"Testing: {name}...", end=" ")
        try:
            # We expect these to FAIL gracefully with an exception
            # If they don't fail, or if they crash the process, that's a BUG
            img, header = encoder.decode(data)
            print("❌ FAILED (Should have raised an error but didn't)")
        except Exception as e:
            # Check if it's a "clean" error or a messy one
            error_msg = str(e)
            if "unpack" in error_msg or "reshape" in error_msg or "zstd" in error_msg:
                 print(f"✅ CAUGHT (Raw Error: {error_msg})")
            else:
                 print(f"✅ CAUGHT (Sanitized Error: {error_msg})")
            passed += 1
            
    print(f"\nSummary: {passed}/{total} tests handled without crashing.")
    if passed < total:
        print("⚠️ Some cases were not caught or raised unexpected errors.")

def generate_huge_header():
    # Header with 1Mx1M resolution
    h = HCXHeader(width=1000000, height=1000000, mode=CompressionMode.LOSSLESS)
    return h.pack() + b"dummy data"

def generate_truncated_payload(encoder):
    img = np.zeros((100, 100), dtype=np.uint8)
    data = encoder.encode(img, CompressionMode.LOSSLESS)
    return data[:40] # Truncate mid-payload

def generate_tampered_data(encoder):
    img = np.ones((100, 100), dtype=np.uint8)
    data = encoder.encode(img, CompressionMode.LOSSLESS)
    # Header is bytes 0-30. Byte 17-21 is checksum (approx, depends on pack string)
    # Checksum is at index 11 in fields list, pack format '<4sBBBIIBBBIII'
    # Field 0: 4, 1: 1, 2: 1, 3: 1, 4: 4, 5: 4, 6: 1, 7: 1, 8: 1, 9: 4 (checksum)
    # Checksum starts at byte 4+1+1+1+4+4+1+1+1 = 18
    data_list = list(data)
    data_list[18] = (data_list[18] + 1) % 256 # Flip one byte in checksum
    return bytes(data_list)

if __name__ == "__main__":
    run_adversarial_tests()
