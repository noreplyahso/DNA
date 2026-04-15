import numpy as np
import struct
import zstandard as zstd
import time
import os
import binascii
from enum import IntEnum
from dataclasses import dataclass
from typing import Tuple, Optional
import cv2
import logging

# ============================================================
# LOGGING SETUP
# ============================================================
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger("DNACompressor")
MAX_DECODE_BYTES = 4 * 1024 * 1024 * 1024


def _zstd_decompress_unknown_size_exact(decompressor, data: bytes, expected_size: int) -> bytes:
    obj = decompressor.decompressobj()
    chunks = []
    total = 0

    for offset in range(len(data)):
        try:
            chunk = obj.decompress(data[offset:offset + 1])
        except zstd.ZstdError as e:
            raise ValueError(f"Invalid Zstd frame: {e}") from e
        if chunk:
            total += len(chunk)
            if total > expected_size:
                raise ValueError(f"Zstd frame output exceeds expected size: {expected_size}")
            chunks.append(chunk)
        if obj.unconsumed_tail:
            raise ValueError("Zstd frame has unconsumed compressed data")
        if obj.eof:
            if obj.unused_data or offset + 1 != len(data):
                raise ValueError("Zstd frame has trailing compressed data")
            break

    if not obj.eof:
        raise ValueError("Truncated Zstd frame")
    return b"".join(chunks)


def _zstd_decompress_exact(data: bytes, expected_size: int = None) -> bytes:
    """Decompress exactly one Zstd frame and reject trailing data."""
    if expected_size is not None and expected_size > MAX_DECODE_BYTES:
        raise ValueError(f"Expected decompressed size exceeds safety cap: {expected_size}")

    decompressor = zstd.ZstdDecompressor()
    if expected_size is None:
        try:
            return decompressor.decompress(data, allow_extra_data=False)
        except zstd.ZstdError as e:
            raise ValueError(f"Invalid Zstd frame: {e}") from e

    try:
        params = zstd.get_frame_parameters(data)
    except zstd.ZstdError as e:
        raise ValueError(f"Invalid Zstd frame: {e}") from e
    if params.content_size not in (zstd.CONTENTSIZE_UNKNOWN, zstd.CONTENTSIZE_ERROR):
        if params.content_size > expected_size:
            raise ValueError(
                f"Zstd frame output exceeds expected size: expected {expected_size}, frame declares {params.content_size}"
            )
        try:
            result = decompressor.decompress(data, allow_extra_data=False)
        except zstd.ZstdError as e:
            raise ValueError(f"Invalid Zstd frame: {e}") from e
        if len(result) > expected_size:
            raise ValueError(f"Zstd frame output exceeds expected size: {expected_size}")
    else:
        result = _zstd_decompress_unknown_size_exact(decompressor, data, expected_size)

    if len(result) != expected_size:
        raise ValueError(f"Decompressed size mismatch: expected {expected_size}, got {len(result)}")
    return result

# ============================================================
# CONSTANTS & ENUMS
# ============================================================

MAGIC = b"HCX1"
VERSION = 3

class CompressionMode(IntEnum):
    LOSSLESS = 0       
    DNA_LOSSY = 1      
    DNA_LOSSLESS = 2   

class PixelFormat(IntEnum):
    MONO8 = 0          
    MONO12 = 1         
    RGB8 = 2           
    RGBA8 = 3          

# ============================================================
# DATA CLASSES
# ============================================================

@dataclass
class HCXHeader:
    magic: bytes = MAGIC
    version: int = VERSION
    mode: int = CompressionMode.DNA_LOSSY
    pixel_format: int = PixelFormat.MONO8
    width: int = 0
    height: int = 0
    channels: int = 1
    filter_size: int = 5
    zstd_level: int = 9
    checksum: int = 0
    structure_size: int = 0
    noise_size: int = 0
    timestamp: int = 0         # Audit: Unix timestamp
    operator_id: bytes = b""    # Audit: Max 16 chars
    original_ext: bytes = b""   # Metadata: Max 8 chars
    flags: int = 0             # 0: Standard, 1: Adaptive Winner
    
    def pack(self) -> bytes:
        # Pad operator_id to 16 bytes
        op_id = self.operator_id[:16].ljust(16, b'\x00')
        # Pad original_ext to 8 bytes
        ext = self.original_ext[:8].ljust(8, b'\x00')
        return struct.pack(
            '<4sBBBBIIBBBBIIIQ16s8s',
            self.magic,
            self.version,
            self.mode,
            self.pixel_format,
            self.flags,
            self.width,
            self.height,
            self.channels,
            self.filter_size,
            self.zstd_level,
            0, # Padding
            self.checksum,
            self.structure_size,
            self.noise_size,
            self.timestamp,
            op_id,
            ext
        )
    
    @classmethod
    def unpack(cls, data: bytes) -> 'HCXHeader':
        # Header size is 64 bytes
        if len(data) < 64:
            raise ValueError(f"Invalid HCX data: header too short ({len(data)}/64 bytes)")
            
        try:
            fields = struct.unpack('<4sBBBBIIBBBBIIIQ16s8s', data[:64])
        except struct.error as e:
            raise ValueError(f"Corrupt HCX header: {e}")

        h = cls()
        h.magic = fields[0]
        h.version = fields[1]
        h.mode = fields[2]
        h.pixel_format = fields[3]
        h.flags = fields[4]
        h.width = fields[5]
        h.height = fields[6]
        h.channels = fields[7]
        h.filter_size = fields[8]
        h.zstd_level = fields[9]
        # fields[10] is padding
        h.checksum = fields[11]
        h.structure_size = fields[12]
        h.noise_size = fields[13]
        h.timestamp = fields[14]
        h.operator_id = fields[15].rstrip(b'\x00')
        h.original_ext = fields[16].rstrip(b'\x00')
        
        # Validation
        if h.magic != MAGIC:
            raise ValueError(f"Invalid HCX magic: {h.magic.hex()} (expected {MAGIC.hex()})")
        
        if h.version > VERSION:
            logger.warning(f"File version {h.version} is higher than engine version {VERSION}")
        
        if h.width == 0 or h.height == 0 or h.width > 20000 or h.height > 20000:
            raise ValueError(f"Invalid image dimensions in HCX header: {h.width}x{h.height}")
            
        if h.width * h.height > 100_000_000: # 100MP limit
            raise ValueError(f"Image resolution exceeds 100MP limit: {h.width}x{h.height}")

        if h.mode not in {mode.value for mode in CompressionMode}:
            raise ValueError(f"Invalid HCX compression mode: {h.mode}")
        if h.pixel_format not in {fmt.value for fmt in PixelFormat}:
            raise ValueError(f"Invalid HCX pixel format: {h.pixel_format}")
        if h.pixel_format in (PixelFormat.MONO8, PixelFormat.MONO12) and h.channels != 1:
            raise ValueError(f"Invalid HCX channel count for mono image: {h.channels}")
        if h.pixel_format == PixelFormat.RGB8 and h.channels != 3:
            raise ValueError(f"Invalid HCX channel count for RGB image: {h.channels}")
        if h.pixel_format == PixelFormat.RGBA8 and h.channels != 4:
            raise ValueError(f"Invalid HCX channel count for RGBA image: {h.channels}")
            
        return h

# ============================================================
# CORE ENGINE
# ============================================================

class DNAEncoder:
    def __init__(self, filter_size: int = 5, zstd_level: int = 9):
        if filter_size <= 0 or filter_size % 2 == 0:
            raise ValueError("filter_size must be a positive odd integer")
        self.filter_size = filter_size
        self.zstd_level = zstd_level

    @staticmethod
    def _dtype_modulus(dtype: np.dtype) -> int:
        return 1 << (np.dtype(dtype).itemsize * 8)

    def _extract_structure(self, image: np.ndarray) -> np.ndarray:
        # cv2.medianBlur is significantly faster (~400x) than scipy.ndimage.median_filter
        return cv2.medianBlur(image, self.filter_size)

    def _compute_noise(self, image: np.ndarray, structure: np.ndarray) -> np.ndarray:
        # Preserve the source bit depth so DNA lossless round-trips work for uint8 and uint16 data.
        modulus = self._dtype_modulus(image.dtype)
        noise = (image.astype(np.int64) - structure.astype(np.int64)) % modulus
        return noise.astype(image.dtype)

    def _checksum(self, image: np.ndarray) -> int:
        return binascii.crc32(image.tobytes()) & 0xFFFFFFFF

    def _choose_best_strategy(self, image: np.ndarray, zstd_lvl: int) -> CompressionMode:
        """Benchmarks a 256x256 center patch to pick the best lossless strategy."""
        h, w = image.shape[:2]
        ph, pw = min(h, 256), min(w, 256)
        patch = image[h//2 - ph//2 : h//2 + ph//2, w//2 - pw//2 : w//2 + pw//2]
        
        compressor = zstd.ZstdCompressor(level=zstd_lvl)
        
        # Strategy 1: Standard
        s1_size = len(compressor.compress(patch.tobytes()))
        
        # Strategy 2: DNA
        struct = self._extract_structure(patch)
        noise = self._compute_noise(patch, struct)
        s2_size = len(compressor.compress(struct.tobytes())) + len(compressor.compress(noise.tobytes()))
        
        return CompressionMode.DNA_LOSSLESS if s2_size < s1_size else CompressionMode.LOSSLESS

    def _detect_pixel_format(self, image: np.ndarray) -> PixelFormat:
        if image.dtype == np.uint8:
            if image.ndim == 2:
                return PixelFormat.MONO8
            elif image.ndim == 3 and image.shape[2] == 3:
                return PixelFormat.RGB8
            elif image.ndim == 3 and image.shape[2] == 4:
                return PixelFormat.RGBA8
        elif image.dtype == np.uint16:
            if image.ndim == 2:
                return PixelFormat.MONO12
        raise ValueError(f"Unsupported image format: dtype={image.dtype}")

    def encode(self, image: np.ndarray, mode: CompressionMode, operator_id: str = "SYS_001", original_ext: str = ".png", ultra: bool = False) -> bytes:
        # For Ultra mode, we force level 22
        zstd_lvl = 22 if ultra else self.zstd_level
        compressor = zstd.ZstdCompressor(level=zstd_lvl, threads=-1) # Use multi-threading
        
        h, w = image.shape[:2]
        channels = 1 if image.ndim == 2 else image.shape[2]
        pixel_fmt = self._detect_pixel_format(image)
        checksum = self._checksum(image)
        timestamp = int(time.time())
        op_id_bytes = operator_id.encode('ascii', 'ignore')[:16]
        ext_bytes = original_ext.encode('ascii', 'ignore')[:8]

        # Adaptive Strategy Selection for Lossless
        effective_mode = mode
        flags = 0
        if ultra and mode == CompressionMode.DNA_LOSSLESS:
            effective_mode = self._choose_best_strategy(image, zstd_lvl)
            flags = 1 if effective_mode == CompressionMode.DNA_LOSSLESS else 0

        if effective_mode == CompressionMode.LOSSLESS:
            payload = compressor.compress(image.tobytes())
            header = HCXHeader(
                version=VERSION, mode=effective_mode, pixel_format=pixel_fmt, flags=flags,
                width=w, height=h, channels=channels, filter_size=0, zstd_level=zstd_lvl,
                checksum=checksum, structure_size=len(payload), noise_size=0,
                timestamp=timestamp, operator_id=op_id_bytes, original_ext=ext_bytes
            )
            return header.pack() + payload

        elif mode == CompressionMode.DNA_LOSSY:
            structure = self._extract_structure(image)
            payload = compressor.compress(structure.tobytes())
            # For lossy, checksum should be of the saved structure to allow verification
            struct_checksum = self._checksum(structure)
            header = HCXHeader(
                version=VERSION, mode=mode, pixel_format=pixel_fmt, flags=flags,
                width=w, height=h, channels=channels, filter_size=self.filter_size, 
                zstd_level=zstd_lvl, checksum=struct_checksum, structure_size=len(payload), 
                noise_size=0, timestamp=timestamp, operator_id=op_id_bytes, original_ext=ext_bytes
            )
            return header.pack() + payload

        elif mode == CompressionMode.DNA_LOSSLESS:
            structure = self._extract_structure(image)
            noise = self._compute_noise(image, structure)
            struct_compressed = compressor.compress(structure.tobytes())
            noise_compressed = compressor.compress(noise.tobytes())
            header = HCXHeader(
                version=VERSION, mode=mode, pixel_format=pixel_fmt, flags=flags,
                width=w, height=h, channels=channels, filter_size=self.filter_size,
                zstd_level=zstd_lvl, checksum=checksum, structure_size=len(struct_compressed), 
                noise_size=len(noise_compressed), timestamp=timestamp, operator_id=op_id_bytes, 
                original_ext=ext_bytes
            )
            return header.pack() + struct_compressed + noise_compressed
        
        raise ValueError("Invalid compression mode")

    def decode(self, data: bytes) -> Tuple[np.ndarray, HCXHeader]:
        header = HCXHeader.unpack(data)
        offset = 64 # Updated header offset v1.2
        h, w, ch = header.height, header.width, header.channels
        dtype = np.uint16 if header.pixel_format == PixelFormat.MONO12 else np.uint8
        
        # Determine shape based on channels and pixel format
        if header.pixel_format == PixelFormat.MONO8 or header.pixel_format == PixelFormat.MONO12:
            shape = (h, w)
        else:
            shape = (h, w, ch)

        expected_raw_size = int(np.prod(shape)) * np.dtype(dtype).itemsize

        try:
            if header.mode == CompressionMode.LOSSLESS:
                if header.noise_size != 0 or header.structure_size != len(data) - offset:
                    raise ValueError("Invalid HCX lossless payload sizes")
                raw = _zstd_decompress_exact(data[offset:], expected_raw_size)
                image = np.frombuffer(raw, dtype=dtype).reshape(shape)
            
            elif header.mode == CompressionMode.DNA_LOSSY:
                if header.noise_size != 0 or offset + header.structure_size != len(data):
                    raise ValueError("Invalid HCX lossy payload sizes")
                raw = _zstd_decompress_exact(data[offset:offset + header.structure_size], expected_raw_size)
                image = np.frombuffer(raw, dtype=dtype).reshape(shape)
            
            elif header.mode == CompressionMode.DNA_LOSSLESS:
                if offset + header.structure_size + header.noise_size != len(data):
                    raise ValueError("Invalid HCX DNA lossless payload sizes")
                struct_raw = _zstd_decompress_exact(data[offset:offset + header.structure_size], expected_raw_size)
                structure = np.frombuffer(struct_raw, dtype=dtype).reshape(shape)
                
                noise_offset = offset + header.structure_size
                noise_raw = _zstd_decompress_exact(data[noise_offset:noise_offset + header.noise_size], expected_raw_size)
                noise = np.frombuffer(noise_raw, dtype=dtype).reshape(shape)
                
                modulus = self._dtype_modulus(dtype)
                recon = (structure.astype(np.uint32) + noise.astype(np.uint32)) % modulus
                image = recon.astype(dtype)
            else:
                raise ValueError(f"Unknown compression mode: {header.mode}")
        except zstd.ZstdError as e:
            raise ValueError(f"Decompression failed: {e}")
        except ValueError as e:
            if "reshape" in str(e):
                raise ValueError(f"Data corruption: Decompressed size does not match header dimensions {w}x{h}")
            raise e
        except Exception as e:
            raise ValueError(f"Unexpected error during decoding: {e}")

        # Verification
        current_checksum = self._checksum(image)
        if current_checksum != header.checksum:
            raise ValueError(f"Checksum mismatch! Data may be corrupted or tampered with. "
                             f"(Expected: {header.checksum:08X}, Got: {current_checksum:08X})")
        
        return image, header

    @staticmethod
    def read_image(path: str) -> np.ndarray:
        # Support common formats
        img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        if img is None:
            raise ValueError(f"Could not read image: {path}")
        return img

    @staticmethod
    def write_image(path: str, image: np.ndarray):
        if not cv2.imwrite(path, image):
            raise ValueError(f"Could not write image: {path}")
