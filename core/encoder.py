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

# ============================================================
# CONSTANTS & ENUMS
# ============================================================

MAGIC = b"HCX1"
VERSION = 2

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
    original_ext: bytes = b""   # Metadata: Max 10 chars (e.g. .bmp, .tiff)
    
    def pack(self) -> bytes:
        # Pad operator_id to 16 bytes
        op_id = self.operator_id[:16].ljust(16, b'\x00')
        # Pad original_ext to 10 bytes
        ext = self.original_ext[:10].ljust(10, b'\x00')
        return struct.pack(
            '<4sBBBIIBBBIIIQ16s10s',
            self.magic,
            self.version,
            self.mode,
            self.pixel_format,
            self.width,
            self.height,
            self.channels,
            self.filter_size,
            self.zstd_level,
            self.checksum,
            self.structure_size,
            self.noise_size,
            self.timestamp,
            op_id,
            ext
        )
    
    @classmethod
    def unpack(cls, data: bytes) -> 'HCXHeader':
        # Header size is now 64 bytes
        if len(data) < 64:
            raise ValueError(f"Invalid HCX data: header too short ({len(data)}/64 bytes)")
            
        try:
            fields = struct.unpack('<4sBBBIIBBBIIIQ16s10s', data[:64])
        except struct.error as e:
            raise ValueError(f"Corrupt HCX header: {e}")

        h = cls()
        h.magic = fields[0]
        h.version = fields[1]
        h.mode = fields[2]
        h.pixel_format = fields[3]
        h.width = fields[4]
        h.height = fields[5]
        h.channels = fields[6]
        h.filter_size = fields[7]
        h.zstd_level = fields[8]
        h.checksum = fields[9]
        h.structure_size = fields[10]
        h.noise_size = fields[11]
        h.timestamp = fields[12]
        h.operator_id = fields[13].rstrip(b'\x00')
        h.original_ext = fields[14].rstrip(b'\x00')
        
        # Validation
        if h.magic != MAGIC:
            raise ValueError(f"Invalid HCX magic: {h.magic.hex()} (expected {MAGIC.hex()})")
        
        if h.version > VERSION:
            logger.warning(f"File version {h.version} is higher than engine version {VERSION}")
        
        if h.width == 0 or h.height == 0 or h.width > 20000 or h.height > 20000:
            raise ValueError(f"Invalid image dimensions in HCX header: {h.width}x{h.height}")
            
        if h.width * h.height > 100_000_000: # 100MP limit
            raise ValueError(f"Image resolution exceeds 100MP limit: {h.width}x{h.height}")
            
        return h

# ============================================================
# CORE ENGINE
# ============================================================

class DNAEncoder:
    def __init__(self, filter_size: int = 5, zstd_level: int = 9):
        self.filter_size = filter_size
        self.zstd_level = zstd_level

    def _extract_structure(self, image: np.ndarray) -> np.ndarray:
        # cv2.medianBlur is significantly faster (~400x) than scipy.ndimage.median_filter
        return cv2.medianBlur(image, self.filter_size)

    def _compute_noise(self, image: np.ndarray, structure: np.ndarray) -> np.ndarray:
        # Use modulo arithmetic to store difference in uint8 range [0, 255]
        # (image - structure) % 256
        return (image.astype(np.int16) - structure.astype(np.int16)) % 256

    def _checksum(self, image: np.ndarray) -> int:
        return binascii.crc32(image.tobytes()) & 0xFFFFFFFF

    def _detect_pixel_format(self, image: np.ndarray) -> PixelFormat:
        if image.dtype == np.uint8:
            if image.ndim == 2:
                return PixelFormat.MONO8
            elif image.ndim == 3 and image.shape[2] == 3:
                return PixelFormat.RGB8
            elif image.ndim == 3 and image.shape[2] == 4:
                return PixelFormat.RGBA8
        elif image.dtype == np.uint16:
            return PixelFormat.MONO12
        raise ValueError(f"Unsupported image format: dtype={image.dtype}")

    def encode(self, image: np.ndarray, mode: CompressionMode, operator_id: str = "SYS_001", original_ext: str = ".png") -> bytes:
        # Create a new compressor for each task to ensure thread-safety
        compressor = zstd.ZstdCompressor(level=self.zstd_level)
        
        h, w = image.shape[:2]
        channels = 1 if image.ndim == 2 else image.shape[2]
        pixel_fmt = self._detect_pixel_format(image)
        checksum = self._checksum(image)
        timestamp = int(time.time())
        op_id_bytes = operator_id.encode('ascii', 'ignore')[:16]
        ext_bytes = original_ext.encode('ascii', 'ignore')[:10]

        if mode == CompressionMode.LOSSLESS:
            # Global Lossless: directly compress the pixel stream
            payload = compressor.compress(image.tobytes())
            header = HCXHeader(
                mode=mode, pixel_format=pixel_fmt, width=w, height=h,
                channels=channels, filter_size=0, zstd_level=self.zstd_level,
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
                mode=mode, pixel_format=pixel_fmt, width=w, height=h,
                channels=channels, filter_size=self.filter_size, zstd_level=self.zstd_level,
                checksum=struct_checksum, structure_size=len(payload), noise_size=0,
                timestamp=timestamp, operator_id=op_id_bytes, original_ext=ext_bytes
            )
            return header.pack() + payload

        elif mode == CompressionMode.DNA_LOSSLESS:
            structure = self._extract_structure(image)
            noise = self._compute_noise(image, structure)
            struct_compressed = compressor.compress(structure.tobytes())
            # Noise is now in uint8 range thanks to modulo, so we use uint8 to save 50% space
            noise_compressed = compressor.compress(noise.astype(np.uint8).tobytes())
            header = HCXHeader(
                mode=mode, pixel_format=pixel_fmt, width=w, height=h,
                channels=channels, filter_size=self.filter_size, zstd_level=self.zstd_level,
                checksum=checksum, structure_size=len(struct_compressed), noise_size=len(noise_compressed),
                timestamp=timestamp, operator_id=op_id_bytes, original_ext=ext_bytes
            )
            return header.pack() + struct_compressed + noise_compressed
        
        raise ValueError("Invalid compression mode")

    def decode(self, data: bytes) -> Tuple[np.ndarray, HCXHeader]:
        # Create a new decompressor for each task to ensure thread-safety
        decompressor = zstd.ZstdDecompressor()
        
        header = HCXHeader.unpack(data)
        offset = 64 # Updated header offset v1.2
        h, w, ch = header.height, header.width, header.channels
        dtype = np.uint16 if header.pixel_format == PixelFormat.MONO12 else np.uint8
        
        # Determine shape based on channels and pixel format
        if header.pixel_format == PixelFormat.MONO8 or header.pixel_format == PixelFormat.MONO12:
            shape = (h, w)
        else:
            shape = (h, w, ch)

        try:
            if header.mode == CompressionMode.LOSSLESS:
                raw = decompressor.decompress(data[offset:])
                image = np.frombuffer(raw, dtype=dtype).reshape(shape)
            
            elif header.mode == CompressionMode.DNA_LOSSY:
                raw = decompressor.decompress(data[offset:offset + header.structure_size])
                image = np.frombuffer(raw, dtype=dtype).reshape(shape)
            
            elif header.mode == CompressionMode.DNA_LOSSLESS:
                struct_raw = decompressor.decompress(data[offset:offset + header.structure_size])
                structure = np.frombuffer(struct_raw, dtype=dtype).reshape(shape)
                
                noise_offset = offset + header.structure_size
                noise_raw = decompressor.decompress(data[noise_offset:noise_offset + header.noise_size])
                # Reconstruct using modulo arithmetic: (structure + noise) % 256
                noise_u8 = np.frombuffer(noise_raw, dtype=np.uint8).reshape(shape)
                
                recon = (structure.astype(np.uint16) + noise_u8.astype(np.uint16)) % 256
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
        cv2.imwrite(path, image)
