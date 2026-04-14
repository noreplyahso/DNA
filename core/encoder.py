import numpy as np
import struct
import zstandard as zstd
import time
import os
import binascii
from enum import IntEnum
from dataclasses import dataclass
from typing import Tuple, Optional
# from scipy.ndimage import median_filter (Replaced with cv2 for speed)
import cv2

# ============================================================
# CONSTANTS & ENUMS
# ============================================================

MAGIC = b"HCX1"
VERSION = 1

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
    
    def pack(self) -> bytes:
        return struct.pack(
            '<4sBBBIIBBBIII',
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
        )
    
    @classmethod
    def unpack(cls, data: bytes) -> 'HCXHeader':
        fields = struct.unpack('<4sBBBIIBBBIII', data[:30])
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
        return image.astype(np.int16) - structure.astype(np.int16)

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

    def encode(self, image: np.ndarray, mode: CompressionMode) -> bytes:
        # Create a new compressor for each task to ensure thread-safety
        compressor = zstd.ZstdCompressor(level=self.zstd_level)
        
        h, w = image.shape[:2]
        channels = 1 if image.ndim == 2 else image.shape[2]
        pixel_fmt = self._detect_pixel_format(image)
        checksum = self._checksum(image)

        if mode == CompressionMode.LOSSLESS:
            # Global Lossless: directly compress the pixel stream
            payload = compressor.compress(image.tobytes())
            header = HCXHeader(
                mode=mode, pixel_format=pixel_fmt, width=w, height=h,
                channels=channels, filter_size=0, zstd_level=self.zstd_level,
                checksum=checksum, structure_size=len(payload), noise_size=0
            )
            return header.pack() + payload

        elif mode == CompressionMode.DNA_LOSSY:
            structure = self._extract_structure(image)
            payload = compressor.compress(structure.tobytes())
            header = HCXHeader(
                mode=mode, pixel_format=pixel_fmt, width=w, height=h,
                channels=channels, filter_size=self.filter_size, zstd_level=self.zstd_level,
                checksum=checksum, structure_size=len(payload), noise_size=0
            )
            return header.pack() + payload

        elif mode == CompressionMode.DNA_LOSSLESS:
            structure = self._extract_structure(image)
            noise = self._compute_noise(image, structure)
            struct_compressed = compressor.compress(structure.tobytes())
            # Use int16 for noise to avoid overflow, but zstandard handles the zeros well.
            # We can optimize this by only using int16 if needed, but for now 
            # let's ensure the payload is packed efficiently.
            noise_compressed = compressor.compress(noise.astype(np.int16).tobytes())
            header = HCXHeader(
                mode=mode, pixel_format=pixel_fmt, width=w, height=h,
                channels=channels, filter_size=self.filter_size, zstd_level=self.zstd_level,
                checksum=checksum, structure_size=len(struct_compressed), noise_size=len(noise_compressed)
            )
            return header.pack() + struct_compressed + noise_compressed
        
        raise ValueError("Invalid compression mode")

    def decode(self, data: bytes) -> Tuple[np.ndarray, HCXHeader]:
        # Create a new decompressor for each task to ensure thread-safety
        decompressor = zstd.ZstdDecompressor()
        
        header = HCXHeader.unpack(data)
        offset = 30
        h, w, ch = header.height, header.width, header.channels
        dtype = np.uint16 if header.pixel_format == PixelFormat.MONO12 else np.uint8
        
        # Determine shape based on channels and pixel format
        if header.pixel_format == PixelFormat.MONO8 or header.pixel_format == PixelFormat.MONO12:
            shape = (h, w)
        else:
            shape = (h, w, ch)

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
            noise = np.frombuffer(noise_raw, dtype=np.int16).reshape(shape)
            
            if dtype == np.uint8:
                image = np.clip(structure.astype(np.int16) + noise, 0, 255).astype(np.uint8)
            else:
                image = np.clip(structure.astype(np.int32) + noise.astype(np.int32), 0, 65535).astype(np.uint16)
        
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
