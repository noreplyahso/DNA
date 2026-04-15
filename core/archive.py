import hashlib
import json
import os
import struct
import time
from dataclasses import dataclass
from typing import Dict, List, Tuple

import zstandard as zstd


HCX4_MAGIC = b"HCX4"
HCXB_MAGIC = b"HCXB"
HCX4_VERSION = 4
HCXB_VERSION = 1
MAX_RESTORED_BYTES = 4 * 1024 * 1024 * 1024
MAX_METADATA_BYTES = 16 * 1024 * 1024
MAX_BATCH_FILES = 1_000_000
MIB = 1024 * 1024
HEADER_STRUCT = struct.Struct("<4sIIQQ32s")
BATCH_HEADER_STRUCT = struct.Struct("<4sIIQ")
BMP_PAYLOAD_STRUCT = struct.Struct("<IIIII")
RLE_PAYLOAD_STRUCT = struct.Struct("<QI")
SPLIT_PAYLOAD_HEADER = struct.Struct("<IQQ")
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


@dataclass
class ArchiveCandidate:
    codec_id: str
    payload: bytes
    params: Dict


@dataclass
class ArchiveResult:
    data: bytes
    metadata: Dict
    archive_size: int


def _is_non_negative_int(value) -> bool:
    return type(value) is int and value >= 0


def _zstd_decompress_unknown_size_exact(decompressor, data: bytes, output_limit: int) -> bytes:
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
            if total > output_limit:
                raise ValueError(f"Zstd frame output exceeds limit: {output_limit}")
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


def _zstd_decompress_exact(data: bytes, dictionary=None, expected_size: int = None, max_output_size: int = None) -> bytes:
    output_limit = expected_size if expected_size is not None else max_output_size
    if output_limit is not None and output_limit < 0:
        raise ValueError("Invalid Zstd output size limit")
    if output_limit is not None and output_limit > MAX_RESTORED_BYTES:
        raise ValueError(f"Zstd output limit exceeds safety cap: {output_limit}")

    if dictionary is None:
        decompressor = zstd.ZstdDecompressor()
    else:
        decompressor = zstd.ZstdDecompressor(dict_data=dictionary)

    if output_limit is None:
        try:
            return decompressor.decompress(data, allow_extra_data=False)
        except zstd.ZstdError as e:
            raise ValueError(f"Invalid Zstd frame: {e}") from e

    try:
        params = zstd.get_frame_parameters(data)
    except zstd.ZstdError as e:
        raise ValueError(f"Invalid Zstd frame: {e}") from e
    if params.content_size not in (zstd.CONTENTSIZE_UNKNOWN, zstd.CONTENTSIZE_ERROR):
        if params.content_size > output_limit:
            raise ValueError(
                f"Zstd frame output exceeds limit: expected at most {output_limit}, frame declares {params.content_size}"
            )
        try:
            out = decompressor.decompress(data, allow_extra_data=False)
        except zstd.ZstdError as e:
            raise ValueError(f"Invalid Zstd frame: {e}") from e
        if len(out) > output_limit:
            raise ValueError(f"Zstd frame output exceeds limit: {output_limit}")
    else:
        out = _zstd_decompress_unknown_size_exact(decompressor, data, output_limit)

    if expected_size is not None and len(out) != expected_size:
        raise ValueError(f"Zstd frame size mismatch: expected {expected_size}, got {len(out)}")
    return out


class ExactArchive:
    """Byte-exact HCX v4 archive optimizer.

    The main invariant is decode(encode(file_bytes)) == file_bytes.
    """

    zstd_levels = (3, 9, 19, 22)
    medium_file_threshold = 128 * MIB
    large_file_threshold = 512 * MIB
    huge_file_threshold = 1024 * MIB
    verify_during_encode_limit = 64 * MIB
    rle_max_input_bytes = 64 * MIB
    structural_split_max_input_bytes = 256 * MIB
    bmp_filter_max_pixel_bytes = 128 * MIB

    @staticmethod
    def is_archive(data: bytes) -> bool:
        return data.startswith(HCX4_MAGIC)

    @staticmethod
    def _safe_relative_parts(filename: str) -> List[str]:
        if "\x00" in filename:
            raise ValueError("Invalid output filename")

        normalized = filename.replace("\\", "/")
        if normalized.startswith("/") or (len(normalized) > 1 and normalized[1] == ":"):
            raise ValueError(f"Unsafe archive filename: {filename}")

        parts = []
        for part in normalized.split("/"):
            if part in ("", ".", "..") or ":" in part:
                raise ValueError(f"Unsafe archive filename: {filename}")
            parts.append(part)
        if not parts:
            raise ValueError("Invalid output filename")
        return parts

    @staticmethod
    def _write_output_file(output_dir: str, filename: str, content: bytes, preserve_path: bool = False) -> str:
        root_real = os.path.realpath(output_dir)
        if preserve_path:
            parts = ExactArchive._safe_relative_parts(filename)
            target_dir = os.path.join(output_dir, *parts[:-1]) if len(parts) > 1 else output_dir
            safe_name = parts[-1]
        else:
            target_dir = output_dir
            safe_name = os.path.basename(filename) or "restored.bin"

        os.makedirs(target_dir, exist_ok=True)
        stem, ext = os.path.splitext(safe_name)
        if not stem:
            stem = "restored"

        for index in range(10000):
            candidate_name = safe_name if index == 0 else f"{stem} ({index}){ext}"
            candidate_path = os.path.join(target_dir, candidate_name)
            ExactArchive._ensure_within_directory(root_real, candidate_path)
            if not os.path.exists(candidate_path):
                try:
                    with open(candidate_path, "xb") as f:
                        f.write(content)
                    return candidate_path
                except FileExistsError:
                    continue
            try:
                with open(candidate_path, "rb") as f:
                    if f.read() == content:
                        return candidate_path
            except OSError:
                pass

        raise FileExistsError(f"Could not find a safe output filename for {safe_name}")

    @staticmethod
    def _ensure_within_directory(root_real: str, path: str):
        path_real = os.path.realpath(path)
        root_norm = os.path.normcase(root_real)
        path_norm = os.path.normcase(path_real)
        try:
            if os.path.commonpath([root_norm, path_norm]) != root_norm:
                raise ValueError(f"Refusing to write outside output directory: {path}")
        except ValueError:
            raise ValueError(f"Refusing to write outside output directory: {path}")

    def encode_file(self, path: str) -> ArchiveResult:
        with open(path, "rb") as f:
            file_bytes = f.read()

        filename = os.path.basename(path)
        base_metadata = {
            "version": HCX4_VERSION,
            "original_filename": filename,
            "original_ext": os.path.splitext(filename)[1],
            "original_size": len(file_bytes),
            "sha256": hashlib.sha256(file_bytes).hexdigest(),
            "created_at": int(time.time()),
        }

        best_data = None
        best_metadata = None
        best_size = None
        verify_candidates = len(file_bytes) <= self.verify_during_encode_limit

        for candidate in self._generate_candidates(file_bytes, filename):
            if verify_candidates:
                try:
                    restored = self._decode_candidate(
                        candidate.codec_id,
                        candidate.payload,
                        candidate.params,
                        expected_size=len(file_bytes),
                    )
                except Exception:
                    continue
                if restored != file_bytes:
                    continue

            metadata = {
                **base_metadata,
                "codec_id": candidate.codec_id,
                "codec_params": candidate.params,
                "payload_size": len(candidate.payload),
                "verified_during_encode": verify_candidates,
            }
            packed = self._pack(metadata, candidate.payload, file_bytes, bytes.fromhex(base_metadata["sha256"]))
            if best_size is None or len(packed) < best_size:
                best_data = packed
                best_metadata = metadata
                best_size = len(packed)

        if best_data is None or best_metadata is None or best_size is None:
            raise ValueError("No valid exact archive candidate produced")

        result_metadata = {
            **best_metadata,
            "archive_size": best_size,
            "saving_percent": (1 - (best_size / len(file_bytes))) * 100 if file_bytes else 0.0,
        }
        return ArchiveResult(best_data, result_metadata, len(best_data))

    def decode_archive(self, data: bytes) -> Tuple[bytes, Dict]:
        metadata, payload, original_size, expected_sha = self._unpack(data)
        self._validate_metadata(metadata)
        if metadata["original_size"] != original_size:
            raise ValueError("HCX4 metadata/header original_size mismatch")
        if bytes.fromhex(metadata["sha256"]) != expected_sha:
            raise ValueError("HCX4 metadata/header SHA-256 mismatch")
        if metadata["payload_size"] != len(payload):
            raise ValueError("HCX4 metadata/header payload_size mismatch")
        if original_size > MAX_RESTORED_BYTES:
            raise ValueError(f"Archive original size exceeds safety cap: {original_size}")
        try:
            restored = self._decode_candidate(
                metadata["codec_id"],
                payload,
                metadata.get("codec_params", {}),
                expected_size=original_size,
            )
        except zstd.ZstdError as e:
            raise ValueError(f"Archive decompression failed: {e}")

        if len(restored) != original_size:
            raise ValueError(
                f"Archive size mismatch: expected {original_size} bytes, got {len(restored)} bytes"
            )

        actual_sha = hashlib.sha256(restored).digest()
        if actual_sha != expected_sha:
            raise ValueError("Archive SHA-256 mismatch; restored bytes are not identical")

        return restored, metadata

    def decode_to_file(self, data: bytes, output_dir: str) -> Tuple[str, Dict]:
        restored, metadata = self.decode_archive(data)
        filename = os.path.basename(metadata.get("original_filename") or "restored.bin")
        output_path = self._write_output_file(output_dir, filename, restored)
        return output_path, metadata

    def _generate_candidates(self, file_bytes: bytes, filename: str) -> List[ArchiveCandidate]:
        file_size = len(file_bytes)
        candidates = [ArchiveCandidate("STORE", file_bytes, {})]

        for level in self._zstd_levels_for_size(file_size):
            compressed = zstd.ZstdCompressor(level=level, threads=-1).compress(file_bytes)
            candidates.append(ArchiveCandidate("ZSTD_RAW", compressed, {"level": level}))

        if file_size <= self.rle_max_input_bytes:
            rle_candidate = self._encode_byte_rle(file_bytes)
            if rle_candidate is not None:
                candidates.append(rle_candidate)

        candidates.extend(self._encode_bmp_filters(file_bytes, filename))

        if file_size <= self.structural_split_max_input_bytes:
            png_candidate = self._encode_png_idat_split(file_bytes, filename)
            if png_candidate is not None:
                candidates.append(png_candidate)

            tiff_candidate = self._encode_tiff_strip_split(file_bytes, filename)
            if tiff_candidate is not None:
                candidates.append(tiff_candidate)

            jpeg_candidate = self._encode_jpeg_scan_split(file_bytes, filename)
            if jpeg_candidate is not None:
                candidates.append(jpeg_candidate)

        return candidates

    def _zstd_levels_for_size(self, file_size: int) -> Tuple[int, ...]:
        if file_size >= self.huge_file_threshold:
            return (3,)
        if file_size >= self.large_file_threshold:
            return (3, 9)
        if file_size >= self.medium_file_threshold:
            return (3, 9, 19)
        return self.zstd_levels

    def _pack(self, metadata: Dict, payload: bytes, original_bytes: bytes, original_sha_digest: bytes = None) -> bytes:
        metadata_bytes = json.dumps(metadata, separators=(",", ":"), sort_keys=True).encode("utf-8")
        if len(metadata_bytes) > MAX_METADATA_BYTES:
            raise ValueError("HCX4 metadata is too large")
        if original_sha_digest is None:
            original_sha_digest = hashlib.sha256(original_bytes).digest()
        header = HEADER_STRUCT.pack(
            HCX4_MAGIC,
            HCX4_VERSION,
            len(metadata_bytes),
            len(payload),
            len(original_bytes),
            original_sha_digest,
        )
        return header + metadata_bytes + payload

    def _unpack(self, data: bytes) -> Tuple[Dict, bytes, int, bytes]:
        if len(data) < HEADER_STRUCT.size:
            raise ValueError("Invalid HCX4 archive: header too short")

        magic, version, metadata_size, payload_size, original_size, sha256_digest = HEADER_STRUCT.unpack(
            data[:HEADER_STRUCT.size]
        )
        if magic != HCX4_MAGIC:
            raise ValueError("Invalid HCX4 magic")
        if version != HCX4_VERSION:
            raise ValueError(f"Unsupported HCX4 version: {version}")
        if metadata_size > MAX_METADATA_BYTES:
            raise ValueError("Invalid HCX4 archive: metadata too large")
        if original_size > MAX_RESTORED_BYTES:
            raise ValueError(f"Archive original size exceeds safety cap: {original_size}")

        metadata_start = HEADER_STRUCT.size
        metadata_end = metadata_start + metadata_size
        payload_end = metadata_end + payload_size
        if payload_end > len(data):
            raise ValueError("Invalid HCX4 archive: truncated metadata or payload")
        if payload_end != len(data):
            raise ValueError("Invalid HCX4 archive: trailing bytes after payload")

        metadata = json.loads(data[metadata_start:metadata_end].decode("utf-8"))
        payload = data[metadata_end:payload_end]
        return metadata, payload, original_size, sha256_digest

    @staticmethod
    def _validate_metadata(metadata: Dict):
        if not isinstance(metadata, dict):
            raise ValueError("Invalid HCX4 metadata")
        if type(metadata.get("version")) is not int or metadata.get("version") != HCX4_VERSION:
            raise ValueError(f"Unsupported HCX4 metadata version: {metadata.get('version')}")
        filename = metadata.get("original_filename")
        if filename is not None:
            if not isinstance(filename, str):
                raise ValueError("Invalid HCX4 metadata: original_filename must be a string")
            ExactArchive._safe_relative_parts(os.path.basename(filename))
        if not isinstance(metadata.get("codec_id"), str):
            raise ValueError("Invalid HCX4 metadata: codec_id is required")
        if not isinstance(metadata.get("codec_params", {}), dict):
            raise ValueError("Invalid HCX4 metadata: codec_params must be an object")
        if not _is_non_negative_int(metadata.get("payload_size")):
            raise ValueError("Invalid HCX4 metadata: payload_size is invalid")
        if not _is_non_negative_int(metadata.get("original_size")):
            raise ValueError("Invalid HCX4 metadata: original_size is invalid")
        sha256 = metadata.get("sha256")
        if not isinstance(sha256, str) or len(sha256) != 64:
            raise ValueError("Invalid HCX4 metadata: sha256 is invalid")
        try:
            bytes.fromhex(sha256)
        except ValueError:
            raise ValueError("Invalid HCX4 metadata: sha256 is invalid")

    def _decode_candidate(self, codec_id: str, payload: bytes, params: Dict, expected_size: int = None) -> bytes:
        if codec_id == "STORE":
            if expected_size is not None and len(payload) != expected_size:
                raise ValueError("STORE payload size mismatch")
            return payload
        if codec_id == "ZSTD_RAW":
            return _zstd_decompress_exact(payload, expected_size=expected_size)
        if codec_id == "BYTE_RLE_ZSTD":
            restored = self._decode_byte_rle(payload, expected_size=expected_size)
        elif codec_id == "BMP_FILTER_ZSTD":
            restored = self._decode_bmp_filter(payload, params, expected_size=expected_size)
        elif codec_id == "PNG_IDAT_SPLIT_ZSTD":
            restored = self._decode_split_payload(payload, expected_size=expected_size)
        elif codec_id == "TIFF_STRIP_SPLIT_ZSTD":
            restored = self._decode_split_payload(payload, expected_size=expected_size)
        elif codec_id == "JPEG_SCAN_SPLIT_ZSTD":
            restored = self._decode_split_payload(payload, expected_size=expected_size)
        elif codec_id == "BMP_ROW_DELTA_ZSTD":
            restored = self._decode_bmp_row_delta(payload, expected_size=expected_size)
        else:
            raise ValueError(f"Unknown archive codec: {codec_id}")

        if expected_size is not None and len(restored) != expected_size:
            raise ValueError(f"{codec_id} restored size mismatch")
        return restored

    def _encode_byte_rle(self, file_bytes: bytes):
        if not file_bytes:
            return None

        encoded = self._rle_encode(file_bytes)
        # RLE is only worth evaluating when it reduces the pre-entropy stream.
        if len(encoded) >= len(file_bytes):
            return None

        compressed = zstd.ZstdCompressor(level=19, threads=-1).compress(encoded)
        payload = RLE_PAYLOAD_STRUCT.pack(len(file_bytes), len(compressed)) + compressed
        return ArchiveCandidate(
            "BYTE_RLE_ZSTD",
            payload,
            {"level": 19, "rle": "packbits_runs_ge_4"},
        )

    def _decode_byte_rle(self, payload: bytes, expected_size: int = None) -> bytes:
        if len(payload) < RLE_PAYLOAD_STRUCT.size:
            raise ValueError("Invalid BYTE_RLE_ZSTD payload")

        original_size, compressed_size = RLE_PAYLOAD_STRUCT.unpack(payload[:RLE_PAYLOAD_STRUCT.size])
        if original_size > MAX_RESTORED_BYTES:
            raise ValueError("Invalid BYTE_RLE_ZSTD original size")
        if expected_size is not None and original_size != expected_size:
            raise ValueError("BYTE_RLE_ZSTD original size mismatch")
        compressed = payload[RLE_PAYLOAD_STRUCT.size:RLE_PAYLOAD_STRUCT.size + compressed_size]
        if len(compressed) != compressed_size:
            raise ValueError("Invalid BYTE_RLE_ZSTD payload size")
        if RLE_PAYLOAD_STRUCT.size + compressed_size != len(payload):
            raise ValueError("Invalid BYTE_RLE_ZSTD trailing payload data")

        encoded_cap = min(MAX_RESTORED_BYTES, max(1024, original_size * 2 + 1024))
        encoded = _zstd_decompress_exact(compressed, max_output_size=encoded_cap)
        decoded = self._rle_decode(encoded, original_size)
        if len(decoded) != original_size:
            raise ValueError("Invalid BYTE_RLE_ZSTD restored size")
        return decoded

    def _encode_png_idat_split(self, file_bytes: bytes, filename: str):
        ext = os.path.splitext(filename)[1].lower()
        if ext != ".png" or not file_bytes.startswith(PNG_SIGNATURE):
            return None

        segments = []
        idat_parts = []
        last = 0
        pos = len(PNG_SIGNATURE)

        try:
            while pos + 12 <= len(file_bytes):
                chunk_start = pos
                length = struct.unpack_from(">I", file_bytes, pos)[0]
                chunk_type = file_bytes[pos + 4:pos + 8]
                data_start = pos + 8
                data_end = data_start + length
                chunk_end = data_end + 4
                if chunk_end > len(file_bytes):
                    return None

                if chunk_type == b"IDAT":
                    segments.append(file_bytes[last:data_start])
                    idat_parts.append(file_bytes[data_start:data_end])
                    last = data_end

                pos = chunk_end
                if chunk_type == b"IEND":
                    break
        except struct.error:
            return None

        if not idat_parts:
            return None

        segments.append(file_bytes[last:])
        payload = self._pack_split_payload(segments, idat_parts)
        return ArchiveCandidate(
            "PNG_IDAT_SPLIT_ZSTD",
            payload,
            {"level": 19, "parts": len(idat_parts), "split": "png_idat"},
        )

    def _encode_tiff_strip_split(self, file_bytes: bytes, filename: str):
        ext = os.path.splitext(filename)[1].lower()
        if ext not in (".tif", ".tiff") or len(file_bytes) < 8:
            return None

        parsed = self._parse_tiff_strips(file_bytes)
        if parsed is None:
            return None

        strip_ranges = sorted(parsed)
        if not strip_ranges:
            return None

        segments = []
        strip_parts = []
        last = 0
        for offset, size in strip_ranges:
            if offset < last or size <= 0 or offset + size > len(file_bytes):
                return None
            segments.append(file_bytes[last:offset])
            strip_parts.append(file_bytes[offset:offset + size])
            last = offset + size
        segments.append(file_bytes[last:])

        payload = self._pack_split_payload(segments, strip_parts)
        return ArchiveCandidate(
            "TIFF_STRIP_SPLIT_ZSTD",
            payload,
            {"level": 19, "parts": len(strip_parts), "split": "tiff_strips"},
        )

    def _encode_jpeg_scan_split(self, file_bytes: bytes, filename: str):
        ext = os.path.splitext(filename)[1].lower()
        if ext not in (".jpg", ".jpeg") or len(file_bytes) < 4 or file_bytes[:2] != b"\xff\xd8":
            return None

        scan_ranges = self._parse_jpeg_scan_ranges(file_bytes)
        if not scan_ranges:
            return None

        segments = []
        scan_parts = []
        last = 0
        for start, end in scan_ranges:
            if start < last or end < start or end > len(file_bytes):
                return None
            segments.append(file_bytes[last:start])
            scan_parts.append(file_bytes[start:end])
            last = end
        segments.append(file_bytes[last:])

        payload = self._pack_split_payload(segments, scan_parts)
        return ArchiveCandidate(
            "JPEG_SCAN_SPLIT_ZSTD",
            payload,
            {"level": 19, "parts": len(scan_parts), "split": "jpeg_scan"},
        )

    def _encode_bmp_filters(self, file_bytes: bytes, filename: str) -> List[ArchiveCandidate]:
        ext = os.path.splitext(filename)[1].lower()
        if ext != ".bmp" or len(file_bytes) < 54 or file_bytes[:2] != b"BM":
            return []

        try:
            pixel_offset = struct.unpack_from("<I", file_bytes, 10)[0]
            dib_header_size = struct.unpack_from("<I", file_bytes, 14)[0]
            width = struct.unpack_from("<i", file_bytes, 18)[0]
            height = struct.unpack_from("<i", file_bytes, 22)[0]
            bpp = struct.unpack_from("<H", file_bytes, 28)[0]
            compression = struct.unpack_from("<I", file_bytes, 30)[0]
        except struct.error:
            return []

        if dib_header_size < 40 or width <= 0 or height == 0 or compression != 0:
            return []
        if bpp not in (8, 24, 32):
            return []

        height_abs = abs(height)
        row_stride = ((width * bpp + 31) // 32) * 4
        pixel_size = row_stride * height_abs
        if pixel_size > self.bmp_filter_max_pixel_bytes:
            return []
        pixel_end = pixel_offset + pixel_size
        if pixel_offset >= len(file_bytes) or pixel_end > len(file_bytes):
            return []

        prefix = file_bytes[:pixel_offset]
        pixel_data = file_bytes[pixel_offset:pixel_end]
        suffix = file_bytes[pixel_end:]
        candidates = []

        for predictor in ("raw", "left", "up", "average", "paeth"):
            residual = self._filter_rows(pixel_data, row_stride, height_abs, predictor)
            residual_compressed = zstd.ZstdCompressor(level=19, threads=-1).compress(residual)

            payload = (
                BMP_PAYLOAD_STRUCT.pack(pixel_offset, row_stride, height_abs, len(residual_compressed), len(suffix))
                + prefix
                + residual_compressed
                + suffix
            )
            candidates.append(
                ArchiveCandidate(
                    "BMP_FILTER_ZSTD",
                    payload,
                    {
                        "level": 19,
                        "width": width,
                        "height": height,
                        "bits_per_pixel": bpp,
                        "predictor": predictor,
                    },
                )
            )

        return candidates

    def _decode_bmp_filter(self, payload: bytes, params: Dict, expected_size: int = None) -> bytes:
        if len(payload) < BMP_PAYLOAD_STRUCT.size:
            raise ValueError("Invalid BMP_FILTER_ZSTD payload")

        pixel_offset, row_stride, height_abs, residual_size, suffix_size = BMP_PAYLOAD_STRUCT.unpack(
            payload[:BMP_PAYLOAD_STRUCT.size]
        )
        prefix_start = BMP_PAYLOAD_STRUCT.size
        prefix_end = prefix_start + pixel_offset
        residual_end = prefix_end + residual_size
        suffix_end = residual_end + suffix_size
        if suffix_end > len(payload):
            raise ValueError("Invalid BMP_FILTER_ZSTD payload sizes")
        if suffix_end != len(payload):
            raise ValueError("Invalid BMP_FILTER_ZSTD trailing payload data")

        pixel_size = row_stride * height_abs
        restored_size = pixel_offset + pixel_size + suffix_size
        if restored_size > MAX_RESTORED_BYTES:
            raise ValueError("BMP_FILTER_ZSTD restored size exceeds safety cap")
        if expected_size is not None and restored_size != expected_size:
            raise ValueError("BMP_FILTER_ZSTD restored size mismatch")

        prefix = payload[prefix_start:prefix_end]
        residual_compressed = payload[prefix_end:residual_end]
        suffix = payload[residual_end:suffix_end]

        residual = _zstd_decompress_exact(residual_compressed, expected_size=pixel_size)
        predictor = params.get("predictor", "left")
        pixel_data = self._unfilter_rows(residual, row_stride, height_abs, predictor)
        return prefix + pixel_data + suffix

    def _pack_split_payload(self, segments: List[bytes], data_parts: List[bytes]) -> bytes:
        if len(segments) != len(data_parts) + 1:
            raise ValueError("Split payload requires one more segment than data part")

        frame = b"".join(segments)
        data = b"".join(data_parts)
        frame_compressed = zstd.ZstdCompressor(level=19, threads=-1).compress(frame)
        data_compressed = zstd.ZstdCompressor(level=19, threads=-1).compress(data)

        segment_lengths = b"".join(struct.pack("<Q", len(part)) for part in segments)
        data_lengths = b"".join(struct.pack("<Q", len(part)) for part in data_parts)
        return (
            SPLIT_PAYLOAD_HEADER.pack(len(data_parts), len(frame_compressed), len(data_compressed))
            + segment_lengths
            + data_lengths
            + frame_compressed
            + data_compressed
        )

    def _decode_split_payload(self, payload: bytes, expected_size: int = None) -> bytes:
        if len(payload) < SPLIT_PAYLOAD_HEADER.size:
            raise ValueError("Invalid split payload")

        part_count, frame_size, data_size = SPLIT_PAYLOAD_HEADER.unpack(payload[:SPLIT_PAYLOAD_HEADER.size])
        lengths_offset = SPLIT_PAYLOAD_HEADER.size
        segment_count = part_count + 1
        segment_lengths_size = segment_count * 8
        data_lengths_size = part_count * 8
        frame_offset = lengths_offset + segment_lengths_size + data_lengths_size
        data_offset = frame_offset + frame_size
        data_end = data_offset + data_size
        if data_end > len(payload):
            raise ValueError("Invalid split payload sizes")
        if data_end != len(payload):
            raise ValueError("Invalid split payload trailing data")

        segment_lengths = [
            struct.unpack_from("<Q", payload, lengths_offset + i * 8)[0]
            for i in range(segment_count)
        ]
        data_lengths_start = lengths_offset + segment_lengths_size
        data_lengths = [
            struct.unpack_from("<Q", payload, data_lengths_start + i * 8)[0]
            for i in range(part_count)
        ]

        frame_size_expected = sum(segment_lengths)
        data_size_expected = sum(data_lengths)
        restored_size_expected = frame_size_expected + data_size_expected
        if restored_size_expected > MAX_RESTORED_BYTES:
            raise ValueError("Split payload restored size exceeds safety cap")
        if expected_size is not None and restored_size_expected != expected_size:
            raise ValueError("Split payload restored size mismatch")
        frame = _zstd_decompress_exact(payload[frame_offset:data_offset], expected_size=frame_size_expected)
        data = _zstd_decompress_exact(payload[data_offset:data_end], expected_size=data_size_expected)
        if frame_size_expected != len(frame) or data_size_expected != len(data):
            raise ValueError("Split payload restored size mismatch")

        out = bytearray()
        frame_pos = 0
        data_pos = 0
        for i in range(part_count):
            segment_len = segment_lengths[i]
            data_len = data_lengths[i]
            out.extend(frame[frame_pos:frame_pos + segment_len])
            out.extend(data[data_pos:data_pos + data_len])
            frame_pos += segment_len
            data_pos += data_len

        final_segment_len = segment_lengths[-1]
        out.extend(frame[frame_pos:frame_pos + final_segment_len])
        return bytes(out)

    def _parse_tiff_strips(self, file_bytes: bytes):
        byte_order = file_bytes[:2]
        if byte_order == b"II":
            endian = "<"
        elif byte_order == b"MM":
            endian = ">"
        else:
            return None

        try:
            magic = struct.unpack_from(endian + "H", file_bytes, 2)[0]
            if magic != 42:
                return None
            ifd_offset = struct.unpack_from(endian + "I", file_bytes, 4)[0]
            entries = self._read_tiff_ifd(file_bytes, endian, ifd_offset)
        except (struct.error, ValueError):
            return None

        compression = self._tiff_entry_values(file_bytes, endian, entries.get(259))
        if compression and compression[0] != 1:
            return None

        strip_offsets = self._tiff_entry_values(file_bytes, endian, entries.get(273))
        strip_byte_counts = self._tiff_entry_values(file_bytes, endian, entries.get(279))
        if not strip_offsets or not strip_byte_counts or len(strip_offsets) != len(strip_byte_counts):
            return None

        return list(zip(strip_offsets, strip_byte_counts))

    def _read_tiff_ifd(self, file_bytes: bytes, endian: str, offset: int) -> Dict[int, Tuple[int, int, bytes]]:
        if offset <= 0 or offset + 2 > len(file_bytes):
            raise ValueError("Invalid TIFF IFD offset")

        count = struct.unpack_from(endian + "H", file_bytes, offset)[0]
        pos = offset + 2
        entries = {}
        for _ in range(count):
            if pos + 12 > len(file_bytes):
                raise ValueError("Invalid TIFF IFD entry")
            tag, value_type, value_count = struct.unpack_from(endian + "HHI", file_bytes, pos)
            value_or_offset = file_bytes[pos + 8:pos + 12]
            entries[tag] = (value_type, value_count, value_or_offset)
            pos += 12
        return entries

    def _tiff_entry_values(self, file_bytes: bytes, endian: str, entry):
        if entry is None:
            return None

        value_type, count, value_or_offset = entry
        type_sizes = {1: 1, 3: 2, 4: 4}
        if value_type not in type_sizes:
            return None

        total_size = type_sizes[value_type] * count
        if total_size <= 4:
            raw = value_or_offset[:total_size]
        else:
            offset = struct.unpack(endian + "I", value_or_offset)[0]
            if offset + total_size > len(file_bytes):
                return None
            raw = file_bytes[offset:offset + total_size]

        values = []
        for i in range(count):
            value_offset = i * type_sizes[value_type]
            if value_type == 1:
                values.append(raw[value_offset])
            elif value_type == 3:
                values.append(struct.unpack_from(endian + "H", raw, value_offset)[0])
            elif value_type == 4:
                values.append(struct.unpack_from(endian + "I", raw, value_offset)[0])
        return values

    def _parse_jpeg_scan_ranges(self, file_bytes: bytes):
        pos = 2
        ranges = []
        saw_eoi = False

        while pos < len(file_bytes):
            marker_pos, marker = self._read_jpeg_marker(file_bytes, pos)
            if marker_pos < 0:
                return None

            if marker == 0xD9:  # EOI
                saw_eoi = True
                break

            if marker == 0xDA:  # SOS
                if marker_pos + 4 > len(file_bytes):
                    return None
                segment_len = struct.unpack_from(">H", file_bytes, marker_pos + 2)[0]
                if segment_len < 2:
                    return None
                scan_start = marker_pos + 2 + segment_len
                if scan_start > len(file_bytes):
                    return None
                scan_end = self._find_jpeg_scan_end(file_bytes, scan_start)
                if scan_end is None:
                    return None
                ranges.append((scan_start, scan_end))
                pos = scan_end
                continue

            if marker == 0x01 or 0xD0 <= marker <= 0xD8:
                pos = marker_pos + 2
                continue

            if marker_pos + 4 > len(file_bytes):
                return None
            segment_len = struct.unpack_from(">H", file_bytes, marker_pos + 2)[0]
            if segment_len < 2:
                return None
            pos = marker_pos + 2 + segment_len
            if pos > len(file_bytes):
                return None

        return ranges if saw_eoi else None

    @staticmethod
    def _read_jpeg_marker(file_bytes: bytes, pos: int):
        if pos >= len(file_bytes) or file_bytes[pos] != 0xFF:
            return -1, -1

        marker_pos = pos
        pos += 1
        while pos < len(file_bytes) and file_bytes[pos] == 0xFF:
            marker_pos = pos
            pos += 1
        if pos >= len(file_bytes) or file_bytes[pos] == 0x00:
            return -1, -1
        return marker_pos, file_bytes[pos]

    @staticmethod
    def _find_jpeg_scan_end(file_bytes: bytes, start: int):
        pos = start
        while pos < len(file_bytes):
            if file_bytes[pos] != 0xFF:
                pos += 1
                continue

            marker_pos = pos
            pos += 1
            while pos < len(file_bytes) and file_bytes[pos] == 0xFF:
                pos += 1
            if pos >= len(file_bytes):
                return None

            marker = file_bytes[pos]
            if marker == 0x00:
                pos += 1
                continue
            if 0xD0 <= marker <= 0xD7:
                pos += 1
                continue
            return marker_pos

        return None

    def _decode_bmp_row_delta(self, payload: bytes, expected_size: int = None) -> bytes:
        if len(payload) < BMP_PAYLOAD_STRUCT.size:
            raise ValueError("Invalid BMP_ROW_DELTA_ZSTD payload")

        pixel_offset, row_stride, height_abs, residual_size, suffix_size = BMP_PAYLOAD_STRUCT.unpack(
            payload[:BMP_PAYLOAD_STRUCT.size]
        )
        prefix_start = BMP_PAYLOAD_STRUCT.size
        prefix_end = prefix_start + pixel_offset
        residual_end = prefix_end + residual_size
        suffix_end = residual_end + suffix_size
        if suffix_end > len(payload):
            raise ValueError("Invalid BMP_ROW_DELTA_ZSTD payload sizes")
        if suffix_end != len(payload):
            raise ValueError("Invalid BMP_ROW_DELTA_ZSTD trailing payload data")

        pixel_size = row_stride * height_abs
        restored_size = pixel_offset + pixel_size + suffix_size
        if restored_size > MAX_RESTORED_BYTES:
            raise ValueError("BMP_ROW_DELTA_ZSTD restored size exceeds safety cap")
        if expected_size is not None and restored_size != expected_size:
            raise ValueError("BMP_ROW_DELTA_ZSTD restored size mismatch")

        prefix = payload[prefix_start:prefix_end]
        residual_compressed = payload[prefix_end:residual_end]
        suffix = payload[residual_end:suffix_end]

        residual = _zstd_decompress_exact(residual_compressed, expected_size=pixel_size)
        pixel_data = self._unfilter_rows(residual, row_stride, height_abs, "left")
        return prefix + pixel_data + suffix

    @staticmethod
    def _filter_rows(data: bytes, row_stride: int, height: int, predictor: str) -> bytes:
        out = bytearray(len(data))
        for row in range(height):
            start = row * row_stride
            for i in range(row_stride):
                idx = start + i
                value = data[start + i]
                left = data[idx - 1] if i > 0 else 0
                up = data[idx - row_stride] if row > 0 else 0
                up_left = data[idx - row_stride - 1] if row > 0 and i > 0 else 0

                if predictor == "raw":
                    pred = 0
                elif predictor == "left":
                    pred = left
                elif predictor == "up":
                    pred = up
                elif predictor == "average":
                    pred = (left + up) // 2
                elif predictor == "paeth":
                    pred = ExactArchive._paeth(left, up, up_left)
                else:
                    raise ValueError(f"Unknown BMP predictor: {predictor}")

                out[idx] = (value - pred) & 0xFF
        return bytes(out)

    @staticmethod
    def _unfilter_rows(data: bytes, row_stride: int, height: int, predictor: str) -> bytes:
        expected_size = row_stride * height
        if len(data) != expected_size:
            raise ValueError("Invalid BMP residual size")

        out = bytearray(len(data))
        for row in range(height):
            start = row * row_stride
            for i in range(row_stride):
                idx = start + i
                left = out[idx - 1] if i > 0 else 0
                up = out[idx - row_stride] if row > 0 else 0
                up_left = out[idx - row_stride - 1] if row > 0 and i > 0 else 0

                if predictor == "raw":
                    pred = 0
                elif predictor == "left":
                    pred = left
                elif predictor == "up":
                    pred = up
                elif predictor == "average":
                    pred = (left + up) // 2
                elif predictor == "paeth":
                    pred = ExactArchive._paeth(left, up, up_left)
                else:
                    raise ValueError(f"Unknown BMP predictor: {predictor}")

                out[idx] = (data[idx] + pred) & 0xFF
        return bytes(out)

    @staticmethod
    def _paeth(left: int, up: int, up_left: int) -> int:
        p = left + up - up_left
        pa = abs(p - left)
        pb = abs(p - up)
        pc = abs(p - up_left)
        if pa <= pb and pa <= pc:
            return left
        if pb <= pc:
            return up
        return up_left

    @staticmethod
    def _rle_encode(data: bytes) -> bytes:
        out = bytearray()
        i = 0
        n = len(data)

        while i < n:
            run_len = 1
            while i + run_len < n and run_len < 128 and data[i + run_len] == data[i]:
                run_len += 1

            if run_len >= 4:
                out.append(127 + run_len)
                out.append(data[i])
                i += run_len
                continue

            literal_start = i
            i += run_len
            while i < n:
                run_len = 1
                while i + run_len < n and run_len < 128 and data[i + run_len] == data[i]:
                    run_len += 1
                if run_len >= 4 or i - literal_start >= 128:
                    break
                i += run_len

            literal_len = i - literal_start
            out.append(literal_len - 1)
            out.extend(data[literal_start:i])

        return bytes(out)

    @staticmethod
    def _rle_decode(data: bytes, expected_size: int) -> bytes:
        out = bytearray()
        i = 0
        n = len(data)

        while i < n:
            control = data[i]
            i += 1
            if control <= 127:
                literal_len = control + 1
                if i + literal_len > n:
                    raise ValueError("Invalid RLE literal length")
                out.extend(data[i:i + literal_len])
                i += literal_len
            else:
                run_len = control - 127
                if i >= n:
                    raise ValueError("Invalid RLE run")
                out.extend(bytes([data[i]]) * run_len)
                i += 1

            if len(out) > expected_size:
                raise ValueError("RLE decoded beyond expected size")

        return bytes(out)


class ExactBatchArchive:
    """Byte-exact multi-file HCX batch archive with optional shared Zstd dictionary."""

    zstd_level = 19

    @staticmethod
    def is_batch_archive(data: bytes) -> bool:
        return data.startswith(HCXB_MAGIC)

    def encode_files(self, paths: List[str], root_dir: str = None) -> ArchiveResult:
        if not paths:
            raise ValueError("No files supplied for batch archive")

        absolute_paths = [os.path.abspath(path) for path in paths]
        archive_root = self._archive_root(absolute_paths, root_dir)
        files = []
        seen_filenames = set()
        for path in sorted(absolute_paths):
            with open(path, "rb") as f:
                data = f.read()
            filename = self._archive_filename(path, archive_root)
            if filename in seen_filenames:
                raise ValueError(f"Duplicate filename in batch archive: {filename}")
            seen_filenames.add(filename)
            files.append((filename, data))

        no_dict = self._build_archive(files, None)
        dictionary = self._train_dictionary([data for _, data in files])
        if dictionary is None:
            return no_dict

        with_dict = self._build_archive(files, dictionary)
        return with_dict if len(with_dict.data) < len(no_dict.data) else no_dict

    def decode_archive(self, data: bytes) -> Tuple[List[Tuple[str, bytes]], Dict]:
        metadata, payload = self._unpack(data)
        if not isinstance(metadata, dict):
            raise ValueError("Invalid HCXB metadata")
        if type(metadata.get("version")) is not int or metadata.get("version") != HCXB_VERSION:
            raise ValueError(f"Unsupported HCXB metadata version: {metadata.get('version')}")
        files_meta = metadata.get("files")
        if not isinstance(files_meta, list):
            raise ValueError("Invalid HCXB metadata: files must be a list")
        if len(files_meta) > MAX_BATCH_FILES:
            raise ValueError("Invalid HCXB metadata: too many files")

        dictionary_size = metadata.get("dictionary_size", 0)
        if not _is_non_negative_int(dictionary_size) or dictionary_size > len(payload):
            raise ValueError("Invalid HCXB dictionary size")

        dictionary_bytes = payload[:dictionary_size]
        payload_offset = dictionary_size
        dictionary = zstd.ZstdCompressionDict(dictionary_bytes) if dictionary_bytes else None

        restored = []
        seen_filenames = set()
        canonical_files = []
        exact_archive = ExactArchive()
        for file_meta in files_meta:
            self._validate_file_metadata(file_meta)
            filename = self._normalize_archive_filename(file_meta["filename"])
            if filename in seen_filenames:
                raise ValueError(f"Duplicate filename in batch archive: {filename}")
            seen_filenames.add(filename)

            size = file_meta["payload_size"]
            if not _is_non_negative_int(size) or payload_offset + size > len(payload):
                raise ValueError(f"Invalid batch payload size: {filename}")
            original_size = file_meta["original_size"]
            if not _is_non_negative_int(original_size) or original_size > MAX_RESTORED_BYTES:
                raise ValueError(f"Invalid batch original size: {filename}")
            part = payload[payload_offset:payload_offset + size]
            payload_offset += size
            codec = file_meta["codec_id"]

            try:
                if codec == "STORE":
                    if len(part) != original_size:
                        raise ValueError(f"Batch STORE payload size mismatch: {filename}")
                    file_bytes = part
                elif codec == "ZSTD_RAW":
                    file_bytes = _zstd_decompress_exact(part, expected_size=original_size)
                elif codec == "ZSTD_DICT":
                    if dictionary is None:
                        raise ValueError("Batch archive is missing required dictionary")
                    file_bytes = _zstd_decompress_exact(part, dictionary, expected_size=original_size)
                else:
                    file_bytes = exact_archive._decode_candidate(
                        codec,
                        part,
                        file_meta.get("codec_params", {}),
                        expected_size=original_size,
                    )
            except zstd.ZstdError as e:
                raise ValueError(f"Batch archive decompression failed: {e}")

            if len(file_bytes) != original_size:
                raise ValueError(f"Batch file size mismatch: {filename}")
            if hashlib.sha256(file_bytes).hexdigest() != file_meta["sha256"]:
                raise ValueError(f"Batch file SHA-256 mismatch: {filename}")
            restored.append((filename, file_bytes))
            canonical_files.append({**file_meta, "filename": filename})

        if payload_offset != len(payload):
            raise ValueError("Invalid HCXB archive: unused bytes after file payloads")

        return restored, {**metadata, "files": canonical_files}

    def decode_to_folder(self, data: bytes, output_dir: str) -> Tuple[List[str], Dict]:
        restored, metadata = self.decode_archive(data)
        paths = []
        for filename, file_bytes in restored:
            output_path = ExactArchive._write_output_file(output_dir, filename, file_bytes, preserve_path=True)
            paths.append(output_path)
        return paths, metadata

    @staticmethod
    def _archive_root(paths: List[str], root_dir: str = None) -> str:
        if root_dir is not None:
            return os.path.abspath(root_dir)
        if len(paths) == 1:
            return os.path.dirname(paths[0])
        common = os.path.commonpath(paths)
        return common if os.path.isdir(common) else os.path.dirname(common)

    @staticmethod
    def _archive_filename(path: str, archive_root: str) -> str:
        rel_path = os.path.relpath(path, archive_root)
        if rel_path == ".." or rel_path.startswith(".." + os.sep) or os.path.isabs(rel_path):
            raise ValueError(f"File is outside batch archive root: {path}")
        return ExactBatchArchive._normalize_archive_filename(rel_path)

    @staticmethod
    def _normalize_archive_filename(filename: str) -> str:
        return "/".join(ExactArchive._safe_relative_parts(filename))

    @staticmethod
    def _validate_file_metadata(file_meta: Dict):
        if not isinstance(file_meta, dict):
            raise ValueError("Invalid HCXB file metadata")
        if not isinstance(file_meta.get("filename"), str):
            raise ValueError("Invalid HCXB file metadata: filename is required")
        if not _is_non_negative_int(file_meta.get("original_size")):
            raise ValueError("Invalid HCXB file metadata: original_size is invalid")
        if not _is_non_negative_int(file_meta.get("payload_size")):
            raise ValueError("Invalid HCXB file metadata: payload_size is invalid")
        if not isinstance(file_meta.get("codec_id"), str):
            raise ValueError("Invalid HCXB file metadata: codec_id is required")
        if not isinstance(file_meta.get("codec_params", {}), dict):
            raise ValueError("Invalid HCXB file metadata: codec_params must be an object")
        sha256 = file_meta.get("sha256")
        if not isinstance(sha256, str) or len(sha256) != 64:
            raise ValueError("Invalid HCXB file metadata: sha256 is invalid")
        try:
            bytes.fromhex(sha256)
        except ValueError:
            raise ValueError("Invalid HCXB file metadata: sha256 is invalid")

    def _build_archive(self, files: List[Tuple[str, bytes]], dictionary):
        dictionary_bytes = dictionary.as_bytes() if dictionary is not None else b""
        payload_parts = [dictionary_bytes]
        exact_archive = ExactArchive()
        metadata = {
            "version": HCXB_VERSION,
            "created_at": int(time.time()),
            "dictionary_size": len(dictionary_bytes),
            "files": [],
        }

        for filename, file_bytes in files:
            candidates = [
                (candidate.codec_id, candidate.payload, candidate.params)
                for candidate in exact_archive._generate_candidates(file_bytes, filename)
            ]
            if dictionary is not None:
                try:
                    compressed = zstd.ZstdCompressor(level=self.zstd_level, dict_data=dictionary).compress(file_bytes)
                    candidates.append(("ZSTD_DICT", compressed, {"level": self.zstd_level}))
                except zstd.ZstdError:
                    pass

            codec_id, payload, codec_params = min(candidates, key=lambda item: len(item[1]))
            metadata["files"].append(
                {
                    "filename": filename,
                    "original_size": len(file_bytes),
                    "sha256": hashlib.sha256(file_bytes).hexdigest(),
                    "codec_id": codec_id,
                    "codec_params": codec_params,
                    "payload_size": len(payload),
                }
            )
            payload_parts.append(payload)

        payload = b"".join(payload_parts)
        data = self._pack(metadata, payload)
        metadata = {
            **metadata,
            "archive_size": len(data),
            "total_original_size": sum(len(file_bytes) for _, file_bytes in files),
        }
        return ArchiveResult(data, metadata, len(data))

    def _pack(self, metadata: Dict, payload: bytes) -> bytes:
        metadata_bytes = json.dumps(metadata, separators=(",", ":"), sort_keys=True).encode("utf-8")
        if len(metadata_bytes) > MAX_METADATA_BYTES:
            raise ValueError("HCXB metadata is too large")
        return BATCH_HEADER_STRUCT.pack(
            HCXB_MAGIC,
            HCXB_VERSION,
            len(metadata_bytes),
            len(payload),
        ) + metadata_bytes + payload

    def _unpack(self, data: bytes) -> Tuple[Dict, bytes]:
        if len(data) < BATCH_HEADER_STRUCT.size:
            raise ValueError("Invalid HCXB archive: header too short")
        magic, version, metadata_size, payload_size = BATCH_HEADER_STRUCT.unpack(data[:BATCH_HEADER_STRUCT.size])
        if magic != HCXB_MAGIC:
            raise ValueError("Invalid HCXB magic")
        if version != HCXB_VERSION:
            raise ValueError(f"Unsupported HCXB version: {version}")
        if metadata_size > MAX_METADATA_BYTES:
            raise ValueError("Invalid HCXB archive: metadata too large")

        metadata_start = BATCH_HEADER_STRUCT.size
        metadata_end = metadata_start + metadata_size
        payload_end = metadata_end + payload_size
        if payload_end > len(data):
            raise ValueError("Invalid HCXB archive: truncated metadata or payload")
        if payload_end != len(data):
            raise ValueError("Invalid HCXB archive: trailing bytes after payload")

        metadata = json.loads(data[metadata_start:metadata_end].decode("utf-8"))
        payload = data[metadata_end:payload_end]
        return metadata, payload

    def _train_dictionary(self, file_contents: List[bytes]):
        samples = []
        for data in file_contents:
            if not data:
                continue
            if len(data) <= 8192:
                samples.append(data)
            else:
                samples.append(data[:8192])
                mid = len(data) // 2
                samples.append(data[mid:mid + 8192])
                samples.append(data[-8192:])

        if len(samples) < 2:
            return None

        total_sample_size = sum(len(sample) for sample in samples)
        if total_sample_size < 2048:
            return None

        dict_size = min(65536, max(1024, total_sample_size // 16))
        try:
            return zstd.train_dictionary(dict_size, samples)
        except zstd.ZstdError:
            return None
