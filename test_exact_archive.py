import hashlib
import os
import tempfile

import cv2
import numpy as np
import zstandard as zstd

from core.archive import ExactArchive, ExactBatchArchive, _zstd_decompress_exact as _archive_zstd_decompress_exact
from core.encoder import DNAEncoder, CompressionMode, HCXHeader, PixelFormat


def _minimal_tiff(width, height, pixels):
    entries = []

    def short_value(value):
        return int(value).to_bytes(2, "little") + b"\x00\x00"

    def long_value(value):
        return int(value).to_bytes(4, "little")

    entries.append((256, 4, 1, long_value(width)))  # ImageWidth
    entries.append((257, 4, 1, long_value(height)))  # ImageLength
    entries.append((258, 3, 1, short_value(8)))  # BitsPerSample
    entries.append((259, 3, 1, short_value(1)))  # Compression: none
    entries.append((262, 3, 1, short_value(1)))  # Photometric: min-is-black
    entries.append((273, 4, 1, None))  # StripOffsets
    entries.append((277, 3, 1, short_value(1)))  # SamplesPerPixel
    entries.append((278, 4, 1, long_value(height)))  # RowsPerStrip
    entries.append((279, 4, 1, long_value(len(pixels))))  # StripByteCounts

    ifd_size = 2 + len(entries) * 12 + 4
    pixel_offset = 8 + ifd_size
    entries[5] = (273, 4, 1, long_value(pixel_offset))

    out = bytearray()
    out.extend(b"II")
    out.extend((42).to_bytes(2, "little"))
    out.extend((8).to_bytes(4, "little"))
    out.extend(len(entries).to_bytes(2, "little"))
    for tag, value_type, count, value in entries:
        out.extend(tag.to_bytes(2, "little"))
        out.extend(value_type.to_bytes(2, "little"))
        out.extend(count.to_bytes(4, "little"))
        out.extend(value)
    out.extend((0).to_bytes(4, "little"))
    out.extend(pixels)
    return bytes(out)


def _write_sample(path, image, params=None):
    ok = cv2.imwrite(path, image, params or [])
    if not ok:
        raise RuntimeError(f"Could not write sample image: {path}")


def _assert_value_error(func, message):
    try:
        func()
    except ValueError:
        return
    raise AssertionError(message)


def _pack_codec_payload(archive, original, codec_id, payload, params=None):
    metadata = {
        "version": 4,
        "original_filename": "payload.bin",
        "original_ext": ".bin",
        "original_size": len(original),
        "sha256": hashlib.sha256(original).hexdigest(),
        "created_at": 0,
        "codec_id": codec_id,
        "codec_params": params or {},
        "payload_size": len(payload),
    }
    return archive._pack(metadata, payload, original)


def test_exact_archive_roundtrip():
    archive = ExactArchive()

    with tempfile.TemporaryDirectory() as tmp:
        samples = []

        png = np.zeros((128, 128, 4), dtype=np.uint8)
        png[..., 3] = 255
        png[24:104, 24:104, :3] = (0, 180, 40)
        png_path = os.path.join(tmp, "alpha.png")
        _write_sample(png_path, png)
        samples.append(png_path)

        jpg = np.full((160, 240, 3), 255, dtype=np.uint8)
        cv2.putText(jpg, "JPEG", (20, 90), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (0, 0, 0), 3, cv2.LINE_AA)
        jpg_path = os.path.join(tmp, "photo.jpg")
        _write_sample(jpg_path, jpg, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        samples.append(jpg_path)

        bmp = np.zeros((128, 192, 3), dtype=np.uint8)
        cv2.rectangle(bmp, (20, 20), (170, 100), (255, 100, 0), -1)
        bmp_path = os.path.join(tmp, "screen.bmp")
        _write_sample(bmp_path, bmp)
        samples.append(bmp_path)

        gradient_bmp = np.tile(np.arange(256, dtype=np.uint8), (256, 1))
        gradient_bmp_path = os.path.join(tmp, "gradient.bmp")
        _write_sample(gradient_bmp_path, gradient_bmp)
        samples.append(gradient_bmp_path)

        for path in samples:
            with open(path, "rb") as f:
                original = f.read()

            encoded = archive.encode_file(path)
            restored, metadata = archive.decode_archive(encoded.data)
            output_dir = os.path.join(tmp, "out")
            os.makedirs(output_dir, exist_ok=True)
            output_path, output_metadata = archive.decode_to_file(encoded.data, output_dir)

            assert restored == original
            with open(output_path, "rb") as f:
                assert f.read() == original
            assert metadata["original_filename"] == os.path.basename(path)
            assert output_metadata["original_filename"] == os.path.basename(path)
            assert metadata["original_size"] == len(original)
            if os.path.basename(path) == "gradient.bmp":
                assert metadata["codec_id"] == "BMP_FILTER_ZSTD"
            print(
                f"{os.path.basename(path)}: codec={metadata['codec_id']} "
                f"original={len(original)} archive={len(encoded.data)}"
            )

            tampered = bytearray(encoded.data)
            tampered[-1] ^= 0x01
            try:
                archive.decode_archive(bytes(tampered))
            except ValueError:
                pass
            else:
                raise AssertionError("Tampered exact archive was accepted")

        rle_source = b"A" * 200 + b"BCDE" * 8 + b"\x00" * 130
        rle_encoded = archive._rle_encode(rle_source)
        assert archive._rle_decode(rle_encoded, len(rle_source)) == rle_source

        png_candidate = archive._encode_png_idat_split(open(png_path, "rb").read(), png_path)
        assert png_candidate is not None
        assert archive._decode_candidate(
            png_candidate.codec_id, png_candidate.payload, png_candidate.params
        ) == open(png_path, "rb").read()

        tiff_path = os.path.join(tmp, "minimal.tif")
        tiff_pixels = bytes(np.tile(np.arange(64, dtype=np.uint8), (64, 1)).ravel())
        with open(tiff_path, "wb") as f:
            f.write(_minimal_tiff(64, 64, tiff_pixels))
        with open(tiff_path, "rb") as f:
            tiff_bytes = f.read()
        tiff_candidate = archive._encode_tiff_strip_split(tiff_bytes, tiff_path)
        assert tiff_candidate is not None
        assert archive._decode_candidate(
            tiff_candidate.codec_id, tiff_candidate.payload, tiff_candidate.params
        ) == tiff_bytes

        with open(jpg_path, "rb") as f:
            jpg_bytes = f.read()
        jpeg_candidate = archive._encode_jpeg_scan_split(jpg_bytes, jpg_path)
        assert jpeg_candidate is not None
        assert archive._decode_candidate(
            jpeg_candidate.codec_id, jpeg_candidate.payload, jpeg_candidate.params
        ) == jpg_bytes


def test_exact_batch_archive_roundtrip():
    batch = ExactBatchArchive()

    with tempfile.TemporaryDirectory() as tmp:
        paths = []
        for idx in range(5):
            img = np.full((96, 128, 3), 240, dtype=np.uint8)
            cv2.rectangle(img, (10, 10), (118, 86), (20 + idx, 120, 200), 2)
            cv2.putText(img, f"IMG {idx}", (18, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 2, cv2.LINE_AA)
            path = os.path.join(tmp, f"batch_{idx}.png")
            _write_sample(path, img)
            paths.append(path)

        encoded = batch.encode_files(paths)
        restored, metadata = batch.decode_archive(encoded.data)
        restored_map = {filename: data for filename, data in restored}

        assert len(restored) == len(paths)
        for path in paths:
            with open(path, "rb") as f:
                original = f.read()
            assert restored_map[os.path.basename(path)] == original

        output_dir = os.path.join(tmp, "batch_out")
        output_paths, output_metadata = batch.decode_to_folder(encoded.data, output_dir)
        assert len(output_paths) == len(paths)
        assert len(output_metadata["files"]) == len(paths)
        for path in output_paths:
            with open(os.path.join(tmp, os.path.basename(path)), "rb") as original_file:
                original = original_file.read()
            with open(path, "rb") as restored_file:
                assert restored_file.read() == original

        print(
            f"batch: files={len(paths)} original={sum(os.path.getsize(p) for p in paths)} "
            f"archive={len(encoded.data)} dictionary={metadata.get('dictionary_size', 0)}"
        )


def test_exact_archive_large_file_policy_is_adaptive():
    archive = ExactArchive()
    assert archive._zstd_levels_for_size(archive.medium_file_threshold - 1) == (3, 9, 19, 22)
    assert archive._zstd_levels_for_size(archive.medium_file_threshold) == (3, 9, 19)
    assert archive._zstd_levels_for_size(archive.large_file_threshold) == (3, 9)
    assert archive._zstd_levels_for_size(archive.huge_file_threshold) == (3,)

    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "adaptive.bin")
        with open(path, "wb") as f:
            f.write(b"A" * 4096)

        archive.verify_during_encode_limit = 0
        result = archive.encode_file(path)
        restored, metadata = archive.decode_archive(result.data)

        assert restored == b"A" * 4096
        assert metadata["verified_during_encode"] is False


def test_batch_archive_uses_exact_codecs():
    batch = ExactBatchArchive()

    with tempfile.TemporaryDirectory() as tmp:
        gradient_bmp = np.tile(np.arange(256, dtype=np.uint8), (256, 1))
        path = os.path.join(tmp, "gradient.bmp")
        _write_sample(path, gradient_bmp)

        encoded = batch.encode_files([path])
        restored, metadata = batch.decode_archive(encoded.data)

        with open(path, "rb") as f:
            original = f.read()
        assert restored == [("gradient.bmp", original)]
        assert metadata["files"][0]["codec_id"] == "BMP_FILTER_ZSTD"


def test_strict_trailing_bytes_rejected():
    archive = ExactArchive()
    batch = ExactBatchArchive()

    with tempfile.TemporaryDirectory() as tmp:
        img = np.full((64, 64, 3), 32, dtype=np.uint8)
        cv2.circle(img, (32, 32), 18, (200, 40, 80), -1)
        path = os.path.join(tmp, "strict.png")
        _write_sample(path, img)

        encoded = archive.encode_file(path)
        _assert_value_error(
            lambda: archive.decode_archive(encoded.data + b"junk"),
            "HCX4 archive with trailing bytes was accepted",
        )

        batch_encoded = batch.encode_files([path])
        _assert_value_error(
            lambda: batch.decode_archive(batch_encoded.data + b"junk"),
            "HCXB archive with trailing bytes was accepted",
        )

        legacy = DNAEncoder().encode(img, CompressionMode.LOSSLESS)
        _assert_value_error(
            lambda: DNAEncoder().decode(legacy + b"junk"),
            "Legacy HCX archive with trailing bytes was accepted",
        )


def test_legacy_hcx_rejects_invalid_header_fields():
    invalid_pixel_format = HCXHeader(
        mode=CompressionMode.LOSSLESS,
        pixel_format=99,
        width=8,
        height=8,
        channels=1,
        structure_size=0,
    ).pack()
    _assert_value_error(
        lambda: DNAEncoder().decode(invalid_pixel_format),
        "Legacy HCX accepted an invalid pixel format",
    )

    invalid_channels = HCXHeader(
        mode=CompressionMode.LOSSLESS,
        pixel_format=PixelFormat.RGB8,
        width=8,
        height=8,
        channels=1,
        structure_size=0,
    ).pack()
    _assert_value_error(
        lambda: DNAEncoder().decode(invalid_channels),
        "Legacy HCX accepted an invalid RGB channel count",
    )


def test_legacy_hcx_rejects_concatenated_zstd_frames():
    encoder = DNAEncoder()
    image = np.arange(16, dtype=np.uint8).reshape(4, 4)
    compressor = zstd.ZstdCompressor(level=1)
    payload = compressor.compress(image.tobytes()) + compressor.compress(b"")
    header = HCXHeader(
        mode=CompressionMode.LOSSLESS,
        pixel_format=PixelFormat.MONO8,
        width=4,
        height=4,
        channels=1,
        filter_size=0,
        zstd_level=1,
        checksum=encoder._checksum(image),
        structure_size=len(payload),
        noise_size=0,
    ).pack()

    _assert_value_error(
        lambda: encoder.decode(header + payload),
        "Legacy HCX accepted concatenated Zstd frames",
    )


def test_safe_decode_does_not_overwrite_existing_files():
    archive = ExactArchive()
    batch = ExactBatchArchive()

    with tempfile.TemporaryDirectory() as tmp:
        img = np.zeros((72, 96, 3), dtype=np.uint8)
        cv2.putText(img, "SAFE", (8, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
        path = os.path.join(tmp, "safe.png")
        _write_sample(path, img)
        with open(path, "rb") as f:
            original = f.read()

        output_dir = os.path.join(tmp, "out")
        os.makedirs(output_dir, exist_ok=True)
        conflict_path = os.path.join(output_dir, "safe.png")
        with open(conflict_path, "wb") as f:
            f.write(b"keep-existing")

        encoded = archive.encode_file(path)
        restored_path, _ = archive.decode_to_file(encoded.data, output_dir)

        assert restored_path != conflict_path
        with open(conflict_path, "rb") as f:
            assert f.read() == b"keep-existing"
        with open(restored_path, "rb") as f:
            assert f.read() == original

        restored_path_again, _ = archive.decode_to_file(encoded.data, output_dir)
        assert restored_path_again == restored_path

        batch_encoded = batch.encode_files([path])
        batch_paths, _ = batch.decode_to_folder(batch_encoded.data, output_dir)
        assert batch_paths == [restored_path]


def test_batch_archive_preserves_relative_paths():
    batch = ExactBatchArchive()

    with tempfile.TemporaryDirectory() as tmp:
        originals = {}
        for dirname, value in (("a", 60), ("b", 180)):
            folder = os.path.join(tmp, dirname)
            os.makedirs(folder, exist_ok=True)
            img = np.full((32, 32, 3), value, dtype=np.uint8)
            path = os.path.join(folder, "same.png")
            _write_sample(path, img)
            archive_name = f"{dirname}/same.png"
            with open(path, "rb") as f:
                originals[archive_name] = f.read()

        encoded = batch.encode_files([os.path.join(tmp, "a", "same.png"), os.path.join(tmp, "b", "same.png")])
        restored, metadata = batch.decode_archive(encoded.data)
        restored_map = {filename: data for filename, data in restored}

        assert set(restored_map) == set(originals)
        assert {entry["filename"] for entry in metadata["files"]} == set(originals)
        for filename, original in originals.items():
            assert restored_map[filename] == original

        output_dir = os.path.join(tmp, "out")
        output_paths, _ = batch.decode_to_folder(encoded.data, output_dir)
        assert {os.path.relpath(path, output_dir).replace(os.sep, "/") for path in output_paths} == set(originals)
        for filename, original in originals.items():
            with open(os.path.join(output_dir, *filename.split("/")), "rb") as f:
                assert f.read() == original


def test_batch_archive_rejects_unsafe_filenames():
    batch = ExactBatchArchive()
    payload = b"data"
    metadata = {
        "version": 1,
        "created_at": 0,
        "dictionary_size": 0,
        "files": [
            {
                "filename": "../evil.png",
                "original_size": len(payload),
                "sha256": hashlib.sha256(payload).hexdigest(),
                "codec_id": "STORE",
                "codec_params": {},
                "payload_size": len(payload),
            }
        ],
    }

    _assert_value_error(
        lambda: batch.decode_archive(batch._pack(metadata, payload)),
        "Batch archive accepted unsafe relative filename",
    )


def test_archive_rejects_malformed_metadata():
    archive = ExactArchive()
    original = b"abc"
    payload = zstd.ZstdCompressor(level=1).compress(original)

    missing_codec = {
        "version": 4,
        "original_filename": "bad.bin",
        "original_size": len(original),
        "sha256": hashlib.sha256(original).hexdigest(),
        "payload_size": len(payload),
    }
    _assert_value_error(
        lambda: archive.decode_archive(archive._pack(missing_codec, payload, original)),
        "HCX4 accepted metadata without codec_id",
    )

    wrong_header_metadata_size = {
        **missing_codec,
        "codec_id": "ZSTD_RAW",
        "codec_params": {"level": 1},
        "original_size": len(original) + 1,
    }
    _assert_value_error(
        lambda: archive.decode_archive(archive._pack(wrong_header_metadata_size, payload, original)),
        "HCX4 accepted mismatched metadata/header original_size",
    )

    invalid_filename_type = {
        **missing_codec,
        "original_filename": 123,
        "codec_id": "ZSTD_RAW",
        "codec_params": {"level": 1},
    }
    _assert_value_error(
        lambda: archive.decode_archive(archive._pack(invalid_filename_type, payload, original)),
        "HCX4 accepted non-string original_filename metadata",
    )

    bool_payload_size = {
        "version": 4,
        "original_filename": "bool.bin",
        "original_size": 1,
        "sha256": hashlib.sha256(b"x").hexdigest(),
        "codec_id": "STORE",
        "codec_params": {},
        "payload_size": True,
    }
    _assert_value_error(
        lambda: archive.decode_archive(archive._pack(bool_payload_size, b"x", b"x")),
        "HCX4 accepted boolean payload_size metadata",
    )


def test_batch_archive_rejects_malformed_metadata():
    batch = ExactBatchArchive()
    payload = b"abc"
    valid_file = {
        "filename": "ok.bin",
        "original_size": len(payload),
        "sha256": hashlib.sha256(payload).hexdigest(),
        "codec_id": "STORE",
        "codec_params": {},
        "payload_size": len(payload),
    }

    invalid_files = {
        "version": 1,
        "created_at": 0,
        "dictionary_size": 0,
        "files": "not-a-list",
    }
    _assert_value_error(
        lambda: batch.decode_archive(batch._pack(invalid_files, payload)),
        "HCXB accepted files metadata that is not a list",
    )

    _assert_value_error(
        lambda: batch.decode_archive(batch._pack([], b"")),
        "HCXB accepted non-object top-level metadata",
    )

    bool_version = {
        "version": True,
        "created_at": 0,
        "dictionary_size": 0,
        "files": [valid_file],
    }
    _assert_value_error(
        lambda: batch.decode_archive(batch._pack(bool_version, payload)),
        "HCXB accepted boolean version metadata",
    )

    missing_filename = {
        "version": 1,
        "created_at": 0,
        "dictionary_size": 0,
        "files": [{key: value for key, value in valid_file.items() if key != "filename"}],
    }
    _assert_value_error(
        lambda: batch.decode_archive(batch._pack(missing_filename, payload)),
        "HCXB accepted file metadata without filename",
    )


def test_codec_payload_trailing_bytes_rejected():
    archive = ExactArchive()

    with tempfile.TemporaryDirectory() as tmp:
        original = b"A" * 512 + b"BCDE" * 64
        rle_candidate = archive._encode_byte_rle(original)
        assert rle_candidate is not None
        _assert_value_error(
            lambda: archive.decode_archive(
                _pack_codec_payload(
                    archive,
                    original,
                    rle_candidate.codec_id,
                    rle_candidate.payload + b"junk",
                    rle_candidate.params,
                )
            ),
            "BYTE_RLE_ZSTD accepted trailing payload data",
        )

        compressed = zstd.ZstdCompressor(level=3).compress(original)
        _assert_value_error(
            lambda: archive.decode_archive(
                _pack_codec_payload(archive, original, "ZSTD_RAW", compressed + b"junk", {"level": 3})
            ),
            "ZSTD_RAW accepted trailing frame data",
        )

        frame_a = zstd.ZstdCompressor(level=1).compress(b"abc")
        frame_b = zstd.ZstdCompressor(level=1).compress(b"")
        _assert_value_error(
            lambda: _archive_zstd_decompress_exact(frame_a + frame_b, max_output_size=16),
            "Zstd helper accepted concatenated frames with capped output",
        )

        unknown_size_compressor = zstd.ZstdCompressor(level=1, write_content_size=False)
        unknown_frame_a = unknown_size_compressor.compress(b"abc")
        unknown_frame_b = unknown_size_compressor.compress(b"")
        _assert_value_error(
            lambda: _archive_zstd_decompress_exact(unknown_frame_a + unknown_frame_b, max_output_size=16),
            "Zstd helper accepted concatenated unknown-size frames",
        )

        img = np.zeros((64, 64, 4), dtype=np.uint8)
        img[..., 3] = 255
        cv2.rectangle(img, (12, 12), (52, 52), (15, 180, 90, 255), -1)
        png_path = os.path.join(tmp, "split.png")
        _write_sample(png_path, img)
        with open(png_path, "rb") as f:
            png_bytes = f.read()

        png_candidate = archive._encode_png_idat_split(png_bytes, png_path)
        assert png_candidate is not None
        _assert_value_error(
            lambda: archive.decode_archive(
                _pack_codec_payload(
                    archive,
                    png_bytes,
                    png_candidate.codec_id,
                    png_candidate.payload + b"junk",
                    png_candidate.params,
                )
            ),
            "Split payload accepted trailing data",
        )


def test_zstd_declared_output_larger_than_archive_size_rejected():
    archive = ExactArchive()
    original = b"x"
    oversized_payload = zstd.ZstdCompressor(level=1).compress(b"A" * 4096)
    data = _pack_codec_payload(archive, original, "ZSTD_RAW", oversized_payload, {"level": 1})

    _assert_value_error(
        lambda: archive.decode_archive(data),
        "Archive accepted Zstd payload declaring a larger output than original_size",
    )


if __name__ == "__main__":
    test_exact_archive_roundtrip()
    test_exact_batch_archive_roundtrip()
    test_exact_archive_large_file_policy_is_adaptive()
    test_batch_archive_uses_exact_codecs()
    test_strict_trailing_bytes_rejected()
    test_legacy_hcx_rejects_invalid_header_fields()
    test_legacy_hcx_rejects_concatenated_zstd_frames()
    test_safe_decode_does_not_overwrite_existing_files()
    test_batch_archive_preserves_relative_paths()
    test_batch_archive_rejects_unsafe_filenames()
    test_archive_rejects_malformed_metadata()
    test_batch_archive_rejects_malformed_metadata()
    test_codec_payload_trailing_bytes_rejected()
    test_zstd_declared_output_larger_than_archive_size_rejected()
    print("Exact archive round-trip tests passed.")
