import argparse
import os
import sys

from core.archive import ExactArchive, ExactBatchArchive


IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")


def iter_image_files(path: str, recursive: bool):
    if os.path.isfile(path):
        if path.lower().endswith(IMAGE_EXTENSIONS):
            yield os.path.abspath(path)
        return

    if recursive:
        for root, _, filenames in os.walk(path):
            for filename in filenames:
                if filename.lower().endswith(IMAGE_EXTENSIONS):
                    yield os.path.abspath(os.path.join(root, filename))
        return

    for filename in os.listdir(path):
        full_path = os.path.join(path, filename)
        if os.path.isfile(full_path) and filename.lower().endswith(IMAGE_EXTENSIONS):
            yield os.path.abspath(full_path)


def format_size(value: int) -> str:
    units = ("B", "KB", "MB", "GB")
    size = float(value)
    for unit in units:
        if size < 1024 or unit == units[-1]:
            return f"{size:.1f} {unit}" if unit != "B" else f"{value} B"
        size /= 1024
    return f"{value} B"


def benchmark_files(files, display_root=None):
    archive = ExactArchive()
    total_original = 0
    total_archive = 0
    failures = []

    print("file\tcodec\toriginal\tarchive\tsaving\texact")
    for path in files:
        try:
            with open(path, "rb") as f:
                original = f.read()

            result = archive.encode_file(path)
            restored, metadata = archive.decode_archive(result.data)
            exact = restored == original
            original_size = len(original)
            archive_size = len(result.data)
            saving = (1 - archive_size / original_size) * 100 if original_size else 0.0
            total_original += original_size
            total_archive += archive_size

            display_name = os.path.relpath(path, display_root) if display_root else os.path.basename(path)
            print(
                f"{display_name}\t"
                f"{metadata.get('codec_id', 'UNKNOWN')}\t"
                f"{format_size(original_size)}\t"
                f"{format_size(archive_size)}\t"
                f"{saving:.2f}%\t"
                f"{'yes' if exact else 'no'}"
            )
            if not exact:
                failures.append(f"{path}: restored bytes differ")
        except Exception as exc:
            failures.append(f"{path}: {exc}")
            display_name = os.path.relpath(path, display_root) if display_root else os.path.basename(path)
            print(f"{display_name}\tERROR\t-\t-\t-\tno")

    return total_original, total_archive, failures


def benchmark_batch(files, root_dir=None):
    batch = ExactBatchArchive()
    result = batch.encode_files(files, root_dir=root_dir)
    restored, metadata = batch.decode_archive(result.data)

    sorted_files = sorted(os.path.abspath(path) for path in files)
    archive_root = ExactBatchArchive._archive_root(sorted_files, root_dir=root_dir)
    expected = {}
    total_original = 0
    for path in sorted_files:
        with open(path, "rb") as f:
            original = f.read()
        total_original += len(original)
        expected[ExactBatchArchive._archive_filename(path, archive_root)] = original

    restored_map = {filename: data for filename, data in restored}
    metadata_names = {entry["filename"] for entry in metadata["files"]}
    exact = restored_map == expected and metadata_names == set(expected)

    saving = (1 - len(result.data) / total_original) * 100 if total_original else 0.0
    print("\nbatch")
    print(f"files\t{len(files)}")
    print(f"codec\tHCXBATCH")
    print(f"dictionary\t{format_size(metadata.get('dictionary_size', 0))}")
    print(f"original\t{format_size(total_original)}")
    print(f"archive\t{format_size(len(result.data))}")
    print(f"saving\t{saving:.2f}%")
    print(f"exact\t{'yes' if exact else 'no'}")
    return exact


def main():
    parser = argparse.ArgumentParser(description="Benchmark byte-exact HCX4 image archives.")
    parser.add_argument("path", help="Image file or folder to benchmark")
    parser.add_argument("--recursive", action="store_true", help="Scan folders recursively")
    parser.add_argument("--batch", action="store_true", help="Also benchmark one HCXB batch archive")
    args = parser.parse_args()

    files = list(iter_image_files(args.path, args.recursive))
    if not files:
        print("No supported image files found.", file=sys.stderr)
        return 2

    root_dir = os.path.abspath(args.path) if os.path.isdir(args.path) else None
    total_original, total_archive, failures = benchmark_files(files, display_root=root_dir)
    total_saving = (1 - total_archive / total_original) * 100 if total_original else 0.0

    print("\ntotal")
    print(f"files\t{len(files)}")
    print(f"original\t{format_size(total_original)}")
    print(f"archive\t{format_size(total_archive)}")
    print(f"saving\t{total_saving:.2f}%")

    if args.batch:
        try:
            if not benchmark_batch(files, root_dir=root_dir):
                failures.append("batch: restored bytes differ")
        except Exception as exc:
            failures.append(f"batch: {exc}")
            print(f"\nbatch\tERROR\t{exc}")

    if failures:
        print("\nfailures", file=sys.stderr)
        for failure in failures[:20]:
            print(failure, file=sys.stderr)
        if len(failures) > 20:
            print(f"... and {len(failures) - 20} more", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
