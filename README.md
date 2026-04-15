# DNA Compressor Pro v1.0

DNA Compressor Pro is a desktop image compression tool built around a custom `HCX` container. The primary mode is now `Archive Exact (Best Size)`, which restores the original image file byte-for-byte while selecting the smallest practical codec candidate.

## Project Structure
```text
DNACompressorPro/
|-- core/
|   `-- encoder.py            # HCX encode/decode engine
|-- ui/
|   |-- main_window.py        # Main GUI workflow
|   |-- preview_dialog.py     # Compression preview dialog
|   `-- styles.qss            # App styling
|-- audit/
|   |-- __init__.py
|   `-- rigorous_audit.py     # Extended audit and stress suite
|-- main.py                   # Application entry point
|-- adversarial_test.py       # Corruption and malformed-input checks
|-- benchmark_exact_archive.py # Exact archive ratio benchmark
|-- test_fix_threads.py       # Concurrent encode/decode stress test
|-- test_exact_archive.py     # Byte-exact HCX v4 archive regression test
|-- test_size_opt.py          # Size and lossless regression check
|-- test_zstd_thread.py       # Thread-local Zstd decompressor test
|-- requirements.txt
`-- README.md
```

## Core Behavior
- `Archive Exact (Best Size)`: stores original file bytes in HCX v4 using the smallest practical codec candidate. Small files use exhaustive verification; large files use an adaptive policy to avoid multi-hour encode times.
- `LOSSLESS`: stores the raw image bytes in a Zstandard frame.
- `DNA_LOSSY`: median-filters the image and stores only the structure channel.
- `DNA_LOSSLESS`: stores both the structure channel and the residual channel for exact reconstruction.
- `HCX4` exact archives include original filename, extension, size, SHA-256, selected codec, and payload metadata.
- Legacy pixel modes keep `HCX1` headers with dimensions, pixel format, original extension, CRC32 checksum, and audit metadata.

## Exact Archive Codecs
- `STORE`: stores the original file bytes unchanged.
- `ZSTD_RAW`: compresses the original file bytes directly with multiple Zstandard levels.
- `BYTE_RLE_ZSTD`: run-length encodes repeated bytes, then applies Zstandard.
- `BMP_FILTER_ZSTD`: parses uncompressed BMP pixel rows, applies reversible predictors (`raw`, `left`, `up`, `average`, `paeth`), then applies Zstandard.
- `PNG_IDAT_SPLIT_ZSTD`: splits PNG IDAT data from the exact chunk frame and compresses both streams separately.
- `TIFF_STRIP_SPLIT_ZSTD`: splits uncompressed TIFF strip data from the exact file frame and compresses both streams separately.
- `JPEG_SCAN_SPLIT_ZSTD`: splits JPEG entropy-coded scan data from the exact marker/metadata frame and compresses both streams separately.
- `HCXBATCH`: stores multiple files in one byte-exact folder pack, preserves relative paths, and can use a shared Zstandard dictionary.

For large files, HCX4 automatically skips Python-level RLE/BMP/split transforms and high Zstandard levels that are unlikely to repay their runtime. Files >= 1 GiB use Zstandard level 3 only, preserving byte-exact restoration while keeping encode time practical.

## Supported Formats
- Input images: `.png`, `.jpg`, `.jpeg`, `.tif`, `.tiff`, `.bmp`
- Output archive format: `.hcx`
- Pixel formats in the engine: `MONO8`, `MONO12`, `RGB8`, `RGBA8`

## Installation
### Prerequisites
- Python 3.9+
- pip

### Setup
1. Clone the repository:
   ```bash
   git clone https://github.com/ahsocode/DNACompressorPro.git
   cd DNACompressorPro
   ```
2. Create and activate a virtual environment:
   ```bash
   python -m venv .venv
   .venv\Scripts\activate      # Windows PowerShell
   ```
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate   # macOS/Linux
   ```
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Usage
Run the desktop app:
```bash
python main.py
```

Typical workflow:
1. Browse to a folder that contains source images or `.hcx` files.
2. Set an output folder, or let the app create a default archive/extraction folder.
3. Choose `Archive Exact (Best Size)` for per-file byte-exact restoration, `Archive Folder Pack` for a shared-dictionary batch archive, or a legacy DNA mode for pixel-level experiments.
4. Use `Preview Comparison` on a source image for an on-the-fly DNA lossy preview, or on an `.hcx` file when the original reference is available nearby.

## Validation Scripts
```bash
python test_size_opt.py
python test_exact_archive.py
python test_fix_threads.py
python test_zstd_thread.py
python adversarial_test.py
python audit/rigorous_audit.py
```

Benchmark exact archive ratios:
```bash
python benchmark_exact_archive.py path\to\images --batch
```

## Technology Stack
- PySide6
- NumPy
- OpenCV
- Zstandard
- ThreadPoolExecutor

## License
No license file is present in this checkout. Add one before distributing the project as open source.
