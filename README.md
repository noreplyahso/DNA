# DNA Compressor Pro v1.0

DNA Compressor Pro is a high-performance image compression utility designed for both general-purpose use and scientific analysis. It features a unique **DNA Encoding** approach that separates image structure from high-frequency details (noise), alongside a highly efficient **Direct Lossless** mode.

---

## 🏗 Project Architecture & Structure

### 📂 File Structure
```text
DNACompressorPro/
├── core/
│   └── encoder.py         # HCX Core Engine (Compression, Decompression, DNA Encoding)
├── ui/
│   ├── main_window.py     # Main GUI Logic & Multi-threaded Worker orchestration
│   ├── preview_dialog.py  # Image Comparison UI & Difference Flow visualization
│   └── styles.qss         # Global Dark-Mode styling (QSS)
├── main.py                 # Application Entry Point
├── adversarial_test.py     # Security & Robustness validation suite
├── benchmark_speed.py      # Performance & Ratio benchmarking tool
├── test_extraction.py      # End-to-end verification of the HCX format
├── test_fix_threads.py     # Multi-thread stress test for the encoding engine
├── requirements.txt        # Python dependency manifest
└── README.md               # You are here
```

### 🧬 Data Flow Diagram
```mermaid
graph TD
    A[Raw Image] --> B{Encoder Mode Select}
    B -->|Direct Lossless| C[Zstandard Compression]
    B -->|DNA Lossy| D[OpenCV Median Filter]
    B -->|DNA Lossless| D
    
    D --> E[Structure Channel]
    B -->|DNA Lossless| F[Noise/Residual Channel]
    
    E --> G[Zstandard Storage]
    F --> G
    C --> G[HCX File Stream]
    
    G --> H[HCX Storage with CRC32 Checksum]
```

---

## 🚀 Key Features

- **Direct Lossless Compression**: Optimized for screenshots, documents, and UI elements. Typically matches or beats PNG ratios.
- **DNA Encoding**:
  - **DNA Lossy**: High compression by focusing on image structure using optimized median filtering.
  - **DNA Lossless**: Pixel-perfect reconstruction while maintaining structural separation for scientific analysis.
- **RGBA Support**: Full support for transparency (Alpha channel), including macOS screenshots.
- **Hardened Security**: 
    - **Header Protection**: Validates Magic Bytes and versioning.
    - **Dimension Capping**: Prevents OOM attacks by capping resolution at 100MP.
    - **Integrity Checks**: Uses CRC32 checksums to detect data corruption or tampering.
- **Modern UI**: Clean, dark-mode interface built with PySide6.
- **Extreme Speed**: Powered by OpenCV and multi-threaded processing.

---

## 🛠 Installation

### Prerequisites
- Python 3.9+
- pip

### Setup
1. Clone the repository:
   ```bash
   git clone <your-repo-url>
   cd DNACompressorPro
   ```

2. Create and activate a virtual environment:
   ```bash
   python3 -m venv venv
   source venv/bin/activate  # On macOS/Linux
   ```

3. Install dependencies:
   ```bash
   pip install PySide6 numpy zstandard opencv-python
   ```

---

## 📖 Usage

Run the main application:
```bash
python3 main.py
```

1. **Browse Folder**: Select the directory containing your images.
2. **Set Output Folder**: Choose where you want the compressed `.hcx` files to be saved.
3. **Select Mode**:
   - **Compress (Direct)**: Recommended for most uses.
   - **Compress (DNA Lossy/Lossless)**: Recommended for scientific/photographic analysis.
4. **Extract Archive**: Select an `.hcx_archive` folder to restore the original images.

---

## 🔬 Technology Stack

- **GUI Framework**: PySide6 (Qt for Python)
- **Compression Engine**: Facebook Zstandard (Zstd)
- **Image Processing**: OpenCV, NumPy
- **Parallel Computing**: Python `ThreadPoolExecutor`

---

## ⚖️ License
MIT License - see [LICENSE](LICENSE) for details.
