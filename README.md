# DNA Compressor Pro v1.0

DNA Compressor Pro is a high-performance image compression utility designed for both general-purpose use and scientific analysis. It features a unique "DNA" encoding approach that separates image structure from high-frequency details (noise), alongside a highly efficient direct lossless mode.

## 🚀 Key Features

- **Direct Lossless Compression**: Optimized for screenshots, documents, and UI elements. Typically matches or beats PNG ratios.
- **DNA Encoding**:
  - **DNA Lossy**: High compression by focusing on image structure using optimized median filtering.
  - **DNA Lossless**: Pixel-perfect reconstruction while maintaining the structural separation for scientific analysis.
- **RGBA Support**: Full support for images with transparency (Alpha channel), including macOS screenshots.
- **Extreme Speed**:
  - Powered by OpenCV's hardware-accelerated algorithms.
  - **Parallel Processing**: Utilizes all available CPU cores to compress entire folders in seconds.
- **Modern UI**: Clean, dark-mode interface built with PySide6.
- **Custom Output Control**: Choose exactly where your files are saved.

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
   pip install PySide6 numpy zstandard scipy opencv-python
   ```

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

## 🔬 Technology Stack

- **GUI**: PySide6 (Qt)
- **Engine**: Python
- **Compression**: Zstandard (FB)
- **Image Processing**: OpenCV, NumPy

## ⚖️ License
MIT License - see [LICENSE](LICENSE) for details.
