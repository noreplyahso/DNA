import os
import time
from PySide6.QtWidgets import (QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, 
                             QTableWidget, QTableWidgetItem, QPushButton, 
                             QProgressBar, QLabel, QFileDialog, QToolBar, 
                             QStatusBar, QMessageBox, QAbstractItemView, QHeaderView)
from PySide6.QtCore import Qt, QThread, Signal, QSize, QMutex, QWaitCondition, QMutexLocker
from concurrent.futures import ThreadPoolExecutor
from core.encoder import DNAEncoder, CompressionMode
from ui.preview_dialog import PreviewDialog
import numpy as np
import cv2

class WorkerThread(QThread):
    progress = Signal(int, str)
    finished = Signal(dict)
    error = Signal(str)

    def __init__(self, task_type, folder_path, output_path, mode=None, ultra=False):
        super().__init__()
        self.task_type = task_type
        self.folder_path = folder_path
        self.output_path = output_path
        self.mode = mode
        self.ultra = ultra
        self.encoder = DNAEncoder()
        self.mutex = QMutex()
        self._is_cancelled = False

    def run(self):
        try:
            if self.task_type == "compress":
                self.run_compression()
            elif self.task_type == "extract":
                self.run_extraction()
        except Exception as e:
            self.error.emit(str(e))

    def run_compression(self):
        output_dir = self.output_path
        try:
            os.makedirs(output_dir, exist_ok=True)
        except Exception as e:
            self.error.emit(f"Could not create output directory: {e}")
            return

        files = [f for f in os.listdir(self.folder_path) if f.lower().endswith(('.png', '.jpg', '.jpeg', '.tif', '.tiff', '.bmp'))]
        if not files:
            self.error.emit("No images found in the selected folder.")
            return

        total = len(files)
        results = []
        processed_count = 0
        last_emit_time = 0

        def process_file(filename):
            nonlocal processed_count, last_emit_time
            if self._is_cancelled:
                return None
                
            input_path = os.path.join(self.folder_path, filename)
            output_filename = os.path.splitext(filename)[0] + ".hcx"
            output_path = os.path.join(output_dir, output_filename)

            try:
                img = self.encoder.read_image(input_path)
                ext = os.path.splitext(filename)[1] # Get original extension (e.g. .bmp)
                compressed_data = self.encoder.encode(img, self.mode, original_ext=ext, ultra=self.ultra)
                
                with open(output_path, 'wb') as f:
                    f.write(compressed_data)
                
                result = {
                    'name': filename,
                    'original_size': os.path.getsize(input_path),
                    'compressed_size': len(compressed_data)
                }
                
                with QMutexLocker(self.mutex):
                    processed_count += 1
                    current_progress = int(processed_count / total * 100)
                    # Throttle updates: emit at most every 100ms or when finished
                    current_time = time.time()
                    if current_time - last_emit_time > 0.1 or processed_count == total:
                        self.progress.emit(current_progress, f"Compressed {processed_count}/{total}: {filename}")
                        last_emit_time = current_time
                return result
            except Exception as e:
                print(f"Error processing {filename}: {e}")
                with QMutexLocker(self.mutex):
                    processed_count += 1
                return None

        with ThreadPoolExecutor() as executor:
            task_results = list(executor.map(process_file, files))
        
        results = [r for r in task_results if r is not None]
        self.finished.emit({'type': 'compress', 'output': output_dir, 'results': results})

    def run_extraction(self):
        output_dir = self.output_path
        try:
            os.makedirs(output_dir, exist_ok=True)
        except Exception as e:
            self.error.emit(f"Could not create output directory: {e}")
            return

        files = [f for f in os.listdir(self.folder_path) if f.endswith('.hcx')]
        if not files:
            self.error.emit("No .hcx files found in the selected folder.")
            return
            
        total = len(files)
        processed_count = 0
        last_emit_time = 0

        def process_hcx(filename):
            nonlocal processed_count, last_emit_time
            if self._is_cancelled:
                return
                
            input_path = os.path.join(self.folder_path, filename)
            try:
                with open(input_path, 'rb') as f:
                    data = f.read()
                
                img, header = self.encoder.decode(data)
                orig_ext = header.original_ext.decode('ascii', 'ignore')
                output_filename = os.path.splitext(filename)[0] + orig_ext
                output_path = os.path.join(output_dir, output_filename)
                
                self.encoder.write_image(output_path, img)
                
                with QMutexLocker(self.mutex):
                    processed_count += 1
                    current_progress = int(processed_count / total * 100)
                    current_time = time.time()
                    if current_time - last_emit_time > 0.1 or processed_count == total:
                        self.progress.emit(current_progress, f"Extracted {processed_count}/{total}: {filename}")
                        last_emit_time = current_time
            except Exception as e:
                print(f"Error processing {filename}: {e}")
                with QMutexLocker(self.mutex):
                    processed_count += 1

        with ThreadPoolExecutor() as executor:
            list(executor.map(process_hcx, files))

        self.finished.emit({'type': 'extract', 'output': output_dir})

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("DNA Compressor Pro v1.0")
        self.resize(1000, 600)
        
        self.setup_ui()
        self.load_styles()
        
    def setup_ui(self):
        # Central Widget
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QVBoxLayout(central_widget)

        # Toolbar
        self.toolbar = QToolBar()
        self.addToolBar(self.toolbar)
        
        btn_add = QPushButton("Browse Folder")
        btn_add.clicked.connect(self.browse_folder)
        self.toolbar.addWidget(btn_add)
        
        self.toolbar.addSeparator()
        
        btn_compress = QPushButton("Compress (DNA Lossy)")
        btn_compress.clicked.connect(lambda: self.start_task("compress", CompressionMode.DNA_LOSSY))
        self.toolbar.addWidget(btn_compress)
        
        btn_direct = QPushButton("Compress (Direct)")
        btn_direct.setObjectName("primaryButton")
        btn_direct.clicked.connect(lambda: self.start_task("compress", CompressionMode.LOSSLESS))
        self.toolbar.addWidget(btn_direct)
        
        btn_lossless = QPushButton("Compress (DNA Lossless)")
        btn_lossless.clicked.connect(lambda: self.start_task("compress", CompressionMode.DNA_LOSSLESS))
        self.toolbar.addWidget(btn_lossless)
        
        btn_extract = QPushButton("Extract Archive")
        btn_extract.setObjectName("extractBtn")
        btn_extract.clicked.connect(lambda: self.start_task("extract"))
        self.toolbar.addWidget(btn_extract)
        
        self.toolbar.addSeparator()

        btn_ultra = QPushButton("🏆 Ultra Archive (Max)")
        btn_ultra.setObjectName("ultraButton")
        btn_ultra.setToolTip("Maximum compression (Zstd L22 + Adaptive). Slower but smallest size.")
        btn_ultra.clicked.connect(lambda: self.start_task("compress", CompressionMode.DNA_LOSSLESS, ultra=True))
        self.toolbar.addWidget(btn_ultra)
        
        self.toolbar.addSeparator()
        
        btn_view = QPushButton("Preview Comparison")
        btn_view.clicked.connect(self.show_preview)
        self.toolbar.addWidget(btn_view)
        
        self.toolbar.addSeparator()
        
        btn_output = QPushButton("Set Output Folder")
        btn_output.clicked.connect(self.select_output_folder)
        self.toolbar.addWidget(btn_output)
        
        self.output_label = QLabel("Output: (Default)")
        self.toolbar.addWidget(self.output_label)

        # Table
        self.table = QTableWidget()
        self.table.setColumnCount(4)
        self.table.setHorizontalHeaderLabels(["Name", "Original Size", "Compressed", "Savings"])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.itemDoubleClicked.connect(self.show_preview)
        main_layout.addWidget(self.table)

        # Status Bar Info
        self.status = QStatusBar()
        self.setStatusBar(self.status)
        
        self.progress_bar = QProgressBar()
        self.progress_bar.setVisible(False)
        self.progress_bar.setFixedWidth(200)
        self.status.addPermanentWidget(self.progress_bar)
        
        self.status_label = QLabel("Ready")
        self.status.addWidget(self.status_label)

    def load_styles(self):
        try:
            # Look for styles.qss in the relative path
            style_path = os.path.join(os.path.dirname(__file__), "styles.qss")
            if os.path.exists(style_path):
                with open(style_path, "r") as f:
                    self.setStyleSheet(f.read())
        except Exception as e:
            print(f"Could not load styles: {e}")

    def browse_folder(self):
        folder = QFileDialog.getExistingDirectory(self, "Select Folder Containing Images")
        if folder:
            self.current_folder = folder
            self.refresh_file_list()
            self.status_label.setText(f"Folder: {folder}")

    def refresh_file_list(self):
        self.table.setRowCount(0)
        files = [f for f in os.listdir(self.current_folder)]
        
        for filename in files:
            if filename.lower().endswith(('.png', '.jpg', '.jpeg', '.tif', '.hcx')):
                row = self.table.rowCount()
                self.table.insertRow(row)
                self.table.setItem(row, 0, QTableWidgetItem(filename))
                
                size = os.path.getsize(os.path.join(self.current_folder, filename))
                self.table.setItem(row, 1, QTableWidgetItem(f"{size/1024:.1f} KB"))

    def select_output_folder(self):
        folder = QFileDialog.getExistingDirectory(self, "Select Output Folder")
        if folder:
            self.output_folder = folder
            self.output_label.setText(f"Output: {os.path.basename(folder)}...")
            self.output_label.setToolTip(folder)

    def start_task(self, task_type, mode=None, ultra=False):
        if not hasattr(self, 'current_folder'):
            QMessageBox.warning(self, "No Folder Selected", "Please select a folder first.")
            return

        # Determine output folder if not set
        if not hasattr(self, 'output_folder'):
            if task_type == "compress":
                archive_name = os.path.basename(self.current_folder) + ".hcx_archive"
                output_path = os.path.join(os.path.dirname(self.current_folder), archive_name)
            else:
                extract_name = os.path.basename(self.current_folder).replace(".hcx_archive", "") + "_extracted"
                output_path = os.path.join(os.path.dirname(self.current_folder), extract_name)
        else:
            output_path = self.output_folder

        self.progress_bar.setVisible(True)
        self.progress_bar.setValue(0)
        
        self.thread = WorkerThread(task_type, self.current_folder, output_path, mode, ultra)
        self.thread.progress.connect(self.update_progress)
        self.thread.finished.connect(self.task_finished)
        self.thread.error.connect(self.task_error)
        self.thread.start()

    def update_progress(self, value, msg):
        self.progress_bar.setValue(value)
        self.status_label.setText(msg)

    def task_finished(self, data):
        self.progress_bar.setVisible(False)
        self.status_label.setText("Task completed successfully.")
        
        if data['type'] == 'compress':
            # Update table with results
            results = data['results']
            self.table.setRowCount(0)
            has_increase = False
            for res in results:
                row = self.table.rowCount()
                self.table.insertRow(row)
                self.table.setItem(row, 0, QTableWidgetItem(res['name']))
                self.table.setItem(row, 1, QTableWidgetItem(f"{res['original_size']/1024:.1f} KB"))
                self.table.setItem(row, 2, QTableWidgetItem(f"{res['compressed_size']/1024:.1f} KB"))
                
                savings = (1 - (res['compressed_size'] / res['original_size'])) * 100
                savings_text = f"Saved {savings:.1f}%" if savings >= 0 else f"Increased {abs(savings):.1f}%"
                
                savings_item = QTableWidgetItem(savings_text)
                if savings > 0:
                    savings_item.setForeground(Qt.green)
                elif savings < 0:
                    savings_item.setForeground(Qt.red)
                    has_increase = True
                
                self.table.setItem(row, 3, savings_item)
            
            if has_increase:
                QMessageBox.warning(self, "Compression Warning", 
                    "Some files increased in size. For screenshots and digital images, "
                    "please use 'Compress (Direct)' for better results.")
            
            QMessageBox.information(self, "Success", f"Archive created at:\n{data['output']}")
        else:
            QMessageBox.information(self, "Success", f"Images extracted to:\n{data['output']}")

    def show_preview(self):
        current_row = self.table.currentRow()
        if current_row < 0:
            QMessageBox.warning(self, "Selection Required", "Please select an image from the list.")
            return

        filename = self.table.item(current_row, 0).text()
        filepath = os.path.join(self.current_folder, filename)
        
        try:
            encoder = DNAEncoder()
            if filename.lower().endswith('.hcx'):
                with open(filepath, 'rb') as f:
                    data = f.read()
                recon_img, header = encoder.decode(data)
                # For preview of HCX, we don't have the "original" unless we find it in the same parent dir
                # but for simplicity, we'll just show the recon image as both or find original if it exists
                orig_img = recon_img 
            else:
                orig_img = encoder.read_image(filepath)
                # Generate a temporary lossy compression for preview
                compressed_data = encoder.encode(orig_img, CompressionMode.DNA_LOSSY)
                recon_img, _ = encoder.decode(compressed_data)

            # Quality metrics
            diff = np.abs(orig_img.astype(np.float64) - recon_img.astype(np.float64))
            max_err = diff.max()
            psnr = "inf"
            if diff.any():
                mse = (diff ** 2).mean()
                max_val = 255.0 if orig_img.dtype == np.uint8 else 65535.0
                psnr = f"{10 * np.log10(max_val ** 2 / mse):.1f}"

            stats = {
                'psnr': psnr,
                'max_error': int(max_err),
                'saving': "80-95" # Just an estimate for the preview
            }

            dialog = PreviewDialog(orig_img, recon_img, stats, self)
            dialog.exec()
        except Exception as e:
            QMessageBox.critical(self, "Preview Error", f"Could not generate preview: {e}")

    def task_error(self, msg):
        self.progress_bar.setVisible(False)
        QMessageBox.critical(self, "Error", msg)
