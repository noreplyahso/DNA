import os
import time
from PySide6.QtWidgets import (QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, 
                             QTableWidget, QTableWidgetItem, QPushButton, 
                             QProgressBar, QLabel, QFileDialog, QToolBar, 
                             QStatusBar, QMessageBox, QAbstractItemView, QHeaderView)
from PySide6.QtCore import Qt, QThread, Signal, QMutex, QMutexLocker
from concurrent.futures import ThreadPoolExecutor
from core.archive import ExactArchive, ExactBatchArchive
from core.encoder import DNAEncoder, CompressionMode
from ui.preview_dialog import PreviewDialog
import numpy as np
import cv2

IMAGE_EXTENSIONS = ('.png', '.jpg', '.jpeg', '.tif', '.tiff', '.bmp')
DISPLAY_EXTENSIONS = IMAGE_EXTENSIONS + ('.hcx', '.hcxpack')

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
        self.archive = ExactArchive()
        self.batch_archive = ExactBatchArchive()
        self.mutex = QMutex()
        self._is_cancelled = False

    def run(self):
        try:
            if self.task_type == "archive":
                self.run_exact_archive()
            elif self.task_type == "batch_archive":
                self.run_batch_archive()
            elif self.task_type == "compress":
                self.run_compression()
            elif self.task_type == "extract":
                self.run_extraction()
        except Exception as e:
            self.error.emit(str(e))

    def run_exact_archive(self):
        output_dir = self.output_path
        try:
            os.makedirs(output_dir, exist_ok=True)
        except Exception as e:
            self.error.emit(f"Could not create output directory: {e}")
            return

        files = [f for f in os.listdir(self.folder_path) if f.lower().endswith(IMAGE_EXTENSIONS)]
        if not files:
            self.error.emit("No images found in the selected folder.")
            return

        file_sizes = {
            filename: os.path.getsize(os.path.join(self.folder_path, filename))
            for filename in files
        }
        max_file_size = max(file_sizes.values()) if file_sizes else 0
        if max_file_size >= self.archive.large_file_threshold:
            max_workers = 1
        else:
            max_workers = min(4, max(1, os.cpu_count() or 1))

        total = len(files)
        processed_count = 0
        last_emit_time = 0
        failures = []

        def process_file(filename):
            nonlocal processed_count, last_emit_time
            if self._is_cancelled:
                return None

            input_path = os.path.join(self.folder_path, filename)
            output_filename = os.path.splitext(filename)[0] + ".hcx"
            output_path = os.path.join(output_dir, output_filename)

            try:
                with QMutexLocker(self.mutex):
                    current_progress = int(processed_count / total * 100)
                    size_mb = file_sizes.get(filename, 0) / (1024 * 1024)
                    if file_sizes.get(filename, 0) >= self.archive.large_file_threshold:
                        message = f"Archiving large file: {filename} ({size_mb:.1f} MB, adaptive exact profile)"
                    else:
                        message = f"Archiving: {filename} ({size_mb:.1f} MB)"
                    self.progress.emit(current_progress, message)

                result = self.archive.encode_file(input_path)
                output_path = ExactArchive._write_output_file(output_dir, output_filename, result.data)

                item = {
                    'name': filename,
                    'original_size': os.path.getsize(input_path),
                    'compressed_size': len(result.data),
                    'codec': result.metadata.get('codec_id', 'UNKNOWN'),
                    'exact': True,
                }

                with QMutexLocker(self.mutex):
                    processed_count += 1
                    current_progress = int(processed_count / total * 100)
                    current_time = time.time()
                    if current_time - last_emit_time > 0.1 or processed_count == total:
                        self.progress.emit(
                            current_progress,
                            f"Archived {processed_count}/{total}: {filename} ({item['codec']})",
                        )
                        last_emit_time = current_time
                return item
            except Exception as e:
                message = f"{filename}: {e}"
                print(f"Error archiving {message}")
                with QMutexLocker(self.mutex):
                    processed_count += 1
                    failures.append(message)
                    current_progress = int(processed_count / total * 100)
                    current_time = time.time()
                    if current_time - last_emit_time > 0.1 or processed_count == total:
                        self.progress.emit(current_progress, f"Failed {processed_count}/{total}: {filename}")
                        last_emit_time = current_time
                return None

        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            task_results = list(executor.map(process_file, files))

        results = [r for r in task_results if r is not None]
        if not results and failures:
            self.error.emit("Archive failed for all files:\n" + "\n".join(failures[:10]))
            return
        self.finished.emit({'type': 'compress', 'output': output_dir, 'results': results, 'failures': failures})

    def run_batch_archive(self):
        output_dir = self.output_path
        try:
            os.makedirs(output_dir, exist_ok=True)
        except Exception as e:
            self.error.emit(f"Could not create output directory: {e}")
            return

        folder_abs = os.path.abspath(self.folder_path)
        output_abs = os.path.abspath(output_dir)
        output_inside_input = output_abs.startswith(folder_abs + os.sep)
        input_paths = []
        for root, dirs, filenames in os.walk(self.folder_path):
            root_abs = os.path.abspath(root)
            if output_inside_input and (root_abs == output_abs or root_abs.startswith(output_abs + os.sep)):
                dirs[:] = []
                continue
            for filename in filenames:
                if filename.lower().endswith(IMAGE_EXTENSIONS):
                    input_paths.append(os.path.join(root, filename))

        if not input_paths:
            self.error.emit("No images found in the selected folder.")
            return

        archive_name = os.path.basename(self.folder_path.rstrip(os.sep)) + ".hcxpack"

        try:
            self.progress.emit(5, "Building shared batch dictionary...")
            result = self.batch_archive.encode_files(input_paths, root_dir=self.folder_path)
            output_path = ExactArchive._write_output_file(output_dir, archive_name, result.data)

            original_size = sum(os.path.getsize(path) for path in input_paths)
            self.progress.emit(100, f"Packed {len(input_paths)} files: {os.path.basename(output_path)}")
            self.finished.emit(
                {
                    'type': 'compress',
                    'output': output_dir,
                    'results': [
                        {
                            'name': os.path.basename(output_path),
                            'original_size': original_size,
                            'compressed_size': len(result.data),
                            'codec': "HCXBATCH",
                            'exact': True,
                        }
                    ],
                }
            )
        except Exception as e:
            self.error.emit(f"Batch archive failed: {e}")

    def run_compression(self):
        output_dir = self.output_path
        try:
            os.makedirs(output_dir, exist_ok=True)
        except Exception as e:
            self.error.emit(f"Could not create output directory: {e}")
            return

        files = [f for f in os.listdir(self.folder_path) if f.lower().endswith(IMAGE_EXTENSIONS)]
        if not files:
            self.error.emit("No images found in the selected folder.")
            return

        total = len(files)
        results = []
        processed_count = 0
        last_emit_time = 0
        failures = []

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
                
                output_path = ExactArchive._write_output_file(output_dir, output_filename, compressed_data)
                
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
                message = f"{filename}: {e}"
                print(f"Error processing {message}")
                with QMutexLocker(self.mutex):
                    processed_count += 1
                    failures.append(message)
                    current_progress = int(processed_count / total * 100)
                    current_time = time.time()
                    if current_time - last_emit_time > 0.1 or processed_count == total:
                        self.progress.emit(current_progress, f"Failed {processed_count}/{total}: {filename}")
                        last_emit_time = current_time
                return None

        with ThreadPoolExecutor() as executor:
            task_results = list(executor.map(process_file, files))
        
        results = [r for r in task_results if r is not None]
        if not results and failures:
            self.error.emit("Compression failed for all files:\n" + "\n".join(failures[:10]))
            return
        self.finished.emit({'type': 'compress', 'output': output_dir, 'results': results, 'failures': failures})

    def run_extraction(self):
        output_dir = self.output_path
        try:
            os.makedirs(output_dir, exist_ok=True)
        except Exception as e:
            self.error.emit(f"Could not create output directory: {e}")
            return

        files = [f for f in os.listdir(self.folder_path) if f.lower().endswith(('.hcx', '.hcxpack'))]
        if not files:
            self.error.emit("No .hcx files found in the selected folder.")
            return
            
        total = len(files)
        processed_count = 0
        last_emit_time = 0
        successes = []
        failures = []

        def process_hcx(filename):
            nonlocal processed_count, last_emit_time
            if self._is_cancelled:
                return None
                
            input_path = os.path.join(self.folder_path, filename)
            try:
                with open(input_path, 'rb') as f:
                    data = f.read()

                if ExactBatchArchive.is_batch_archive(data):
                    output_paths, metadata = self.batch_archive.decode_to_folder(data, output_dir)
                    output_filename = f"{len(output_paths)} files from {filename}"
                elif ExactArchive.is_archive(data):
                    output_path, metadata = self.archive.decode_to_file(data, output_dir)
                    output_filename = os.path.basename(output_path)
                else:
                    img, header = self.encoder.decode(data)
                    orig_ext = header.original_ext.decode('ascii', 'ignore') or ".png"
                    if not orig_ext.startswith("."):
                        orig_ext = "." + orig_ext
                    output_filename = os.path.splitext(filename)[0] + orig_ext
                    ok, encoded_img = cv2.imencode(orig_ext, img)
                    if not ok:
                        raise ValueError(f"Could not encode extracted image as {orig_ext}")
                    output_path = ExactArchive._write_output_file(output_dir, output_filename, encoded_img.tobytes())
                    output_filename = os.path.basename(output_path)
                
                with QMutexLocker(self.mutex):
                    processed_count += 1
                    successes.append(output_filename)
                    current_progress = int(processed_count / total * 100)
                    current_time = time.time()
                    if current_time - last_emit_time > 0.1 or processed_count == total:
                        self.progress.emit(current_progress, f"Extracted {processed_count}/{total}: {output_filename}")
                        last_emit_time = current_time
                return output_filename
            except Exception as e:
                message = f"{filename}: {e}"
                print(f"Error processing {message}")
                with QMutexLocker(self.mutex):
                    processed_count += 1
                    failures.append(message)
                    current_progress = int(processed_count / total * 100)
                    current_time = time.time()
                    if current_time - last_emit_time > 0.1 or processed_count == total:
                        self.progress.emit(current_progress, f"Failed {processed_count}/{total}: {filename}")
                        last_emit_time = current_time

        with ThreadPoolExecutor() as executor:
            list(executor.map(process_hcx, files))

        if not successes and failures:
            self.error.emit("Extraction failed for all files:\n" + "\n".join(failures[:10]))
            return
        self.finished.emit({'type': 'extract', 'output': output_dir, 'results': successes, 'failures': failures})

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
        
        btn_exact = QPushButton("Archive Exact (Best Size)")
        btn_exact.setObjectName("primaryButton")
        btn_exact.setToolTip("Byte-exact archive: restores the original file and chooses the smallest verified codec.")
        btn_exact.clicked.connect(lambda: self.start_task("archive"))
        self.toolbar.addWidget(btn_exact)

        btn_batch = QPushButton("Archive Folder Pack")
        btn_batch.setToolTip("Byte-exact multi-file archive with an optional shared dictionary.")
        btn_batch.clicked.connect(lambda: self.start_task("batch_archive"))
        self.toolbar.addWidget(btn_batch)

        btn_compress = QPushButton("Compress (DNA Lossy)")
        btn_compress.clicked.connect(lambda: self.start_task("compress", CompressionMode.DNA_LOSSY))
        self.toolbar.addWidget(btn_compress)
        
        btn_direct = QPushButton("Compress (Direct)")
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

        btn_ultra = QPushButton("Ultra Archive (Max)")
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
        self.table.setColumnCount(5)
        self.table.setHorizontalHeaderLabels(["Name", "Original Size", "Compressed", "Savings", "Codec"])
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
        files = sorted(os.listdir(self.current_folder))
        
        for filename in files:
            if filename.lower().endswith(DISPLAY_EXTENSIONS):
                row = self.table.rowCount()
                self.table.insertRow(row)
                self.table.setItem(row, 0, QTableWidgetItem(filename))
                
                size = os.path.getsize(os.path.join(self.current_folder, filename))
                self.table.setItem(row, 1, QTableWidgetItem(f"{size/1024:.1f} KB"))

    def _find_original_for_hcx(self, archive_path, header):
        original_ext = header.original_ext.decode('ascii', 'ignore') or ".png"
        original_name = os.path.splitext(os.path.basename(archive_path))[0] + original_ext
        archive_dir = os.path.dirname(archive_path)
        parent_dir = os.path.dirname(archive_dir)
        candidates = [
            os.path.join(archive_dir, original_name),
            os.path.join(parent_dir, original_name),
        ]

        archive_dir_name = os.path.basename(archive_dir)
        if archive_dir_name.endswith(".hcx_archive"):
            source_dir = archive_dir_name[:-len(".hcx_archive")]
            candidates.insert(1, os.path.join(parent_dir, source_dir, original_name))

        for candidate in candidates:
            if os.path.isfile(candidate):
                return candidate
        return None

    def _build_preview_stats(self, original_img, reconstructed_img, original_size=None, compressed_size=None, note=None):
        psnr = "N/A"
        max_error = "N/A"

        if original_img is not None:
            diff = np.abs(original_img.astype(np.float64) - reconstructed_img.astype(np.float64))
            max_error = int(diff.max())
            psnr = "inf"
            if diff.any():
                mse = (diff ** 2).mean()
                max_val = 255.0 if original_img.dtype == np.uint8 else 65535.0
                psnr = f"{10 * np.log10(max_val ** 2 / mse):.1f}"

        saving = "N/A"
        if original_size and compressed_size and original_size > 0:
            savings_pct = (1 - (compressed_size / original_size)) * 100
            saving = f"Saved {savings_pct:.1f}%" if savings_pct >= 0 else f"Increased {abs(savings_pct):.1f}%"

        return {
            'psnr': psnr,
            'max_error': max_error,
            'saving': saving,
            'note': note,
        }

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
            if task_type in ("compress", "archive", "batch_archive"):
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
        failures = data.get('failures', [])
        if failures:
            self.status_label.setText(f"Task completed with {len(failures)} failed file(s).")
        else:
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
                self.table.setItem(row, 4, QTableWidgetItem(res.get('codec', 'LEGACY')))
                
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
                    "Some files increased in size. They may already be compressed or high entropy; "
                    "the archive still preserves exact restoration when using Archive Exact.")

            if failures:
                failure_preview = "\n".join(failures[:10])
                if len(failures) > 10:
                    failure_preview += f"\n... and {len(failures) - 10} more"
                QMessageBox.warning(
                    self,
                    "Partial Success",
                    f"Archive completed with {len(failures)} failed file(s).\n\nOutput:\n{data['output']}\n\nErrors:\n{failure_preview}",
                )
            else:
                QMessageBox.information(self, "Success", f"Archive created at:\n{data['output']}")
        else:
            if failures:
                failure_preview = "\n".join(failures[:10])
                if len(failures) > 10:
                    failure_preview += f"\n... and {len(failures) - 10} more"
                QMessageBox.warning(
                    self,
                    "Partial Success",
                    f"Extraction completed with {len(failures)} failed file(s).\n\nOutput:\n{data['output']}\n\nErrors:\n{failure_preview}",
                )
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
            dialog_kwargs = {}
            if filename.lower().endswith('.hcxpack'):
                QMessageBox.information(self, "Preview Not Available", "Folder pack archives contain multiple files and cannot be previewed as one image.")
                return
            if filename.lower().endswith('.hcx'):
                with open(filepath, 'rb') as f:
                    data = f.read()
                if ExactArchive.is_archive(data):
                    restored_bytes, metadata = ExactArchive().decode_archive(data)
                    buffer = np.frombuffer(restored_bytes, dtype=np.uint8)
                    recon_img = cv2.imdecode(buffer, cv2.IMREAD_UNCHANGED)
                    if recon_img is None:
                        raise ValueError("Exact archive restored bytes, but preview cannot decode this image format.")
                    orig_img = recon_img
                    stats = self._build_preview_stats(
                        orig_img,
                        recon_img,
                        original_size=metadata.get("original_size"),
                        compressed_size=os.path.getsize(filepath),
                        note=f"Exact archive verified with codec {metadata.get('codec_id', 'UNKNOWN')}.",
                    )
                    dialog_kwargs = {
                        'original_label': "Restored Original",
                        'reconstructed_label': "Verified Exact Decode",
                        'difference_label': "Difference (should be zero)",
                    }
                else:
                    recon_img, header = encoder.decode(data)
                    original_path = self._find_original_for_hcx(filepath, header)
                    if original_path:
                        candidate_img = encoder.read_image(original_path)
                        if candidate_img.shape == recon_img.shape:
                            orig_img = candidate_img
                            stats = self._build_preview_stats(
                                orig_img,
                                recon_img,
                                original_size=os.path.getsize(original_path),
                                compressed_size=os.path.getsize(filepath),
                            )
                        else:
                            orig_img = recon_img
                            stats = self._build_preview_stats(
                                None,
                                recon_img,
                                note="Original reference shape mismatch. Quality metrics unavailable.",
                            )
                            dialog_kwargs = {
                                'original_label': "Reference Unavailable",
                                'reconstructed_label': "Decoded HCX",
                                'difference_label': "Difference unavailable",
                            }
                    else:
                        orig_img = recon_img
                        stats = self._build_preview_stats(
                            None,
                            recon_img,
                            note="Original reference not found. Quality metrics unavailable.",
                        )
                        dialog_kwargs = {
                            'original_label': "Reference Unavailable",
                            'reconstructed_label': "Decoded HCX",
                            'difference_label': "Difference unavailable",
                        }
            else:
                orig_img = encoder.read_image(filepath)
                # Generate a temporary lossy compression for preview
                compressed_data = encoder.encode(orig_img, CompressionMode.DNA_LOSSY)
                recon_img, _ = encoder.decode(compressed_data)
                stats = self._build_preview_stats(
                    orig_img,
                    recon_img,
                    original_size=os.path.getsize(filepath),
                    compressed_size=len(compressed_data),
                )

            dialog = PreviewDialog(orig_img, recon_img, stats, self, **dialog_kwargs)
            dialog.exec()
        except Exception as e:
            QMessageBox.critical(self, "Preview Error", f"Could not generate preview: {e}")

    def task_error(self, msg):
        self.progress_bar.setVisible(False)
        QMessageBox.critical(self, "Error", msg)
