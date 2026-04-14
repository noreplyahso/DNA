from PySide6.QtWidgets import (QDialog, QVBoxLayout, QHBoxLayout, QLabel, 
                             QPushButton, QFrame)
from PySide6.QtCore import Qt
from PySide6.QtGui import QImage, QPixmap
import cv2
import numpy as np

class PreviewDialog(QDialog):
    def __init__(self, original_img, reconstructed_img, stats, parent=None):
        super().__init__(parent)
        self.setWindowTitle("DNA Preview - Comparison")
        self.resize(1100, 600)
        self.setup_ui(original_img, reconstructed_img, stats)

    def setup_ui(self, original, reconstructed, stats):
        layout = QVBoxLayout(self)
        
        # Images Layout
        img_layout = QHBoxLayout()
        
        # Original
        orig_container = QVBoxLayout()
        orig_container.addWidget(QLabel("Original Image"))
        self.lbl_orig = QLabel()
        self.lbl_orig.setFrameShape(QFrame.StyledPanel)
        self.lbl_orig.setFixedSize(512, 512)
        self.lbl_orig.setScaledContents(True)
        self.set_qimage(self.lbl_orig, original)
        orig_container.addWidget(self.lbl_orig)
        img_layout.addLayout(orig_container)
        
        # Reconstructed
        recon_container = QVBoxLayout()
        recon_container.addWidget(QLabel("Reconstructed (DNA)"))
        self.lbl_recon = QLabel()
        self.lbl_recon.setFrameShape(QFrame.StyledPanel)
        self.lbl_recon.setFixedSize(512, 512)
        self.lbl_recon.setScaledContents(True)
        self.set_qimage(self.lbl_recon, reconstructed)
        recon_container.addWidget(self.lbl_recon)
        img_layout.addLayout(recon_container)
        
        layout.addLayout(img_layout)
        
        # Stats
        stats_lbl = QLabel(f"<b>Quality Stats:</b> PSNR: {stats.get('psnr', 'N/A')} dB | "
                           f"Max Error: ±{stats.get('max_error', '0')} | "
                           f"Saving: {stats.get('saving', '0')}%")
        stats_lbl.setStyleSheet("color: #00b4d8; font-size: 14px; padding: 10px;")
        layout.addWidget(stats_lbl)
        
        # Close
        btn_close = QPushButton("Close Preview")
        btn_close.clicked.connect(self.accept)
        layout.addWidget(btn_close)

    def set_qimage(self, label, np_img):
        # Store reference to prevent garbage collection of the underlying data
        label.image_data = np_img 
        
        if len(np_img.shape) == 2:  # Grayscale
            h, w = np_img.shape
            qimg = QImage(np_img.data, w, h, w, QImage.Format_Grayscale8)
        else:  # RGB
            h, w, ch = np_img.shape
            # OpenCV uses BGR, convert to RGB
            rgb_img = cv2.cvtColor(np_img, cv2.COLOR_BGR2RGB)
            label.image_data = rgb_img # Store converted data too
            qimg = QImage(rgb_img.data, w, h, w*ch, QImage.Format_RGB888)
        
        label.setPixmap(QPixmap.fromImage(qimg))
