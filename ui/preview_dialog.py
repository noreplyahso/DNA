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
        self.resize(1250, 650)
        
        # Calculate difference map
        diff = np.abs(original_img.astype(np.float32) - reconstructed_img.astype(np.float32))
        # Boost difference for visibility (scale by 10x, clip to 255)
        diff_vis = np.clip(diff * 10, 0, 255).astype(np.uint8)
        
        self.setup_ui(original_img, reconstructed_img, diff_vis, stats)

    def setup_ui(self, original, reconstructed, difference, stats):
        layout = QVBoxLayout(self)
        
        # Images Layout
        img_layout = QHBoxLayout()
        panel_size = 400
        
        # Original
        orig_container = QVBoxLayout()
        orig_container.addWidget(QLabel("Original Image"))
        self.lbl_orig = QLabel()
        self.lbl_orig.setFrameShape(QFrame.StyledPanel)
        self.lbl_orig.setFixedSize(panel_size, panel_size)
        self.lbl_orig.setAlignment(Qt.AlignCenter)
        self.set_qimage(self.lbl_orig, original)
        orig_container.addWidget(self.lbl_orig)
        img_layout.addLayout(orig_container)
        
        # Reconstructed
        recon_container = QVBoxLayout()
        recon_container.addWidget(QLabel("Reconstructed (DNA)"))
        self.lbl_recon = QLabel()
        self.lbl_recon.setFrameShape(QFrame.StyledPanel)
        self.lbl_recon.setFixedSize(panel_size, panel_size)
        self.lbl_recon.setAlignment(Qt.AlignCenter)
        self.set_qimage(self.lbl_recon, reconstructed)
        recon_container.addWidget(self.lbl_recon)
        img_layout.addLayout(recon_container)

        # Difference (Residual)
        diff_container = QVBoxLayout()
        diff_container.addWidget(QLabel("Difference (x10 Boosted)"))
        self.lbl_diff = QLabel()
        self.lbl_diff.setFrameShape(QFrame.StyledPanel)
        self.lbl_diff.setFixedSize(panel_size, panel_size)
        self.lbl_diff.setAlignment(Qt.AlignCenter)
        self.set_qimage(self.lbl_diff, difference)
        diff_container.addWidget(self.lbl_diff)
        img_layout.addLayout(diff_container)
        
        layout.addLayout(img_layout)
        
        # Stats
        stats_lbl = QLabel(f"<b>Quality Stats:</b> PSNR: {stats.get('psnr', 'N/A')} dB | "
                           f"Max Error: ±{stats.get('max_error', '0')} | "
                           f"Saving: {stats.get('saving', '0')}%")
        stats_lbl.setStyleSheet("color: #00b4d8; font-size: 14px; padding: 10px; background-color: #1a1a1a; border-radius: 5px;")
        layout.addWidget(stats_lbl)
        
        # Close
        btn_close = QPushButton("Close Preview")
        btn_close.setObjectName("primaryButton")
        btn_close.clicked.connect(self.accept)
        layout.addWidget(btn_close)

    def set_qimage(self, label, np_img):
        label.image_data = np_img 
        
        if len(np_img.shape) == 2:  # Grayscale
            h, w = np_img.shape
            qimg = QImage(np_img.data, w, h, w, QImage.Format_Grayscale8)
        else:  # RGB/BGR
            h, w, ch = np_img.shape
            rgb_img = cv2.cvtColor(np_img, cv2.COLOR_BGR2RGB)
            label.image_data = rgb_img 
            qimg = QImage(rgb_img.data, w, h, w*ch, QImage.Format_RGB888)
        
        pixmap = QPixmap.fromImage(qimg)
        # Scale with aspect ratio
        scaled_pixmap = pixmap.scaled(label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
        label.setPixmap(scaled_pixmap)
