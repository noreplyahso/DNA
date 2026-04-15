from PySide6.QtWidgets import QDialog, QVBoxLayout, QHBoxLayout, QLabel, QPushButton, QFrame
from PySide6.QtCore import Qt
from PySide6.QtGui import QImage, QPixmap
import cv2
import numpy as np


class PreviewDialog(QDialog):
    def __init__(
        self,
        original_img,
        reconstructed_img,
        stats,
        parent=None,
        original_label="Original Image",
        reconstructed_label="Reconstructed (DNA)",
        difference_label="Difference (x10 Boosted)",
    ):
        super().__init__(parent)
        self.setWindowTitle("DNA Preview - Comparison")
        self.resize(1250, 650)
        self.original_label = original_label
        self.reconstructed_label = reconstructed_label
        self.difference_label = difference_label

        diff = np.abs(original_img.astype(np.float32) - reconstructed_img.astype(np.float32))
        diff_vis = np.clip(diff * 10, 0, 255).astype(np.uint8)

        self.setup_ui(original_img, reconstructed_img, diff_vis, stats)

    def setup_ui(self, original, reconstructed, difference, stats):
        layout = QVBoxLayout(self)

        img_layout = QHBoxLayout()
        panel_size = 400

        orig_container = QVBoxLayout()
        orig_container.addWidget(QLabel(self.original_label))
        self.lbl_orig = QLabel()
        self.lbl_orig.setFrameShape(QFrame.StyledPanel)
        self.lbl_orig.setFixedSize(panel_size, panel_size)
        self.lbl_orig.setAlignment(Qt.AlignCenter)
        self.set_qimage(self.lbl_orig, original)
        orig_container.addWidget(self.lbl_orig)
        img_layout.addLayout(orig_container)

        recon_container = QVBoxLayout()
        recon_container.addWidget(QLabel(self.reconstructed_label))
        self.lbl_recon = QLabel()
        self.lbl_recon.setFrameShape(QFrame.StyledPanel)
        self.lbl_recon.setFixedSize(panel_size, panel_size)
        self.lbl_recon.setAlignment(Qt.AlignCenter)
        self.set_qimage(self.lbl_recon, reconstructed)
        recon_container.addWidget(self.lbl_recon)
        img_layout.addLayout(recon_container)

        diff_container = QVBoxLayout()
        diff_container.addWidget(QLabel(self.difference_label))
        self.lbl_diff = QLabel()
        self.lbl_diff.setFrameShape(QFrame.StyledPanel)
        self.lbl_diff.setFixedSize(panel_size, panel_size)
        self.lbl_diff.setAlignment(Qt.AlignCenter)
        self.set_qimage(self.lbl_diff, difference)
        diff_container.addWidget(self.lbl_diff)
        img_layout.addLayout(diff_container)

        layout.addLayout(img_layout)

        psnr = stats.get("psnr", "N/A")
        psnr_text = f"{psnr} dB" if psnr not in ("N/A", None) else "N/A"
        stats_text = (
            f"<b>Quality Stats:</b> PSNR: {psnr_text} | "
            f"Max Error: +/-{stats.get('max_error', 'N/A')} | "
            f"Saving: {stats.get('saving', 'N/A')}"
        )
        if stats.get("note"):
            stats_text += f"<br>{stats['note']}"

        stats_lbl = QLabel(stats_text)
        stats_lbl.setStyleSheet(
            "color: #00b4d8; font-size: 14px; padding: 10px; "
            "background-color: #1a1a1a; border-radius: 5px;"
        )
        stats_lbl.setWordWrap(True)
        layout.addWidget(stats_lbl)

        btn_close = QPushButton("Close Preview")
        btn_close.setObjectName("primaryButton")
        btn_close.clicked.connect(self.accept)
        layout.addWidget(btn_close)

    def set_qimage(self, label, np_img):
        if np_img.dtype == np.uint8:
            display_img = np_img
        elif np.issubdtype(np_img.dtype, np.integer):
            max_value = np.iinfo(np_img.dtype).max
            display_img = cv2.convertScaleAbs(np_img, alpha=255.0 / max_value)
        else:
            display_img = np.clip(np_img, 0, 255).astype(np.uint8)

        label.image_data = display_img

        if len(display_img.shape) == 2:
            h, w = display_img.shape
            qimg = QImage(display_img.data, w, h, w, QImage.Format_Grayscale8)
        else:
            h, w, ch = display_img.shape
            if ch == 3:
                rgb_img = cv2.cvtColor(display_img, cv2.COLOR_BGR2RGB)
                label.image_data = rgb_img
                qimg = QImage(rgb_img.data, w, h, w * ch, QImage.Format_RGB888)
            elif ch == 4:
                rgba_img = cv2.cvtColor(display_img, cv2.COLOR_BGRA2RGBA)
                label.image_data = rgba_img
                qimg = QImage(rgba_img.data, w, h, w * ch, QImage.Format_RGBA8888)
            else:
                raise ValueError(f"Unsupported preview image shape: {display_img.shape}")

        pixmap = QPixmap.fromImage(qimg)
        scaled_pixmap = pixmap.scaled(label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
        label.setPixmap(scaled_pixmap)
