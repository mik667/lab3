import sys
import time

import cv2 as cv
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QFont, QImage, QPixmap
from PySide6.QtWidgets import (QApplication, QCheckBox, QFileDialog, QFormLayout, QGroupBox, QHBoxLayout,
                               QLabel, QLineEdit, QMessageBox, QPlainTextEdit, QPushButton, QScrollArea,
                               QSizePolicy, QSlider, QVBoxLayout, QWidget)

from contour_analysis import CHARSETS, ImageProcessor, TemplateGenerator, default_fonts

IMAGE_FILTER = "Изображения (*.jpg *.jpeg *.png *.bmp *.tif *.tiff);;Все файлы (*)"


def read_image(path):
    return cv.imdecode(np.fromfile(path, dtype=np.uint8), cv.IMREAD_COLOR)


def draw_results(image_bgr, processor, show_all_contours):
    out = image_bgr.copy()
    if show_all_contours:
        for s in processor.samples:
            cv.polylines(out, [s.points.reshape(-1, 1, 2).astype(np.int32)], True, (160, 160, 160), 1)
    for f in processor.found_templates:
        if f.sample.points is not None:
            cv.polylines(out, [f.sample.points.reshape(-1, 1, 2).astype(np.int32)], True, (0, 200, 0), 2)
    pil = Image.fromarray(cv.cvtColor(out, cv.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil)
    fonts = default_fonts()
    for f in processor.found_templates:
        if not f.text or f.sample.points is None:
            continue
        x, y, w, h = f.sample.bbox
        size = max(12, int(h * 0.45))
        font = ImageFont.truetype(fonts[0], size) if fonts else ImageFont.load_default()
        draw.text((x, max(0, y - size - 2)), f.text, fill=(220, 0, 0), font=font)
    return cv.cvtColor(np.array(pil), cv.COLOR_RGB2BGR)


class ImageView(QLabel):

    def __init__(self, placeholder=""):
        super().__init__(placeholder)
        self.setAlignment(Qt.AlignCenter)
        self.setMinimumSize(300, 200)
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        self.setStyleSheet("background:#ddd; color:#555; border:1px solid #aaa;")
        self._pixmap = None

    def set_image(self, image_bgr):
        if image_bgr.ndim == 2:
            image_bgr = cv.cvtColor(image_bgr, cv.COLOR_GRAY2BGR)
        rgb = cv.cvtColor(image_bgr, cv.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        self._pixmap = QPixmap.fromImage(QImage(rgb.data, w, h, 3 * w, QImage.Format_RGB888).copy())
        self._update()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._update()

    def _update(self):
        if self._pixmap is not None:
            self.setPixmap(self._pixmap.scaled(self.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))


class LabeledSlider(QWidget):

    def __init__(self, lo, hi, step, value, on_change):
        super().__init__()
        self.step = step
        self.slider = QSlider(Qt.Horizontal)
        self.slider.setRange(round(lo / step), round(hi / step))
        self.slider.setValue(round(value / step))
        self.value_label = QLabel()
        self.value_label.setFixedWidth(45)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.slider)
        lay.addWidget(self.value_label)
        self.slider.valueChanged.connect(lambda _v: (self._show(), on_change()))
        self._show()

    def value(self):
        return self.slider.value() * self.step

    def _show(self):
        v = self.value()
        self.value_label.setText(f"{v:.2f}" if self.step < 1 else f"{int(v)}")


class App(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Лабораторная работа 3 — контурный анализ")
        self.resize(1300, 760)

        self.processor = ImageProcessor()
        self.font_paths = default_fonts()[:2]
        self.image = None
        self.result = None
        self.capture = None
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.camera_tick)

        src = QGroupBox("Источник изображения")
        btn_open = QPushButton("Открыть изображение…")
        btn_open.clicked.connect(self.open_image)
        self.cam_index = QLineEdit("0")
        self.cam_index.setFixedWidth(40)
        self.cam_btn = QPushButton("Включить веб-камеру")
        self.cam_btn.clicked.connect(self.toggle_camera)
        src_l = QVBoxLayout(src)
        src_l.addWidget(btn_open)
        row = QHBoxLayout()
        row.addWidget(QLabel("Камера №"))
        row.addWidget(self.cam_index)
        row.addWidget(self.cam_btn)
        src_l.addLayout(row)

        tpl = QGroupBox("Шаблоны (TemplateGenerator)")
        tpl_l = QVBoxLayout(tpl)
        self.charset_boxes = {}
        for name in CHARSETS:
            ck = QCheckBox(name)
            ck.setChecked(True)
            ck.toggled.connect(self.generate_templates)
            self.charset_boxes[name] = ck
            tpl_l.addWidget(ck)
        tpl_l.addWidget(QLabel("Доп. символы:"))
        self.extra_chars = QLineEdit("()")
        self.extra_chars.editingFinished.connect(self.generate_templates)
        tpl_l.addWidget(self.extra_chars)
        self.font_label = QLabel("")
        self.font_label.setWordWrap(True)
        self.font_label.setStyleSheet("color:gray;")
        tpl_l.addWidget(self.font_label)
        row = QHBoxLayout()
        btn_fonts = QPushButton("Шрифты…")
        btn_fonts.clicked.connect(self.choose_fonts)
        btn_gen = QPushButton("Сгенерировать")
        btn_gen.clicked.connect(self.generate_templates)
        row.addWidget(btn_fonts)
        row.addWidget(btn_gen)
        tpl_l.addLayout(row)

        prm = QGroupBox("Параметры")
        form = QFormLayout(prm)
        p = self.processor
        self.min_icf = LabeledSlider(0.5, 1.0, 0.01, p.finder.min_icf, self.reprocess)
        self.max_angle = LabeledSlider(0, 180, 5, p.finder.max_rotate_angle, self.reprocess)
        self.block = LabeledSlider(3, 101, 2, p.adaptive_block_size, self.reprocess)
        self.min_area = LabeledSlider(10, 2000, 10, p.min_contour_area, self.reprocess)
        form.addRow("Мин. сходство ICF", self.min_icf)
        form.addRow("Макс. угол, °", self.max_angle)
        form.addRow("Блок порога", self.block)
        form.addRow("Мин. площадь", self.min_area)

        self.show_binary = QCheckBox("Показать бинарное изображение")
        self.show_all = QCheckBox("Показать все контуры")
        self.show_all.setChecked(True)
        self.show_binary.toggled.connect(self.reprocess)
        self.show_all.toggled.connect(self.reprocess)
        btn_rec = QPushButton("Распознать")
        btn_rec.clicked.connect(self.reprocess)

        self.text = QPlainTextEdit()
        self.text.setFont(QFont("Menlo", 14))
        self.text.setFixedHeight(110)
        self.status = QLabel("")
        self.status.setStyleSheet("color:gray;")

        panel = QVBoxLayout()
        for wdg in (src, tpl, prm, self.show_binary, self.show_all, btn_rec,
                    QLabel("Распознанный текст:"), self.text, self.status):
            panel.addWidget(wdg)
        panel.addStretch()
        panel_widget = QWidget()
        panel_widget.setLayout(panel)
        scroll = QScrollArea()
        scroll.setWidget(panel_widget)
        scroll.setWidgetResizable(True)
        scroll.setFixedWidth(330)
        scroll.setFrameShape(QScrollArea.NoFrame)

        self.view = ImageView("Откройте изображение с текстом")
        layout = QHBoxLayout(self)
        layout.addWidget(scroll)
        layout.addWidget(self.view, 1)

        self.generate_templates()

    def choose_fonts(self):
        paths, _ = QFileDialog.getOpenFileNames(self, "Выберите один или несколько шрифтов", "",
                                                "Шрифты (*.ttf *.otf *.ttc);;Все файлы (*)")
        if paths:
            self.font_paths = list(paths)
            self.generate_templates()

    def generate_templates(self):
        chars = "".join(CHARSETS[n] for n, ck in self.charset_boxes.items() if ck.isChecked()) + self.extra_chars.text()
        chars = "".join(dict.fromkeys(chars))
        try:
            self.processor.templates = TemplateGenerator.generate(chars, self.font_paths)
        except Exception as ex:
            QMessageBox.critical(self, "Ошибка", str(ex))
            return
        names = ", ".join(p.replace("\\", "/").split("/")[-1] for p in self.font_paths)
        self.font_label.setText(f"Шрифты: {names}\nШаблонов: {len(self.processor.templates)}")
        self.reprocess()

    def open_image(self):
        self.stop_camera()
        path, _ = QFileDialog.getOpenFileName(self, "Выберите изображение", "", IMAGE_FILTER)
        if not path:
            return
        img = read_image(path)
        if img is None:
            QMessageBox.critical(self, "Ошибка", "Не удалось открыть изображение")
            return
        self.image = img
        self.reprocess()

    def toggle_camera(self):
        if self.capture is not None:
            self.stop_camera()
            return
        try:
            idx = int(self.cam_index.text())
        except ValueError:
            idx = 0
        cap = cv.VideoCapture(idx)
        if not cap.isOpened():
            QMessageBox.critical(self, "Ошибка", f"Не удалось открыть камеру №{idx}.\n"
                                 "На macOS разрешите доступ к камере для терминала/VS Code.")
            return
        self.capture = cap
        self.cam_btn.setText("Выключить веб-камеру")
        self.timer.start(0)

    def stop_camera(self):
        self.timer.stop()
        if self.capture is not None:
            self.capture.release()
            self.capture = None
            self.cam_btn.setText("Включить веб-камеру")

    def camera_tick(self):
        if self.capture is None:
            return
        ok, frame = self.capture.read()
        if ok:
            self.image = frame
            self.reprocess()

    def reprocess(self):
        if self.image is None or not hasattr(self, "status"):
            return
        p = self.processor
        p.finder.min_icf = float(self.min_icf.value())
        p.finder.max_rotate_angle = float(self.max_angle.value())
        p.adaptive_block_size = int(self.block.value())
        p.min_contour_area = float(self.min_area.value())

        t0 = time.perf_counter()
        found = p.process_image(self.image)
        dt = time.perf_counter() - t0

        if self.show_binary.isChecked():
            self.result = cv.cvtColor(p.binary, cv.COLOR_GRAY2BGR)
        else:
            self.result = draw_results(self.image, p, self.show_all.isChecked())
        text = ImageProcessor.to_text(found)
        if self.text.toPlainText() != text:
            self.text.setPlainText(text)
        self.status.setText(f"Контуров: {len(p.samples)}, распознано: {len(found)}\n"
                            f"Время обработки: {dt * 1000:.1f} мс")
        self.view.set_image(self.result)

    def closeEvent(self, event):
        self.stop_camera()
        super().closeEvent(event)


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = App()
    window.show()
    sys.exit(app.exec())
