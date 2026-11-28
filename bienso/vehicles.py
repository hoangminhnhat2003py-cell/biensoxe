"""Định dạng OCR và dữ liệu bổ sung cho ô tô một/hai dòng."""
import re
from pathlib import Path

import numpy as np

from .dataset import CLASSES, CharBox, Plate, imread, split_lines


def is_valid_car_plate(prefix, serial):
    return bool(re.fullmatch(r"[0-9]{2}[A-Z]{1,2}", prefix) and re.fullmatch(r"[0-9]{4,5}", serial))


def split_car_text(text):
    match = re.fullmatch(r"([0-9]{2}[A-Z]{1,2})([0-9]{4,5})", text)
    return match.groups() if match else None


def plate_layout(gray):
    """Biển dài và biển vuông dùng hai quy trình tách ký tự khác nhau."""
    return "single_line" if gray.shape[1] / max(gray.shape[0], 1) >= 2.5 else "two_line"


def load_car_plate(path: Path):
    label = path.with_suffix(".txt")
    if not label.exists():
        return None
    image = imread(path)
    h, w = image.shape[:2]
    boxes = []
    for row in label.read_text().splitlines():
        fields = row.split()
        if len(fields) != 5 or not 0 <= int(fields[0]) < len(CLASSES):
            return None
        cls, cx, cy, bw, bh = (float(v) for v in fields)
        boxes.append(CharBox(CLASSES[int(cls)], round((cx-bw/2)*w), round((cy-bh/2)*h),
                             max(1, round(bw*w)), max(1, round(bh*h))))
    if not 7 <= len(boxes) <= 9:
        return None
    lines = split_lines(boxes)
    # Xếp một dòng theo x trước; góc chụp nghiêng có thể tạo khoảng trống y giả.
    one_line = split_car_text("".join(b.ch for b in sorted(boxes, key=lambda b: b.x)))
    if one_line and (plate_layout(image) == "single_line" or lines is None):
        prefix, serial = one_line
        for box in boxes:
            box.line = 0
        return Plate(path, prefix, serial, boxes, layout="single_line")
    if lines:
        top, bottom = lines
        prefix, serial = ("".join(b.ch for b in line) for line in (top, bottom))
        if is_valid_car_plate(prefix, serial):
            return Plate(path, prefix, serial, top+bottom, layout="two_line")
    return None


def load_car_folder(folder):
    return [p for path in sorted(Path(folder).glob("*.jpg"))
            if "xemay" not in path.stem for p in [load_car_plate(path)] if p is not None]
