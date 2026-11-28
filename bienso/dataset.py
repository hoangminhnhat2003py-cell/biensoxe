"""Đọc dữ liệu biển số và nhãn tham chiếu (ground truth).

Hai nguồn được hỗ trợ:

1. Bộ công khai "Vietnamese License Plate Recognition" (định dạng YOLO):
   mỗi ảnh ``X.jpg`` đi kèm ``X.txt``, mỗi dòng ``cls cx cy w h`` (tọa độ chuẩn hóa).
   Lớp 0..9 là chữ số, 10..35 là chữ cái A..Z.

2. Ảnh nhóm tự chụp: thư mục ảnh + file CSV ``labels.csv`` với các cột
   ``file,line1,line2[,x,y,w,h]`` — (x,y,w,h) là khung biển trong ảnh gốc
   (bỏ trống nếu ảnh đã được cắt sát biển).
"""
from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

CLASSES = list("0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ")


@dataclass
class CharBox:
    ch: str
    x: int  # góc trên-trái, pixel
    y: int
    w: int
    h: int
    line: int = 0  # 0 = dòng trên, 1 = dòng dưới

    @property
    def cx(self) -> float:
        return self.x + self.w / 2

    @property
    def cy(self) -> float:
        return self.y + self.h / 2


@dataclass
class Plate:
    path: Path
    line1: str
    line2: str
    chars: list[CharBox] = field(default_factory=list)  # rỗng nếu không có khung ký tự
    crop: tuple[int, int, int, int] | None = None  # (x,y,w,h) của biển trong ảnh gốc
    layout: str = "two_line"

    @property
    def text(self) -> str:
        return f"{self.line1}-{self.line2}"

    @property
    def name(self) -> str:
        return self.path.stem

    def load(self) -> np.ndarray:
        """Đọc ảnh BGR, đã cắt về vùng biển nếu có ``crop``."""
        img = imread(self.path)
        if self.crop is not None:
            x, y, w, h = self.crop
            img = img[y : y + h, x : x + w]
        return img


def imread(path: str | Path) -> np.ndarray:
    """cv2.imread không đọc được đường dẫn Unicode trên Windows → dùng imdecode."""
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise IOError(f"Không đọc được ảnh: {path}")
    return img


def imwrite(path: str | Path, img: np.ndarray) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(path.suffix or ".png", img)
    if not ok:
        raise IOError(f"Không ghi được ảnh: {path}")
    buf.tofile(str(path))


def split_lines(boxes: list[CharBox]) -> tuple[list[CharBox], list[CharBox]] | None:
    """Chia các ký tự thành 2 dòng theo khoảng trống lớn nhất trên trục y.

    Trả về None nếu không phải biển 2 dòng.
    """
    if len(boxes) < 6:
        return None
    ys = sorted(b.cy for b in boxes)
    gaps = np.diff(ys)
    k = int(np.argmax(gaps))
    mean_h = float(np.mean([b.h for b in boxes]))
    if gaps[k] < 0.5 * mean_h:
        return None  # chỉ một dòng
    thr = (ys[k] + ys[k + 1]) / 2
    top = sorted([b for b in boxes if b.cy < thr], key=lambda b: b.x)
    bot = sorted([b for b in boxes if b.cy >= thr], key=lambda b: b.x)
    for b in top:
        b.line = 0
    for b in bot:
        b.line = 1
    return top, bot


def load_yolo_plate(img_path: Path) -> Plate | None:
    """Đọc một biển của bộ YOLO; trả về None nếu không phải biển xe máy 2 dòng hợp lệ."""
    txt = img_path.with_suffix(".txt")
    if not txt.exists():
        return None
    # Chỉ đọc kích thước ảnh từ header để nhanh
    img = imread(img_path)
    H, W = img.shape[:2]
    boxes = []
    for row in txt.read_text().split("\n"):
        parts = row.split()
        if len(parts) != 5:
            continue
        c = int(parts[0])
        if not 0 <= c < len(CLASSES):
            return None
        cx, cy, w, h = (float(v) for v in parts[1:])
        boxes.append(
            CharBox(
                ch=CLASSES[c],
                x=int(round((cx - w / 2) * W)),
                y=int(round((cy - h / 2) * H)),
                w=max(1, int(round(w * W))),
                h=max(1, int(round(h * H))),
            )
        )
    lines = split_lines(boxes)
    if lines is None:
        return None
    top, bot = lines
    l1 = "".join(b.ch for b in top)
    l2 = "".join(b.ch for b in bot)
    if not is_valid_moto_plate(l1, l2):
        return None
    return Plate(path=img_path, line1=l1, line2=l2, chars=top + bot)


def is_valid_moto_plate(line1: str, line2: str) -> bool:
    """Định dạng biển xe máy dân sự VN: dòng 1 = 2 số tỉnh + seri (chữ + chữ/số),
    dòng 2 = 4 hoặc 5 chữ số. Ví dụ 54T1-5417, 59X1-23456, 29AB-12345."""
    if not (4 <= len(line1) <= 5 and len(line2) in (4, 5)):
        return False
    if not (line1[:2].isdigit() and line1[2].isalpha() and line2.isdigit()):
        return False
    return True


def is_valid_plate_text(line1: str, line2: str) -> bool:
    """Định dạng OCR hai dòng; nhận cả dòng trên 3 ký tự như 73A.

Không thay bộ lọc dataset xe máy 4–5 ký tự dùng trong E1–E5. Đây là kiểm tra cấu
trúc chuỗi, không xác nhận biển được cấp hợp lệ hay phân loại loại phương tiện.
"""
    if not (3 <= len(line1) <= 5 and len(line2) in (4, 5)):
        return False
    if not (all(c in "0123456789" for c in line1[:2]) and line1[2] in "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
            and all(c in "0123456789" for c in line2)):
        return False
    if len(line1) >= 4 and line1[3] not in "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ":
        return False
    return len(line1) != 5 or line1[4] in "0123456789"


def load_yolo_folder(folder: str | Path) -> list[Plate]:
    folder = Path(folder)
    plates = []
    for p in sorted(folder.glob("*.jpg")):
        pl = load_yolo_plate(p)
        if pl is not None:
            plates.append(pl)
    return plates


def load_csv_folder(folder: str | Path, csv_name: str = "labels.csv") -> list[Plate]:
    """Đọc ảnh tự chụp theo file CSV (xem docstring đầu module)."""
    folder = Path(folder)
    plates = []
    with open(folder / csv_name, encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            crop = None
            if row.get("x") not in (None, ""):
                crop = tuple(int(float(row[k])) for k in ("x", "y", "w", "h"))
            plates.append(
                Plate(
                    path=folder / row["file"],
                    line1=row["line1"].strip().upper().replace("-", ""),
                    line2=row["line2"].strip().upper().replace(".", ""),
                    crop=crop,
                )
            )
    return plates
