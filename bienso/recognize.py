"""Nhận dạng ký tự (Ch.3 đặc trưng + Ch.5 nhận dạng): HOG + SVM.

Bộ phân loại được huấn luyện MỘT LẦN trên tập phát triển và dùng CHUNG cho mọi
phương pháp nhị phân hóa ⇒ khác biệt về độ chính xác chỉ đến từ bước xử lý
ánh sáng + tách ký tự (điều kiện cần cho ablation E3).

Ràng buộc định dạng biển xe máy VN (dùng chung cho mọi phương pháp):
    dòng 1: [số][số][chữ][chữ|số]([số])   ví dụ 59X1, 29AB, 54T1
    dòng 2: 4–5 chữ số
"""
from __future__ import annotations

import pickle
from pathlib import Path

import cv2
import numpy as np
from skimage.feature import hog

from .dataset import CLASSES

CH_W, CH_H = 24, 48
DIGITS = set("0123456789")
LETTERS = set("ABCDEFGHKLMNPRSTUVXYZ")  # chữ cái gặp trên biển VN (không dùng I, J, O, Q, W — dễ nhầm với số)


def char_feature(crop: np.ndarray) -> np.ndarray:
    """crop nhị phân (255 = mực) → vector HOG. Đệm về tỷ lệ 1:2 rồi đổi cỡ."""
    h, w = crop.shape
    target_w = max(w, int(round(h * CH_W / CH_H)))
    target_h = max(h, int(round(target_w * CH_H / CH_W)))
    canvas = np.zeros((target_h, target_w), np.uint8)
    oy, ox = (target_h - h) // 2, (target_w - w) // 2
    canvas[oy : oy + h, ox : ox + w] = crop
    canvas = cv2.copyMakeBorder(canvas, 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=0)
    img = cv2.resize(canvas, (CH_W, CH_H), interpolation=cv2.INTER_AREA)
    f = hog(img, orientations=9, pixels_per_cell=(6, 6), cells_per_block=(2, 2), feature_vector=True)
    return f.astype(np.float32)


def allowed_sets(line: int, n: int, plate_kind="motorcycle") -> list[set[str]]:
    if line == 1:
        return [DIGITS] * n
    sets = []
    for i in range(n):
        if i < 2:
            sets.append(DIGITS)
        elif i == 2:
            sets.append(LETTERS)
        elif i == 3:
            sets.append(LETTERS if plate_kind == "car" else LETTERS | DIGITS)
        else:
            sets.append(DIGITS)
    return sets


class CharClassifier:
    def __init__(self, model=None, classes=None):
        self.model = model
        self.classes = classes

    def fit(self, X: np.ndarray, y: list[str]):
        from sklearn.svm import SVC

        self.model = SVC(C=10, gamma="scale", decision_function_shape="ovr")
        self.model.fit(X, y)
        self.classes = list(self.model.classes_)
        return self

    def predict_line(self, feats: list[np.ndarray], line: int, use_format: bool = True, plate_kind="motorcycle") -> str:
        if not feats:
            return ""
        scores = self.model.decision_function(np.stack(feats))
        if scores.ndim == 1:
            scores = scores[None, :]
        out = []
        sets = allowed_sets(line, len(feats), plate_kind) if use_format else [set(CLASSES)] * len(feats)
        for i, s in enumerate(scores):
            mask = np.array([c in sets[i] for c in self.classes])
            s = np.where(mask, s, -np.inf) if mask.any() else s
            out.append(self.classes[int(np.argmax(s))])
        return "".join(out)

    def predict_line_scored(self, feats: list[np.ndarray], line: int, use_format: bool = True, plate_kind="motorcycle") -> tuple[str, float]:
        """Như predict_line, kèm độ tin cậy = trung bình biên (điểm hạng 1 − hạng 2)."""
        if not feats:
            return "", 0.0
        scores = self.model.decision_function(np.stack(feats))
        if scores.ndim == 1:
            scores = scores[None, :]
        return self.decode_scores(scores, line, use_format, plate_kind)

    def decode_scores(self, scores: np.ndarray, line: int, use_format: bool = True, plate_kind="motorcycle") -> tuple[str, float]:
        """Giải mã điểm đã tính; cho phép tái sử dụng điểm của crop giống hệt nhau."""
        if len(scores) == 0:
            return "", 0.0
        sets = allowed_sets(line, len(scores), plate_kind) if use_format else [set(CLASSES)] * len(scores)
        out, margins = [], []
        for i, s in enumerate(scores):
            mask = np.array([c in sets[i] for c in self.classes])
            s = np.where(mask, s, -np.inf) if mask.any() else s
            o = np.argsort(-s)
            out.append(self.classes[int(o[0])])
            margins.append(float(s[o[0]] - s[o[1]]) if np.isfinite(s[o[1]]) else float(s[o[0]]))
        return "".join(out), float(np.mean(margins))

    def decode_single_line(self, scores):
        """Thử seri 1/2 chữ, sau đó 4/5 số; không ép mọi vị trí sau chữ thứ nhất thành số."""
        n = len(scores)
        candidates = []
        for prefix_length in (3, 4):
            if n-prefix_length not in (4, 5):
                continue
            allowed = [DIGITS, DIGITS] + [LETTERS]*(prefix_length-2) + [DIGITS]*(n-prefix_length)
            text, ranks, margins = [], [], []
            for row, permitted in zip(scores, allowed):
                indices = [i for i, ch in enumerate(self.classes) if ch in permitted]
                if not indices:
                    break
                order = sorted(indices, key=lambda i: row[i], reverse=True)
                text.append(self.classes[order[0]])
                ranks.append(row[order[0]])
                margins.append(row[order[0]]-row[order[1]] if len(order) > 1 else 0)
            if len(text) == n:
                text = "".join(text)
                candidates.append((np.mean(ranks), text[:prefix_length], text[prefix_length:], float(np.mean(margins))))
        if not candidates:
            text = "".join(self.classes[int(np.argmax(row))] for row in scores)
            return text[:3], text[3:], 0.0
        _, prefix, serial, margin = max(candidates, key=lambda c: c[0])
        return prefix, serial, margin

    def save(self, path: str | Path):
        import os
        import tempfile
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as f:
                temporary = Path(f.name)
                pickle.dump({"model": self.model, "classes": self.classes}, f)
            os.replace(temporary, path)
        finally:
            if temporary is not None and temporary.exists():
                temporary.unlink()

    @classmethod
    def load(cls, path: str | Path) -> "CharClassifier":
        with open(path, "rb") as f:
            d = pickle.load(f)
        return cls(d["model"], d["classes"])
