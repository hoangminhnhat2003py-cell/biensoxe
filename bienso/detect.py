"""Khoanh vùng biển số trong ảnh toàn cảnh — TIỆN ÍCH DỰNG CẢNH, KHÔNG TÍNH ĐIỂM.

Dùng mô hình dựng sẵn SSD-MobileNet v1 (ONNX) của repo winter2897
(https://github.com/winter2897/Real-time-Auto-License-Plate-Recognition-with-Jetson-Nano,
networks/az_plate). Theo Mục 5 của đề, mô hình dựng sẵn được phép dùng để thiết
lập phạm vi (cắt về vùng biển) nhưng KHÔNG phải thành phần xử lý thách thức C:
toàn bộ phần xử lý ánh sáng, tách ký tự, nhận dạng là của nhóm (bienso/*.py khác).
Mọi thí nghiệm E1–E4 chạy trên ảnh biển đã cắt sẵn, không đi qua module này.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

MODEL = Path(__file__).resolve().parents[1] / "models" / "plate_detector" / "az_plate_ssdmobilenetv1.onnx"


@dataclass
class Detection:
    x: int
    y: int
    w: int
    h: int
    score: float

    def crop(self, img: np.ndarray, pad: float = 0.06) -> np.ndarray:
        H, W = img.shape[:2]
        px, py = int(self.w * pad), int(self.h * pad)
        x0, y0 = max(0, self.x - px), max(0, self.y - py)
        x1, y1 = min(W, self.x + self.w + px), min(H, self.y + self.h + py)
        return img[y0:y1, x0:x1]


class PlateDetector:
    def __init__(self, model_path: str | Path = MODEL):
        import onnxruntime as ort

        self.sess = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
        self.inp = self.sess.get_inputs()[0].name

    def detect(self, img: np.ndarray, conf: float = 0.4, nms: float = 0.3) -> list[Detection]:
        H, W = img.shape[:2]
        x = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), (300, 300)).astype(np.float32)
        x = ((x - 127.0) / 128.0).transpose(2, 0, 1)[None]
        scores, boxes = self.sess.run(None, {self.inp: x})
        p = scores[0, :, 1]
        keep = p >= conf
        if not keep.any():
            return []
        b = boxes[0][keep] * np.array([W, H, W, H], np.float32)
        p = p[keep]
        rects = [[float(x0), float(y0), float(x1 - x0), float(y1 - y0)] for x0, y0, x1, y1 in b]
        idx = cv2.dnn.NMSBoxes(rects, p.tolist(), conf, nms)
        out = []
        for i in np.array(idx).reshape(-1):
            x0, y0, w, h = rects[i]
            if w < 8 or h < 6:
                continue
            out.append(Detection(int(x0), int(y0), int(w), int(h), float(p[i])))
        out.sort(key=lambda d: -d.score)
        return out
