"""Nhị phân hóa ảnh biển: tách mực (chữ) khỏi nền.

Quy ước đầu ra: ảnh uint8, 255 = mực (ký tự), 0 = nền.

Các phương pháp:
    otsu        BASELINE — ngưỡng toàn cục Otsu trên ảnh xám thô.
    proposed    PHƯƠNG PHÁP ĐỀ XUẤT — ước lượng nền chiếu sáng bằng phép đóng
                hình thái học, chia I/L̂ để thu R̂, rồi ngưỡng toàn cục trên R̂.
    gauss_div   Biến thể đối chứng: như proposed nhưng ước lượng nền bằng lọc Gauss
                (lọc thông thấp tuyến tính, tinh thần của lọc đồng hình).
    sauvola     Tham chiếu từ tài liệu: ngưỡng cục bộ Sauvola.
    clahe_otsu  Tham chiếu: cân bằng histogram cục bộ CLAHE rồi Otsu.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np
from skimage.filters import threshold_sauvola

from .illumination import background_closing, background_gaussian, normalize_by_background

NORM_H = 160  # chiều cao chuẩn hóa của biển (pixel) — mọi tham số hình học tính theo đơn vị này


def odd(n: float) -> int:
    n = max(3, int(round(n)))
    return n if n % 2 == 1 else n + 1


def to_gray_norm(img: np.ndarray) -> np.ndarray:
    """BGR/xám → xám, chuẩn hóa chiều cao NORM_H (giữ tỷ lệ)."""
    g = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = g.shape
    s = NORM_H / h
    interp = cv2.INTER_CUBIC if s > 1 else cv2.INTER_AREA
    return cv2.resize(g, (max(1, int(round(w * s))), NORM_H), interpolation=interp)


@dataclass
class BinParams:
    method: str = "proposed"
    close_k: float = 0.20  # kích thước phần tử cấu trúc / NORM_H
    close_blur: float = 0.0  # giữ mép bóng; v1 bật tường minh khi so sánh
    gauss_sigma: float = 0.08  # sigma Gauss / NORM_H                  (gauss_div)
    r_thresh: float = -1.0  # ngưỡng trên R̂ (0–1); <0 ⇒ dùng Otsu trên R̂
    sauvola_w: float = 0.25  # cửa sổ Sauvola / NORM_H
    sauvola_k: float = 0.2
    clahe_clip: float = 2.0
    clahe_tiles: int = 4


@dataclass
class BinResult:
    binary: np.ndarray  # 255 = mực
    steps: dict = field(default_factory=dict)  # ảnh trung gian để hiển thị / E2


def _otsu_inv(g: np.ndarray) -> tuple[np.ndarray, float]:
    t, b = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    return b, float(t)


def binarize(gray: np.ndarray, p: BinParams) -> BinResult:
    """``gray``: ảnh xám đã chuẩn hóa chiều cao (to_gray_norm)."""
    H = gray.shape[0]
    steps: dict = {"1_xam": gray}
    m = p.method
    if m == "otsu":
        b, t = _otsu_inv(gray)
        steps["2_nguong"] = f"Otsu T={t:.0f}"
    elif m in ("proposed", "gauss_div", "closing_sauvola"):
        if m in ("proposed", "closing_sauvola"):
            bg = background_closing(gray, odd(p.close_k * H), p.close_blur)
        else:
            bg = background_gaussian(gray, p.gauss_sigma * H)
        r = normalize_by_background(gray, bg)
        steps["2_nen_L"] = bg
        steps["3_phan_xa_R"] = r
        if m == "closing_sauvola":
            t = threshold_sauvola(r, window_size=odd(p.sauvola_w * H), k=p.sauvola_k)
            b = np.where(r < t, 255, 0).astype(np.uint8)
            steps["4_nguong_cuc_bo"] = np.clip(t, 0, 255).astype(np.uint8)
        elif p.r_thresh < 0:
            b, t = _otsu_inv(r)
        else:
            t = p.r_thresh * 255
            b = np.where(r < t, 255, 0).astype(np.uint8)
        if m != "closing_sauvola":
            steps["4_nguong"] = f"T={t:.0f} trên R̂"
    elif m == "sauvola":
        t = threshold_sauvola(gray, window_size=odd(p.sauvola_w * H), k=p.sauvola_k)
        b = np.where(gray < t, 255, 0).astype(np.uint8)
        steps["2_nguong_cuc_bo"] = np.clip(t, 0, 255).astype(np.uint8)
    elif m == "clahe_otsu":
        cl = cv2.createCLAHE(clipLimit=p.clahe_clip, tileGridSize=(p.clahe_tiles, p.clahe_tiles))
        e = cl.apply(gray)
        steps["2_clahe"] = e
        b, t = _otsu_inv(e)
    else:
        raise ValueError(f"Phương pháp không hỗ trợ: {m}")
    steps["5_nhi_phan"] = b
    return BinResult(binary=b, steps=steps)
