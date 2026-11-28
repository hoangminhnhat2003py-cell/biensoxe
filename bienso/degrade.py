"""Làm suy giảm ảnh có kiểm soát: thiếu sáng và mờ (dùng cho E5 và tăng cường dữ liệu).

Áp dụng trên ảnh xám đã chuẩn hóa chiều cao NORM_H = 160 px.
"""
from __future__ import annotations

import cv2
import numpy as np


def dark(gray: np.ndarray, factor: float, noise: float = 3.0, seed: int = 0) -> np.ndarray:
    """Thiếu sáng: I' = round(I·factor + n), n ~ N(0, noise). Nhiễu cảm biến giữ
    nguyên về tuyệt đối nên tỷ số tín hiệu/nhiễu giảm tỷ lệ với ``factor``."""
    rng = np.random.default_rng(seed)
    g = gray.astype(np.float32) * factor + rng.normal(0, noise, gray.shape)
    return np.clip(np.round(g), 0, 255).astype(np.uint8)


def gauss_blur(gray: np.ndarray, sigma: float) -> np.ndarray:
    """Mờ do mất nét (xấp xỉ PSF Gauss)."""
    return cv2.GaussianBlur(gray, (0, 0), sigma) if sigma > 0 else gray


def motion_blur(gray: np.ndarray, length: int, angle_deg: float = 0.0) -> np.ndarray:
    """Mờ do chuyển động thẳng: PSF là đoạn thẳng dài ``length`` pixel."""
    if length <= 1:
        return gray
    k = np.zeros((length, length), np.float32)
    k[length // 2, :] = 1.0
    M = cv2.getRotationMatrix2D((length / 2 - 0.5, length / 2 - 0.5), angle_deg, 1.0)
    k = cv2.warpAffine(k, M, (length, length))
    k /= max(k.sum(), 1e-6)
    return cv2.filter2D(gray, -1, k)


def jpeg(gray: np.ndarray, quality: int) -> np.ndarray:
    ok, buf = cv2.imencode(".jpg", gray, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    return cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)


def random_degrade(gray: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Tổ hợp ngẫu nhiên cho tăng cường dữ liệu huấn luyện bộ phân loại ký tự."""
    g = gray
    r = rng.random()
    if r < 0.35:
        g = gauss_blur(g, rng.uniform(1.0, 3.0))
    elif r < 0.6:
        g = motion_blur(g, int(rng.integers(5, 14)), rng.uniform(-20, 20))
    if rng.random() < 0.5:
        g = dark(g, rng.uniform(0.12, 0.45), noise=rng.uniform(1.5, 4.0), seed=int(rng.integers(1 << 30)))
    if rng.random() < 0.3:
        g = jpeg(g, int(rng.integers(25, 60)))
    return g
