"""Mô hình chiếu sáng, đo cường độ thách thức C và ước lượng nền chiếu sáng.

Mô hình tạo ảnh (Ch.2, toán tử điểm):  I(x,y) = L(x,y) · R(x,y)
    L : cường độ chiếu sáng — biến thiên chậm (tần số thấp) nhưng có thể có
        bước nhảy (mép bóng đổ).
    R : hệ số phản xạ — nền biển trắng R_bg ≈ 0.8, mực chữ đen R_ink ≈ 0.1–0.2.

Một ngưỡng toàn cục T tách đúng chữ/nền khi và chỉ khi
    max_ink  L·R_ink  <  T  <  min_bg  L·R_bg
Điều kiện tồn tại T:  Ω = max(I_ink) / min(I_bg) < 1.
Ω vượt 1 khi tỷ số chiếu sáng U = L_max/L_min vượt độ tương phản phản xạ
K = R_bg/R_ink trong mô hình lý tưởng; không bảo đảm điểm gãy của OCR.
Phép đo bên dưới dùng phân vị và lưới nên omega là ƯỚC LƯỢNG, không phải cực trị thật.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .dataset import CharBox

# ---------------------------------------------------------------------------
# Đo cường độ thách thức C
# ---------------------------------------------------------------------------


@dataclass
class CMeasure:
    U: float  # tỷ số chiếu sáng nền: max/min mức nền giữa các ô lưới (≥ 1)
    K: float  # độ tương phản cục bộ trung vị: nền/mực trong cùng một ô
    omega: float  # chỉ báo chồng lấn ước lượng từ phân vị; không là điều kiện cần/đủ OCR
    sat: float  # tỷ lệ pixel bão hòa (≥ 250) trong vùng biển
    dark: float  # mức nền tối nhất (0–255)


def _inner(gray: np.ndarray, margin: float = 0.08) -> tuple[np.ndarray, int, int]:
    H, W = gray.shape
    my, mx = int(H * margin), int(W * margin)
    return gray[my : H - my, mx : W - mx], mx, my


def measure_c(gray: np.ndarray, chars: list[CharBox] | None = None, grid=(4, 4)) -> CMeasure:
    """Đo cường độ ánh sáng không đều trên ảnh xám đã cắt sát biển.

    Không dùng bất kỳ bước nào của phương pháp đề xuất (tránh lập luận vòng):
    - Chia vùng trong biển thành lưới ô. Trong mỗi ô, mức nền = phân vị 70,
      mức mực = phân vị 10 (nền chiếm phần lớn diện tích nên p70 rơi vào nền).
    - Nếu có khung ký tự tham chiếu (``chars``), mực được đo chính xác trong
      từng khung ký tự và nền được đo ngoài các khung.
    """
    g = gray.astype(np.float32)
    if chars:
        # Chỉ đo trên BỀ MẶT BIỂN: hình chữ nhật bao các ký tự tham chiếu, nới nhẹ.
        # (Đo trên cả ảnh cắt sẽ lẫn vùng tối ngoài biển khi biển nghiêng — đó là
        # chiều khó "góc nhìn", không phải "ánh sáng".)
        mh = float(np.median([b.h for b in chars]))
        x0 = max(0, int(min(b.x for b in chars) - 0.15 * mh))
        y0 = max(0, int(min(b.y for b in chars) - 0.10 * mh))
        x1 = min(g.shape[1], int(max(b.x + b.w for b in chars) + 0.15 * mh))
        y1 = min(g.shape[0], int(max(b.y + b.h for b in chars) + 0.10 * mh))
        inner, ox, oy = g[y0:y1, x0:x1], x0, y0
    else:
        inner, ox, oy = _inner(g, margin=0.03)
    h, w = inner.shape
    gy, gx = grid
    bg_levels, ink_levels, Ks = [], [], []

    if chars:
        mask_char = np.zeros(g.shape, np.uint8)
        for b in chars:
            cv2.rectangle(mask_char, (b.x - 1, b.y - 1), (b.x + b.w + 1, b.y + b.h + 1), 255, -1)
        mask_char = mask_char[oy : oy + h, ox : ox + w]
    for i in range(gy):
        for j in range(gx):
            ys, ye = i * h // gy, (i + 1) * h // gy
            xs, xe = j * w // gx, (j + 1) * w // gx
            cell = inner[ys:ye, xs:xe]
            if chars:
                m = mask_char[ys:ye, xs:xe] == 0
                if m.sum() < 0.1 * cell.size:
                    continue
                bg = float(np.percentile(cell[m], 70))
            else:
                # Không có khung ký tự (ảnh tự chụp): ảnh phải được CẮT SÁT bề mặt
                # biển. Phân vị 70 / lưới 4×4 được hiệu chỉnh trên tập phát triển
                # để khớp với phép đo dùng khung ký tự (Spearman 0.88, khớp tầng 84%).
                bg = float(np.percentile(cell, 70))
                ink = float(np.percentile(cell, 10))
                if bg > 1.3 * ink:  # ô có chứa mực
                    ink_levels.append(ink)
                    Ks.append(bg / max(ink, 1.0))
            bg_levels.append(bg)

    if chars:
        # mực của từng ký tự: phân vị 20 bên trong khung ký tự (nét chữ chiếm ~30–50% khung)
        for b in chars:
            roi = g[max(b.y, 0) : b.y + b.h, max(b.x, 0) : b.x + b.w]
            if roi.size == 0:
                continue
            ink = float(np.percentile(roi, 20))
            ink_levels.append(ink)
            # nền quanh ký tự: phân vị 90 của vùng nới rộng
            pad = max(2, b.h // 4)
            ring = g[max(b.y - pad, 0) : b.y + b.h + pad, max(b.x - pad, 0) : b.x + b.w + pad]
            Ks.append(float(np.percentile(ring, 90)) / max(ink, 1.0))

    bg_levels = np.array(bg_levels) if bg_levels else np.array([float(np.percentile(inner, 90))])
    U = float(bg_levels.max() / max(bg_levels.min(), 1.0))
    K = float(np.median(Ks)) if Ks else 1.0
    omega = float(max(ink_levels) / max(bg_levels.min(), 1.0)) if ink_levels else 0.0
    sat = float((inner >= 250).mean())
    return CMeasure(U=U, K=K, omega=omega, sat=sat, dark=float(bg_levels.min()))


# ---------------------------------------------------------------------------
# Ước lượng nền chiếu sáng L̂ (thành phần cốt lõi của phương pháp đề xuất)
# ---------------------------------------------------------------------------


def background_closing(gray: np.ndarray, ksize: int, post_blur: float = 0.0) -> np.ndarray:
    """Ước lượng L̂·R_bg bằng phép ĐÓNG hình thái học xám (dãn rồi co).

    Cơ chế: phép dãn xám = lọc MAX trong cửa sổ s×s. Nét chữ tối có bề rộng
    w < s nên trong mọi cửa sổ đều còn pixel nền sáng ⇒ MAX "xóa" nét chữ,
    chỉ để lại nền. Phép co (MIN) sau đó trả biên của vùng sáng về đúng vị trí,
    nên mép bóng đổ (bước nhảy của L) được GIỮ NGUYÊN — khác với lọc thông
    thấp tuyến tính vốn làm nhòe bước nhảy.
    Điều kiện đủ: bề rộng nét w < s < kích thước đặc trưng của vùng bóng.
    """
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
    bg = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, k)
    # post_blur > 0: làm trơn Gauss σ = post_blur·s sau phép đóng (phiên bản 1 dùng 1/6).
    # E4 cho thấy bước này phá tính chất giữ mép: L̂ bị nhòe qua mép bóng ⇒ một dải
    # mảnh dọc mép có R̂ thấp, bị coi là mực, nối liền các ký tự. Phiên bản 2: tắt.
    if post_blur > 0:
        bg = cv2.GaussianBlur(bg, (0, 0), post_blur * ksize)
    return bg


def background_gaussian(gray: np.ndarray, sigma: float) -> np.ndarray:
    """Ước lượng L̂ bằng lọc thông thấp Gauss (tương đương lọc đồng hình kinh điển,
    làm việc trên ảnh gốc). Dùng làm biến thể đối chứng: lọc tuyến tính lấy TRUNG
    BÌNH cả nét chữ tối ⇒ L̂ bị kéo xuống quanh chữ và mép bóng bị nhòe."""
    return cv2.GaussianBlur(gray, (0, 0), sigma)


def normalize_by_background(gray: np.ndarray, bg: np.ndarray) -> np.ndarray:
    """R̂ = I / L̂, đưa về thang 0–255. Phép chia (thay vì trừ) vì mô hình là nhân:
    log I = log L + log R ⇒ chia cho L̂ loại bỏ L mà không phụ thuộc mức sáng."""
    r = gray.astype(np.float32) / np.maximum(bg.astype(np.float32), 1.0)
    return np.clip(r * 255.0, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# Tạo ánh sáng không đều có kiểm soát (cho E4)
# ---------------------------------------------------------------------------


def apply_illumination(gray: np.ndarray, field: np.ndarray, noise_sigma: float = 0.0, seed: int = 0) -> np.ndarray:
    """I' = clip(round(I · field + n)) — mô phỏng thay đổi L, có lượng tử hóa 8 bit,
    bão hòa ở 255 và (tùy chọn) nhiễu cảm biến cộng."""
    out = gray.astype(np.float32) * field
    if noise_sigma > 0:
        rng = np.random.default_rng(seed)
        out += rng.normal(0, noise_sigma, out.shape)
    return np.clip(np.round(out), 0, 255).astype(np.uint8)


def field_hard_shadow(shape, attenuation: float, angle_deg: float = 60.0, softness: float = 1.0) -> np.ndarray:
    """Bóng đổ có mép sắc cắt chéo qua biển: một nửa được nhân với ``attenuation``."""
    H, W = shape
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    a = np.deg2rad(angle_deg)
    d = (xx - W / 2) * np.cos(a) + (yy - H / 2) * np.sin(a)
    t = 1.0 / (1.0 + np.exp(-d / max(softness, 1e-3)))  # 0 → 1 qua mép bóng
    return attenuation + (1.0 - attenuation) * t


def field_glare(shape, gain: float, center=(0.65, 0.35), radius: float = 0.35) -> np.ndarray:
    """Đốm lóa (đèn pha / phản xạ gương): hệ số khuếch đại Gauss, đỉnh = ``gain``."""
    H, W = shape
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    cy, cx = center[1] * H, center[0] * W
    r = radius * max(H, W)
    return 1.0 + (gain - 1.0) * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * r * r))


def field_stripe(shape, width: int, attenuation: float = 0.35, angle_deg: float = 75.0) -> np.ndarray:
    """Dải bóng hẹp (bóng của thanh chắn/dây) bề rộng ``width`` pixel."""
    H, W = shape
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    a = np.deg2rad(angle_deg)
    d = np.abs((xx - W * 0.5) * np.cos(a) + (yy - H / 2) * np.sin(a))
    f = np.ones(shape, np.float32)
    f[d < width / 2] = attenuation
    return f
