"""Tách ký tự từ ảnh nhị phân bằng thành phần liên thông (Ch.4 — phân đoạn).

Các bước (giống hệt nhau cho mọi phương pháp nhị phân hóa, để khác biệt kết quả
chỉ đến từ bước nhị phân hóa):
    0. Mặt nạ bề mặt biển: thành phần NỀN lớn nhất (bù của ảnh nhị phân) → bao
       lồi → co vào vài pixel. Chỉ giữ mực bên trong ⇒ cắt rời ký tự khỏi vùng
       tối ngoài biển và khỏi viền khung biển.
    1. Gán nhãn thành phần liên thông 8-lân cận, lọc lỏng (bỏ đốm nhiễu, mảng quá lớn).
    2. Chia 2 dòng theo khoảng trống lớn nhất trên trục y (dùng các thành phần cao).
    3. Trong mỗi dòng: GỘP mảnh vỡ chồng nhau theo trục x (trước khi lọc chiều
       cao, để ký tự bị vỡ nét không bị loại), rồi lọc theo hình học ký tự,
       bỏ dấu '-' '.', tách thành phần quá rộng (hai ký tự dính) tại cực tiểu
       hình chiếu dọc.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Seg:
    x: int
    y: int
    w: int
    h: int
    line: int = 0
    area: int = 0

    @property
    def box(self):
        return (self.x, self.y, self.w, self.h)

    @property
    def cy(self) -> float:
        return self.y + self.h / 2


@dataclass
class SegParams:
    layout: str = "two_line"
    use_plate_mask: bool = False  # thử trên tập phát triển: cắt mất nét ký tự sát mép ⇒ giảm độ chính xác
    mask_erode: float = 0.025  # độ co mặt nạ bề mặt biển / H
    detach_border: bool = False  # thử trên tập phát triển: không cải thiện ⇒ tắt
    detach_r: int = 2
    min_h: float = 0.20  # chiều cao ký tự tối thiểu / H
    max_h: float = 0.58
    min_aspect: float = 0.10  # w/h (chữ "1" hẹp nhất ≈ 0.15)
    max_aspect: float = 1.6  # cho phép 2 ký tự dính (sẽ được tách)
    min_fill: float = 0.12
    max_fill: float = 0.92
    row_h_ratio: float = 0.65  # bỏ thành phần thấp hơn 0.65 × trung vị chiều cao dòng


def plate_mask(binary: np.ndarray, erode_frac: float) -> np.ndarray:
    """Bề mặt biển = bao lồi của vùng nền (0 trong ``binary``) lớn nhất."""
    H, W = binary.shape
    bg = (binary == 0).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(bg, connectivity=4)
    if n < 2:
        return np.full_like(binary, 255)
    i = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    if st[i, cv2.CC_STAT_AREA] < 0.2 * H * W:  # nền vỡ vụn ⇒ không tin được mặt nạ
        return np.full_like(binary, 255)
    pts = cv2.findNonZero((lab == i).astype(np.uint8))
    hull = cv2.convexHull(pts)
    m = np.zeros_like(binary)
    cv2.fillConvexPoly(m, hull, 255)
    e = max(1, int(round(erode_frac * H)))
    return cv2.erode(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * e + 1, 2 * e + 1)))


def _detach_border(binary: np.ndarray, r: int) -> np.ndarray:
    """Ký tự sát mép thường dính vào vùng tối ngoài biển qua một cầu nối mảnh.
    Với các thành phần chạm mép ảnh: mở hình thái (bán kính r) để cắt cầu nối,
    phần chạm mép sau khi mở bị bỏ, phần còn lại (ký tự) được giữ nguyên nét
    gốc. Thành phần không chạm mép không bị động tới."""
    H, W = binary.shape
    n, lab, st, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    touch = [i for i in range(1, n) if st[i, 0] <= 0 or st[i, 1] <= 0 or st[i, 0] + st[i, 2] >= W or st[i, 1] + st[i, 3] >= H]
    if not touch:
        return binary
    tmask = np.isin(lab, touch).astype(np.uint8) * 255
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    opened = cv2.morphologyEx(tmask, cv2.MORPH_OPEN, k)
    n2, lab2, st2, _ = cv2.connectedComponentsWithStats(opened, connectivity=8)
    keep = np.zeros_like(binary)
    for i in range(1, n2):
        x, y, w, h = st2[i, :4]
        if x <= 0 or y <= 0 or x + w >= W or y + h >= H:
            continue
        keep[lab2 == i] = 255
    # khôi phục nét gốc quanh phần được giữ (giãn r rồi giao với mặt nạ gốc)
    keep = cv2.bitwise_and(cv2.dilate(keep, k), tmask)
    out = binary.copy()
    out[tmask > 0] = 0
    return cv2.bitwise_or(out, keep)


def _union(a: Seg, b: Seg) -> Seg:
    x0, y0 = min(a.x, b.x), min(a.y, b.y)
    x1, y1 = max(a.x + a.w, b.x + b.w), max(a.y + a.h, b.y + b.h)
    return Seg(x0, y0, x1 - x0, y1 - y0, a.line, a.area + b.area)


def _split_wide(s: Seg, binary: np.ndarray, ref_w: float) -> list[Seg]:
    n = int(round(s.w / ref_w))
    if n < 2:
        return [s]
    roi = binary[s.y : s.y + s.h, s.x : s.x + s.w] > 0
    proj = roi.sum(axis=0).astype(np.float32)
    cuts = []
    for i in range(1, n):
        c = int(i * s.w / n)
        lo, hi = max(1, c - int(0.25 * ref_w)), min(s.w - 1, c + int(0.25 * ref_w))
        cuts.append(c if hi <= lo else lo + int(np.argmin(proj[lo:hi])))
    xs = [0] + cuts + [s.w]
    out = []
    for i in range(n):
        if xs[i + 1] - xs[i] > 1:
            a = int(roi[:, xs[i] : xs[i + 1]].sum())
            out.append(Seg(s.x + xs[i], s.y, xs[i + 1] - xs[i], s.h, s.line, a))
    return out


def segment(binary: np.ndarray, p: SegParams | None = None) -> tuple[list[Seg], np.ndarray]:
    """Trả về (danh sách ký tự, ảnh nhị phân đã áp mặt nạ bề mặt biển)."""
    p = p or SegParams()
    if p.layout == "single_line":
        return segment_single_line(binary), binary
    H, W = binary.shape
    if p.use_plate_mask:
        binary = cv2.bitwise_and(binary, plate_mask(binary, p.mask_erode))
    if p.detach_border:
        binary = _detach_border(binary, p.detach_r)
    n, _, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    comps: list[Seg] = []
    for i in range(1, n):
        x, y, w, h, area = (int(v) for v in stats[i])
        if area < 0.0008 * H * W or h > p.max_h * H or w > 0.5 * W:
            continue
        if x <= 0 or y <= 0 or x + w >= W or y + h >= H:
            continue
        comps.append(Seg(x, y, w, h, 0, area))
    tall = [s for s in comps if s.h >= p.min_h * H]
    if not tall:
        return [], binary

    # --- chia 2 dòng: ngưỡng = giữa khoảng trống lớn nhất của tâm các thành phần cao
    cys = np.sort([s.cy for s in tall])
    thr = H / 2
    if len(cys) >= 2:
        gaps = np.diff(cys)
        k = int(np.argmax(gaps))
        if gaps[k] > 0.5 * float(np.median([s.h for s in tall])):
            thr = (cys[k] + cys[k + 1]) / 2
    rows = [[s for s in comps if s.cy < thr], [s for s in comps if s.cy >= thr]]

    out: list[Seg] = []
    for li, row in enumerate(rows):
        row_tall = [s for s in row if s.h >= p.min_h * H]
        if not row_tall:
            continue
        mh = float(np.median([s.h for s in row_tall]))
        band = (np.median([s.y for s in row_tall]) - 0.15 * mh, np.median([s.y + s.h for s in row_tall]) + 0.15 * mh)
        # thành phần cao luôn giữ (biển nghiêng ⇒ ký tự đầu/cuối dòng lệch khỏi dải);
        # mảnh nhỏ chỉ giữ nếu tâm nằm trong dải dòng (để gộp mảnh vỡ của ký tự)
        row = [s for s in row if s.h >= p.min_h * H or band[0] <= s.cy <= band[1]]
        row.sort(key=lambda s: s.x)
        # gộp mảnh vỡ chồng nhau theo x
        merged: list[Seg] = []
        for s in row:
            s.line = li
            if merged:
                m = merged[-1]
                ov = min(m.x + m.w, s.x + s.w) - max(m.x, s.x)
                if ov > 0.5 * min(m.w, s.w):
                    merged[-1] = _union(m, s)
                    continue
            merged.append(s)
        ref_w = 0.55 * mh
        for s in merged:
            if not (p.min_h * H <= s.h <= p.max_h * H) or s.h < p.row_h_ratio * mh:
                continue
            asp = s.w / s.h
            fill = s.area / float(s.w * s.h)
            if not (p.min_aspect <= asp <= p.max_aspect and p.min_fill <= fill <= p.max_fill):
                continue
            if s.w > 1.45 * ref_w:
                out.extend(_split_wide(s, binary, ref_w))
            else:
                out.append(s)
    return out, binary


def char_crop(binary: np.ndarray, s: Seg) -> np.ndarray:
    return binary[s.y : s.y + s.h, s.x : s.x + s.w]


def segment_single_line(binary):
    """Biển dài: ký tự cao hơn một nửa chiều cao ảnh, không chia thành hai hàng."""
    h, w = binary.shape
    n, _, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    chars = []
    for i in range(1, n):
        x, y, bw, bh, area = map(int, stats[i])
        if x <= 0 or y <= 0 or x+bw >= w or y+bh >= h:
            continue
        if .25*h <= bh <= .98*h and .06 <= bw/bh <= 3.2 and .08 <= area/(bw*bh) <= .95:
            chars.append(Seg(x, y, bw, bh, 0, area))
    if not chars:
        return []
    height = float(np.median([c.h for c in chars]))
    chars = [c for c in chars if c.h >= .65*height]
    widths = [c.w for c in chars if c.w >= .25*height]
    reference_width = float(np.median(widths)) if widths else .55*height
    out = []
    for char in sorted(chars, key=lambda c: c.x):
        out.extend(_split_wide(char, binary, reference_width)
                   if char.w > max(1.65*reference_width, 1.2*height) else [char])
    return out
