"""Chế độ "thực tế" cho giao diện: chịu được ánh sáng YẾU và ảnh MỜ.

Phần lõi của đề tài (thách thức C = ánh sáng không đều) là ``pipeline.run`` với
phương pháp đề xuất. Ảnh ngoài thực tế còn gặp hai chiều khó khác mà phần lõi đã
cố định bằng giả định: (1) thiếu sáng toàn biển ⇒ tương phản thấp + nhiễu cảm biến
lớn; (2) mờ (mất nét / chuyển động). Module này mở rộng có kiểm soát:

1. Tiền xử lý nhiều giả thuyết (Ch.2):
   - gốc
   - kéo giãn tương phản theo phân vị (toán tử điểm) + gamma khi ảnh tối
   - khử nhiễu Non-Local Means (độ mạnh theo ước lượng nhiễu)
   - làm nét bằng mặt nạ mờ (unsharp masking): g + α(g − G_σ*g) — khuếch đại
     thành phần tần số cao mà phép mờ đã làm suy giảm
2. Mỗi giả thuyết × vài cách nhị phân hóa ⇒ một chuỗi ký tự + độ tin cậy.
3. Bỏ phiếu: ưu tiên chuỗi HỢP LỆ định dạng biển VN, cộng dồn độ tin cậy của các
   giả thuyết cho cùng một chuỗi.
Đánh giá định lượng: scripts/e5_dieu_kien_kho.py.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, replace
from pathlib import Path
import json

import cv2
import numpy as np

from .binarize import BinParams, binarize
from .dataset import is_valid_plate_text, is_valid_moto_plate
from .geometry import rectify_plate
from .recognize import CharClassifier, char_feature
from .segment import SegParams, char_crop, segment
from .vehicles import is_valid_car_plate, plate_layout


@dataclass
class Hypothesis:
    variant: str
    method: str
    line1: str
    line2: str
    conf: float
    valid: bool
    segs: list
    binary: np.ndarray
    gray: np.ndarray


@dataclass
class RobustResult:
    line1: str
    line2: str
    conf: float
    best: Hypothesis | None
    hyps: list[Hypothesis]
    variants: dict


def noise_sigma(gray: np.ndarray) -> float:
    """Ước lượng độ lệch chuẩn nhiễu (Immerkær 1996): lọc Laplace kiểu chênh lệch."""
    k = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float32)
    r = cv2.filter2D(gray.astype(np.float32), -1, k)
    h, w = gray.shape
    if h <= 2 or w <= 2:
        return 0.0
    return float(np.sqrt(np.pi / 2) * np.abs(r[1:-1, 1:-1]).sum() / (6 * (w - 2) * (h - 2)))


def stretch(gray: np.ndarray, lo=1, hi=99) -> np.ndarray:
    a, b = np.percentile(gray, [lo, hi])
    if b - a < 5:
        return gray
    g = np.clip((gray.astype(np.float32) - a) * 255.0 / (b - a), 0, 255)
    if np.median(gray) < 90:  # ảnh tối: gamma < 1 kéo vùng tối lên
        g = 255.0 * (g / 255.0) ** 0.7
    return g.astype(np.uint8)


def unsharp(gray: np.ndarray, sigma=2.0, amount=1.2) -> np.ndarray:
    g = gray.astype(np.float32)
    return np.clip(g + amount * (g - cv2.GaussianBlur(g, (0, 0), sigma)), 0, 255).astype(np.uint8)


def variants(gray: np.ndarray) -> dict[str, np.ndarray]:
    v = {"goc": gray}
    st = stretch(gray)
    v["tuong_phan"] = st
    ns = noise_sigma(st)
    dn = cv2.fastNlMeansDenoising(st, None, h=float(np.clip(2.5 * ns, 3, 25)), templateWindowSize=5, searchWindowSize=15) if ns > 2 else st
    v["khu_nhieu"] = dn
    v["lam_net"] = unsharp(dn, sigma=2.0, amount=1.2)
    v["lam_net_manh"] = unsharp(dn, sigma=3.0, amount=2.0)
    return v


def _read(gray, bp: BinParams, clf: CharClassifier, score_cache=None, layout="two_line", plate_kind="motorcycle"):
    br = binarize(gray, bp)
    segs, masked = segment(br.binary, SegParams(layout=layout))
    lines, confs = ["", ""], []
    score_cache = {} if score_cache is None else score_cache
    for li in (0, 1):
        ss = [s for s in segs if s.line == li]
        crops = [char_crop(masked, s) for s in ss]
        keys = [(c.shape, c.tobytes()) for c in crops]
        missing = {key: crop for key, crop in zip(keys, crops) if key not in score_cache}
        if missing:
            features = np.stack([char_feature(crop) for crop in missing.values()])
            scores = clf.model.decision_function(features)
            for key, scores_row in zip(missing, scores):
                score_cache[key] = scores_row
        scores = np.asarray([score_cache[key] for key in keys])
        if layout == "single_line":
            a, b, c = clf.decode_single_line(scores)
            return a, b, c, segs, br.binary
        t, c = clf.decode_scores(scores, li, plate_kind=plate_kind)
        lines[li] = t
        if ss:
            confs.append(c)
    return lines[0], lines[1], float(np.mean(confs)) if confs else 0.0, segs, br.binary


def collect_hypotheses(gray_norm, clf, methods, profile="hybrid", rectify=False,
                       layout="two_line", plate_kind="motorcycle"):
    """``gray_norm``: ảnh xám biển đã chuẩn hóa chiều cao (to_gray_norm)."""
    vs = variants(gray_norm)
    if layout == "auto":
        layout = plate_layout(gray_norm)
    if rectify:
        rectified = rectify_plate(gray_norm)
        if rectified is not None:
            vs.update({f"nan_phoi_canh/{k}": v for k, v in variants(rectified.image).items()})
    if profile == "compact":
        vs = {k: v for k, v in vs.items() if k.rsplit("/", 1)[-1] in ("goc", "khu_nhieu", "lam_net")}
    base = methods["proposed"]
    bins = {
        "de_xuat": base,
        "de_xuat_s_lon": replace(base, close_k=0.30),
        "sauvola": methods.get("ref_sauvola", BinParams(method="sauvola")),
        "closing_sauvola": methods.get("closing_sauvola", BinParams(method="closing_sauvola")),
    }
    if profile == "legacy":
        bins.pop("closing_sauvola")
    if profile.startswith("car_"):
        bins.pop("closing_sauvola")
        bins["otsu"] = BinParams(method="otsu")
    hyps = []
    score_cache = {}  # chỉ sống trong một ảnh / một classifier, không làm tăng RAM lâu dài
    for vn, g in vs.items():
        for bn, bp in bins.items():
            l1, l2, c, segs, b = _read(g, bp, clf, score_cache, layout, plate_kind)
            valid = is_valid_car_plate(l1, l2) if plate_kind == "car" else is_valid_plate_text(l1, l2)
            hyps.append(Hypothesis(vn, bn, l1, l2, c, valid, segs, b, g))
    return hyps, vs


def select_hypotheses(hyps, profile="hybrid", plate_kind="motorcycle"):
    """Chỉ số đồng thuận là điểm xếp hạng, không phải xác suất đúng."""
    if profile == "legacy":
        hyps = [h for h in hyps if h.method not in ("closing_sauvola", "otsu")]
    elif profile == "compact":
        hyps = [h for h in hyps if h.variant.rsplit("/", 1)[-1] in ("goc", "khu_nhieu", "lam_net")]
    elif profile.startswith("car_"):
        hyps = [h for h in hyps if h.method != "closing_sauvola"]
    elif profile != "hybrid":
        raise ValueError(f"Unknown robust profile: {profile}")
    # Giữ cách đọc xe máy 4–5 ký tự khi có ứng viên hợp lệ. Chỉ mở định dạng
    # 3 ký tự khi mọi ứng viên của định dạng gốc đều thất bại, tránh ưu tiên
    # chuỗi ngắn do mất ký tự trên ảnh xe máy tối/mờ.
    if plate_kind == "car":
        pool = [h for h in hyps if h.valid and is_valid_car_plate(h.line1, h.line2)] or hyps
    else:
        pool = ([h for h in hyps if h.valid and is_valid_moto_plate(h.line1, h.line2)]
                or [h for h in hyps if h.valid] or hyps)
    if profile in ("car_balanced", "car_raw_consensus"):
        def family(h):
            return "closing" if h.method.startswith("de_xuat") else h.method
        if profile == "car_raw_consensus":
            raw = [h for h in pool if h.variant == "goc"]
            supporters = defaultdict(set)
            for h in raw:
                supporters[(h.line1, h.line2)].add(family(h))
            agreed = {key for key, families in supporters.items() if len(families) >= 2}
            if len(agreed) == 1:
                pool = [h for h in raw if (h.line1, h.line2) in agreed]
        # Một ảnh nhị phân giống hệt nhau trong cùng họ chỉ là một bằng chứng.
        # Hai kích thước kernel của phép đóng không được tính thành hai họ độc lập.
        unique = {}
        for h in pool:
            key = (family(h), h.binary.shape, h.binary.tobytes())
            if key not in unique or h.conf > unique[key].conf:
                unique[key] = h
        totals = defaultdict(float)
        for h in unique.values():
            totals[family(h)] += max(h.conf, 0) + .5
        votes = defaultdict(float)
        for h in unique.values():
            votes[(h.line1, h.line2)] += (max(h.conf, 0)+.5)/totals[family(h)]
        (l1, l2), score = max(votes.items(), key=lambda item: item[1])
        best = max((h for h in pool if (h.line1, h.line2) == (l1, l2)), key=lambda h: h.conf)
        return l1, l2, score/max(len(totals), 1), best, hyps
    votes: dict[tuple, float] = defaultdict(float)
    for h in pool:
        votes[(h.line1, h.line2)] += max(h.conf, 0.0) + 0.5  # +0.5: mỗi giả thuyết là một phiếu
    (l1, l2), score = max(votes.items(), key=lambda kv: kv[1])
    best = max((h for h in pool if (h.line1, h.line2) == (l1, l2)), key=lambda h: h.conf)
    return l1, l2, score / max(len(hyps), 1), best, hyps


def recognize_robust(gray_norm: np.ndarray, clf: CharClassifier, methods: dict[str, BinParams], profile=None,
                     rectify=None, layout="two_line", plate_kind="motorcycle") -> RobustResult:
    path = Path(__file__).resolve().parents[1] / "configs" / "robust.json"
    config = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    if profile is None:
        profile = config.get("car_profile", "legacy") if plate_kind == "car" else config.get("profile", "legacy")
    if rectify is None:
        rectify = config.get("rectify_short_series", True)
    # Không chạy các nhánh không tham gia bỏ phiếu ở cấu hình đã khóa.
    hyps, vs = collect_hypotheses(gray_norm, clf, methods, profile, layout=layout, plate_kind=plate_kind)
    l1, l2, conf, best, hyps = select_hypotheses(hyps, profile, plate_kind)
    if rectify and len(l1) == 3 and rectify_plate(gray_norm) is not None:
        # Biển dòng trên 3 ký tự nằm ngoài dữ liệu xe máy đã đánh giá. Thử
        # thêm ảnh nắn phối cảnh, giữ cả giả thuyết gốc để đối chiếu.
        hyps, vs = collect_hypotheses(gray_norm, clf, methods, profile, rectify=True, layout=layout, plate_kind=plate_kind)
        l1, l2, conf, best, hyps = select_hypotheses(hyps, profile, plate_kind)
    return RobustResult(l1, l2, conf, best, hyps, vs)
