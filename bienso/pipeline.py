"""Ghép các bước thành pipeline hoàn chỉnh và định nghĩa các phương pháp so sánh."""
from __future__ import annotations

from dataclasses import dataclass, field, replace

import cv2
import numpy as np

from .binarize import NORM_H, BinParams, binarize, to_gray_norm
from .dataset import Plate
from .metrics import char_accuracy, seg_recall_precision
from .recognize import CharClassifier, char_feature
from .segment import SegParams, char_crop, segment

# Tham số mặc định — được chọn trên TẬP PHÁT TRIỂN bằng scripts/tune_dev.py
# (KHÔNG chỉnh trên tập đánh giá). Cập nhật bằng configs/params.json nếu có.
METHODS: dict[str, BinParams] = {
    "baseline_otsu": BinParams(method="otsu"),
    "proposed": BinParams(method="proposed", close_k=0.2, close_blur=0.0),
    "proposed_v1": BinParams(method="proposed", close_k=0.15, close_blur=1 / 6),
    "ablation_gauss": BinParams(method="gauss_div"),
    "ref_sauvola": BinParams(method="sauvola"),
    "ref_clahe": BinParams(method="clahe_otsu"),
    "closing_sauvola": BinParams(method="closing_sauvola"),
}

LABELS_VI = {
    "baseline_otsu": "Baseline (Otsu toàn cục)",
    "proposed": "Đề xuất v2 (đóng hình thái + chia nền + Otsu)",
    "proposed_v1": "Đề xuất v1 (có làm mờ sau phép đóng)",
    "ablation_gauss": "Biến thể: nền bằng lọc Gauss (đồng hình)",
    "ref_sauvola": "Tham chiếu: Sauvola",
    "ref_clahe": "Tham chiếu: CLAHE + Otsu",
    "closing_sauvola": "Mở rộng: đóng hình thái + chia nền + Sauvola",
}


def load_params(path="configs/params.json") -> None:
    """Nạp tham số đã chọn trên tập phát triển (nếu có) vào METHODS."""
    import json
    from pathlib import Path

    p = Path(path)
    if not p.exists():
        return
    from dataclasses import fields

    d = json.loads(p.read_text(encoding="utf-8"))
    for name, kw in d.items():
        if name in METHODS:
            known = {f.name for f in fields(METHODS[name])}
            METHODS[name] = replace(METHODS[name], **{k: v for k, v in kw.items() if k in known})


@dataclass
class Result:
    line1: str
    line2: str
    segs: list
    steps: dict
    gray: np.ndarray
    char_acc: float = float("nan")
    exact: float = float("nan")
    seg_recall: float = float("nan")
    seg_prec: float = float("nan")
    extra: dict = field(default_factory=dict)

    @property
    def text(self) -> str:
        return f"{self.line1}-{self.line2}"


def gt_boxes_norm(plate: Plate, orig_h: int) -> list[tuple]:
    s = NORM_H / orig_h
    return [(b.x * s, b.y * s, b.w * s, b.h * s) for b in plate.chars]


def run(
    img: np.ndarray,
    bp: BinParams,
    clf: CharClassifier | None,
    plate: Plate | None = None,
    sp: SegParams | None = None,
    use_format: bool = True,
    gray_override: np.ndarray | None = None,
    layout: str = "two_line",
    plate_kind: str = "motorcycle",
) -> Result:
    """Chạy pipeline trên ảnh biển đã cắt (BGR). ``gray_override``: ảnh xám chuẩn
    hóa có sẵn (dùng cho E4 — ánh sáng đã bị làm nặng có kiểm soát)."""
    gray = gray_override if gray_override is not None else to_gray_norm(img)
    if layout == "auto":
        from .vehicles import plate_layout
        layout = plate_layout(gray)
    if layout == "single_line":
        sp = replace(sp or SegParams(), layout="single_line")
    br = binarize(gray, bp)
    segs, masked = segment(br.binary, sp)
    br.steps["6_mat_na_bien"] = masked
    lines = ["", ""]
    if clf is not None and layout == "single_line":
        feats = [char_feature(char_crop(masked, s)) for s in segs]
        if feats:
            scores = clf.model.decision_function(np.stack(feats))
            lines[0], lines[1], _ = clf.decode_single_line(scores)
    elif clf is not None:
        for li in (0, 1):
            ss = [s for s in segs if s.line == li]
            feats = [char_feature(char_crop(masked, s)) for s in ss]
            lines[li] = clf.predict_line(feats, li, use_format, plate_kind)
    res = Result(lines[0], lines[1], segs, br.steps, gray)
    if plate is not None:
        res.char_acc = char_accuracy(lines[0], lines[1], plate.line1, plate.line2)
        res.exact = float(lines[0] == plate.line1 and lines[1] == plate.line2)
        if plate.chars:
            oh = img.shape[0] if img is not None else gray.shape[0]
            r, p = seg_recall_precision([s.box for s in segs], gt_boxes_norm(plate, oh))
            res.seg_recall, res.seg_prec = r, p
    return res


def draw_result(gray: np.ndarray, res: Result) -> np.ndarray:
    vis = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    for s in res.segs:
        color = (0, 200, 0) if s.line == 0 else (255, 120, 0)
        cv2.rectangle(vis, (s.x, s.y), (s.x + s.w, s.y + s.h), color, 1)
    return vis
