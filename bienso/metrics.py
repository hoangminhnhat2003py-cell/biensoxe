"""Thước đo định lượng."""
from __future__ import annotations

import numpy as np


def levenshtein(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def char_accuracy(pred1: str, pred2: str, gt1: str, gt2: str) -> float:
    """1 − (khoảng cách sửa ký tự từng dòng) / (số ký tự tham chiếu), chặn dưới ở 0."""
    n = len(gt1) + len(gt2)
    if n == 0:
        return float(not pred1 and not pred2)
    e = levenshtein(pred1, gt1) + levenshtein(pred2, gt2)
    return max(0.0, 1.0 - e / n)


def iou(a, b) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix = max(0, min(ax + aw, bx + bw) - max(ax, bx))
    iy = max(0, min(ay + ah, by + bh) - max(ay, by))
    inter = ix * iy
    u = aw * ah + bw * bh - inter
    return inter / u if u > 0 else 0.0


def seg_recall_precision(pred_boxes, gt_boxes, thr: float = 0.5) -> tuple[float, float]:
    """Recall/precision của bước tách ký tự: ghép tham lam theo IoU ≥ thr."""
    if not gt_boxes:
        return float("nan"), float("nan")
    used = set()
    tp = 0
    for g in gt_boxes:
        best, bj = 0.0, -1
        for j, p in enumerate(pred_boxes):
            if j in used:
                continue
            v = iou(g, p)
            if v > best:
                best, bj = v, j
        if best >= thr:
            used.add(bj)
            tp += 1
    rec = tp / len(gt_boxes)
    prec = tp / len(pred_boxes) if pred_boxes else 0.0
    return rec, prec


def summarize(values) -> str:
    v = np.asarray(values, float)
    return f"{v.mean():.3f} ± {v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else 0:.3f}"
