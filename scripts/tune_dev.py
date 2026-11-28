"""Chọn tham số cho MỌI phương pháp trên TẬP PHÁT TRIỂN (không đụng tập đánh giá).

Mục tiêu: tỷ lệ đọc đúng toàn biển (exact), trung bình ĐỀU giữa 3 tầng (mỗi tầng
lấy tối đa 110 biển) ⇒ không thiên vị tầng nhẹ vốn đông hơn.
Các phương pháp tham chiếu (Sauvola, CLAHE) cũng được tinh chỉnh với cùng ngân
sách để so sánh công bằng.

Đầu ra: configs/params.json, results/tune_dev.csv
"""
from __future__ import annotations

import itertools
import json
import time

import pandas as pd

from _common import RESULTS, ROOT, load_index
from _eval import evaluate
from bienso.binarize import BinParams

GRID = {
    "proposed": dict(method=["proposed"], close_k=[0.06, 0.10, 0.15, 0.20, 0.30], r_thresh=[-1.0, 0.65, 0.8]),
    "ablation_gauss": dict(method=["gauss_div"], gauss_sigma=[0.04, 0.08, 0.15, 0.30], r_thresh=[-1.0, 0.8]),
    "ref_sauvola": dict(method=["sauvola"], sauvola_w=[0.15, 0.25, 0.40, 0.60], sauvola_k=[0.1, 0.2, 0.3]),
    "ref_clahe": dict(method=["clahe_otsu"], clahe_clip=[1.0, 2.0, 4.0], clahe_tiles=[2, 4, 8]),
}


def main():
    dev = load_index("dev")
    sub = pd.concat([g.sample(min(len(g), 110), random_state=0) for _, g in dev.groupby("tier")])
    print(f"Tập chọn tham số: {len(sub)} biển phát triển", sub.tier.value_counts().to_dict())
    rows, best = [], {}
    for name, grid in GRID.items():
        keys = list(grid)
        for vals in itertools.product(*grid.values()):
            kw = dict(zip(keys, vals))
            t0 = time.time()
            r = evaluate(sub, {name: BinParams(**kw)})
            score = r.groupby("tier").exact.mean().mean()
            row = dict(name=name, **kw, exact_tier_mean=score, char_acc=r.char_acc.mean())
            row.update({f"exact_{t}": v for t, v in r.groupby("tier").exact.mean().items()})
            rows.append(row)
            print(f"{name:15s} {kw} → exact(TB tầng)={score:.3f}  ({time.time() - t0:.0f}s)")
            if name not in best or score > best[name][0]:
                best[name] = (score, {k: v for k, v in kw.items() if k != "method"})
    RESULTS.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(RESULTS / "tune_dev.csv", index=False)
    cfg = {k: v[1] for k, v in best.items()}
    (ROOT / "configs").mkdir(exist_ok=True)
    (ROOT / "configs" / "params.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    print("Tham số chọn:", json.dumps(cfg, indent=2))


if __name__ == "__main__":
    main()
