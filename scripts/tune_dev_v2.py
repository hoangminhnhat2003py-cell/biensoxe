"""Chọn tham số phiên bản 2 trên TẬP PHÁT TRIỂN: có / không làm mờ sau phép đóng.

Bối cảnh: E4 (dải bóng, bóng mép sắc) cho thấy bước làm mờ Gauss sau phép đóng
(phiên bản 1) phá tính chất giữ mép ⇒ chẩn đoán. Trước khi đổi phương pháp, kiểm
tra trên tập phát triển rằng bỏ bước này không làm giảm độ chính xác trên ảnh thật.
Cùng mục tiêu và tập con như tune_dev.py. Đầu ra: results/tune_dev_v2.csv
"""
from __future__ import annotations

import pandas as pd

from _common import RESULTS, load_index
from _eval import evaluate
from bienso.binarize import BinParams


def main():
    dev = load_index("dev")
    sub = pd.concat([g.sample(min(len(g), 110), random_state=0) for _, g in dev.groupby("tier")])
    rows = []
    for blur in [1 / 6, 1 / 12, 0.0]:
        for k in [0.10, 0.15, 0.20, 0.25]:
            r = evaluate(sub, {"p": BinParams(method="proposed", close_k=k, close_blur=blur)})
            row = dict(close_blur=round(blur, 4), close_k=k, exact_tier_mean=r.groupby("tier").exact.mean().mean(),
                       char_acc=r.char_acc.mean())
            row.update({f"exact_{t}": v for t, v in r.groupby("tier").exact.mean().items()})
            rows.append(row)
            print(row)
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "tune_dev_v2.csv", index=False)
    best0 = df[df.close_blur == 0].sort_values("exact_tier_mean").iloc[-1]
    print("\nTốt nhất khi KHÔNG làm mờ:", best0.to_dict())
    print("Tốt nhất tổng thể:", df.sort_values("exact_tier_mean").iloc[-1].to_dict())


if __name__ == "__main__":
    main()
