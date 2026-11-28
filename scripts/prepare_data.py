"""Lập chỉ mục dữ liệu: đo cường độ C, phân tầng, chia tập phát triển / đánh giá.

Đầu ra: data/index.csv (tệp mô tả phân tầng tập đánh giá — yêu cầu của đề).

Quy tắc chia tập:
  * Bộ công khai: chia 50/50 theo NỘI DUNG BIỂN SỐ (mọi ảnh của cùng một biển
    nằm cùng một tập) ⇒ không rò rỉ ảnh gần trùng giữa phát triển và đánh giá.
    Phân tầng có cân bằng theo tầng, seed cố định.
  * Ảnh tự chụp (data/own): mặc định toàn bộ là tập đánh giá, trừ khi cột
    ``split`` trong labels.csv ghi ``dev``.
"""
from __future__ import annotations

import csv

import cv2
import numpy as np
import pandas as pd

from _common import INDEX, OWN_DIR, load_all_plates, tier_of
from bienso.illumination import measure_c

SEED = 2026


def main():
    plates = load_all_plates()
    own_split = {}
    if (OWN_DIR / "labels.csv").exists():
        with open(OWN_DIR / "labels.csv", encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                own_split[r["file"].rsplit(".", 1)[0]] = (r.get("split") or "test").strip() or "test"

    rows = []
    for pid, p in plates.items():
        g = cv2.cvtColor(p.load(), cv2.COLOR_BGR2GRAY)
        m = measure_c(g, p.chars or None)
        rows.append(
            dict(
                id=pid,
                source=pid.split("/")[0],
                path=str(p.path),
                line1=p.line1,
                line2=p.line2,
                U=round(m.U, 4),
                K=round(m.K, 4),
                omega=round(m.omega, 4),
                sat=round(m.sat, 5),
                dark=round(m.dark, 1),
                tier=tier_of(m.U),
            )
        )
    df = pd.DataFrame(rows)

    # --- chia tập cho bộ công khai: theo biển số, cân bằng theo tầng
    rng = np.random.default_rng(SEED)
    df["split"] = ""
    ext = df[df.source == "ext"].copy()
    ext["plate_key"] = ext.line1 + "-" + ext.line2
    # tầng của một biển = tầng nặng nhất trong các ảnh của biển đó
    key_tier = ext.groupby("plate_key").tier.max()
    for t in sorted(key_tier.unique()):
        keys = key_tier[key_tier == t].index.to_numpy()
        rng.shuffle(keys)
        half = len(keys) // 2
        dev_keys = set(keys[:half])
        sel = ext.plate_key.isin(keys)
        df.loc[ext.index[sel], "split"] = np.where(ext.loc[sel, "plate_key"].isin(dev_keys), "dev", "test")
    own = df.source == "own"
    df.loc[own, "split"] = [own_split.get(i.split("/", 1)[1], "test") for i in df.loc[own, "id"]]

    INDEX.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(INDEX, index=False)
    print(f"Đã ghi {INDEX} — {len(df)} biển")
    print(pd.crosstab([df.source, df.split], df.tier, margins=True))


if __name__ == "__main__":
    main()
