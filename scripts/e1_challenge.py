"""E1 — Chứng cứ thách thức.

1. Chạy BASELINE (Otsu toàn cục) trên tập đánh giá đã phân tầng theo U;
   báo cáo chỉ số theo từng tầng (kèm số ảnh, khoảng tin cậy 95%).
2. Kiểm tra dự đoán lý thuyết: baseline phải thất bại khi Ω = max(mực)/min(nền) ≥ 1
   (không tồn tại ngưỡng toàn cục) — tỷ lệ lỗi theo các khoảng Ω.
3. Lập luận nguyên nhân là C chứ không phải yếu tố khác: so sánh các chiều khó
   KHÁC giữa các tầng — độ nét (phương sai Laplacian), độ nghiêng biển, cỡ ký tự.
4. Lưu ≥ 3 ảnh thất bại tiêu biểu ở tầng nặng (ảnh xám, ảnh nhị phân Otsu,
   bản đồ mức nền theo ô).

Đầu ra: results/E1/
"""
from __future__ import annotations

import cv2
import numpy as np
import pandas as pd

from _common import RESULTS, TIER_VI, load_index
from _eval import METHODS, ci95, clf, evaluate, plates
from _plot import plt, save, show_grid
from bienso.binarize import NORM_H, to_gray_norm
from bienso.pipeline import draw_result, run

OUT = RESULTS / "E1"


def other_factors(pid: str) -> dict:
    p = plates()[pid]
    img = p.load()
    g = to_gray_norm(img)
    s = NORM_H / img.shape[0]
    top = [b for b in p.chars if b.line == 0]
    xs = np.array([b.cx * s for b in top])
    ys = np.array([b.cy * s for b in top])
    tilt = float(np.degrees(np.arctan(np.polyfit(xs, ys, 1)[0]))) if len(top) >= 2 else 0.0
    x0 = int(min(b.x for b in p.chars) * s)
    x1 = int(max(b.x + b.w for b in p.chars) * s)
    y0 = int(min(b.y for b in p.chars) * s)
    y1 = int(max(b.y + b.h for b in p.chars) * s)
    roi = g[y0:y1, x0:x1]
    # độ nét chuẩn hóa theo độ tương phản (để không lẫn với độ sáng)
    lap = cv2.Laplacian(roi.astype(np.float32), cv2.CV_32F)
    sharp = float(lap.var() / max(roi.astype(np.float32).var(), 1.0))
    char_h = float(np.median([b.h * s for b in p.chars]))
    return dict(tilt_abs=abs(tilt), sharpness=sharp, char_h=char_h)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    test = load_index("test")
    res = evaluate(test, {"baseline_otsu": METHODS["baseline_otsu"]})
    res.to_csv(OUT / "e1_per_plate.csv", index=False)

    # 1. bảng theo tầng
    rows = []
    for t, g in res.groupby("tier"):
        rows.append(
            dict(
                tang=TIER_VI[t], so_anh=len(g),
                exact=g.exact.mean(), exact_ci95=ci95(g.exact),
                char_acc=g.char_acc.mean(), char_acc_ci95=ci95(g.char_acc),
                seg_recall=g.seg_recall.mean(),
                U_trung_vi=g.U.median(),
            )
        )
    tab = pd.DataFrame(rows)
    tab.to_csv(OUT / "e1_baseline_theo_tang.csv", index=False)
    print("E1 — Baseline theo tầng (tập đánh giá):")
    print(tab.round(3).to_string(index=False))

    # 2. kiểm tra dự đoán Ω ≥ 1
    bins = [0, 0.6, 0.8, 1.0, 1.2, 10]
    res["omega_bin"] = pd.cut(res.omega, bins)
    om = res.groupby("omega_bin", observed=True).agg(so_anh=("exact", "size"), exact=("exact", "mean"), char_acc=("char_acc", "mean"))
    om.to_csv(OUT / "e1_theo_omega.csv")
    print("\nBaseline theo Ω (dự đoán: sụp khi Ω ≥ 1):")
    print(om.round(3).to_string())

    # đường cong exact theo U
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    ub = pd.qcut(res.U, 8)
    cu = res.groupby(ub, observed=True).agg(U=("U", "median"), exact=("exact", "mean"), char_acc=("char_acc", "mean"))
    ax[0].plot(cu.U, cu.exact, "o-", color="#c0392b", label="đọc đúng cả biển")
    ax[0].plot(cu.U, cu.char_acc, "s--", color="#c0392b", alpha=0.6, label="độ chính xác ký tự")
    for x in (1.15, 1.40):
        ax[0].axvline(x, color="gray", ls=":", lw=1)
    ax[0].set_xlabel("U = tỷ số chiếu sáng nền max/min")
    ax[0].set_ylabel("Chỉ số")
    ax[0].set_title("Baseline Otsu theo cường độ C")
    ax[0].legend(fontsize=8)
    ax[0].set_ylim(0, 1.02)
    co = res.groupby("omega_bin", observed=True).agg(exact=("exact", "mean"))
    ax[1].bar(range(len(co)), co.exact, color="#c0392b")
    ax[1].set_xticks(range(len(co)), [str(i) for i in co.index], fontsize=8)
    ax[1].axvline(2.5, color="k", ls="--", lw=1)
    ax[1].text(2.55, 0.9, "Ω = 1\n(dự đoán gãy)", fontsize=8)
    ax[1].set_xlabel("Ω = max(mực) / min(nền)")
    ax[1].set_title("Tỷ lệ đọc đúng theo Ω")
    ax[1].set_ylim(0, 1.02)
    save(fig, OUT / "e1_duong_cong.png")

    # 3. các chiều khó khác giữa các tầng
    fac = pd.DataFrame([dict(id=i, **other_factors(i)) for i in test.id]).merge(test[["id", "tier"]])
    ft = fac.groupby("tier")[["tilt_abs", "sharpness", "char_h"]].median()
    ft.index = [TIER_VI[t] for t in ft.index]
    ft.to_csv(OUT / "e1_chieu_kho_khac.csv")
    print("\nCác chiều khó KHÁC theo tầng (trung vị) — cần gần như không đổi:")
    print(ft.round(3).to_string())
    # mức độ dự báo của từng yếu tố với lỗi baseline (tương quan hạng Spearman)
    m = res.merge(fac, on="id")
    corr = {k: m[[k, "char_acc"]].corr(method="spearman").iloc[0, 1] for k in ["U", "omega", "tilt_abs", "sharpness", "char_h"]}
    pd.Series(corr, name="spearman_voi_char_acc").to_csv(OUT / "e1_tuong_quan.csv")
    print("\nTương quan Spearman giữa từng yếu tố và độ chính xác ký tự của baseline:")
    print({k: round(v, 3) for k, v in corr.items()})

    # 4. ảnh thất bại tiêu biểu: tầng nặng, baseline sai nặng nhất, U cao nhất
    fails = res[(res.tier == "3_nang") & (res.exact == 0)].sort_values(["char_acc", "U"], ascending=[True, False]).head(4)
    grid, titles = [], []
    for r in fails.itertuples():
        p = plates()[r.id]
        out = run(p.load(), METHODS["baseline_otsu"], clf(), plate=p)
        g = out.gray
        # bản đồ mức nền theo ô 4×4 (phân vị 90) — trực quan hóa L
        h, w = g.shape
        cells = np.zeros((4, 4))
        for i in range(4):
            for j in range(4):
                cells[i, j] = np.percentile(g[i * h // 4 : (i + 1) * h // 4, j * w // 4 : (j + 1) * w // 4], 90)
        lmap = cv2.resize(cells.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
        grid.append([p.load(), lmap, out.steps["5_nhi_phan"], draw_result(g, out)])
        titles.append(f"U={r.U:.2f} Ω={r.omega:.2f}\nGT {r.gt}\nOtsu {r.pred}")
    show_grid(grid, titles, ["Ảnh gốc", "Mức nền theo ô (≈L)", "Nhị phân Otsu", "Tách ký tự"], OUT / "e1_anh_that_bai.png")
    print(f"\nĐã lưu kết quả E1 vào {OUT}")


if __name__ == "__main__":
    main()
