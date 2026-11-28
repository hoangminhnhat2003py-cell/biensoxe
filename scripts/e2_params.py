"""E2 — Khảo sát tham số + ảnh trung gian của pipeline.

Tham số chính của phương pháp đề xuất: kích thước phần tử cấu trúc s của phép
đóng (close_k = s / H). Dự đoán LÝ THUYẾT (viết trước khi chạy):
  * s < bề rộng nét chữ w ⇒ phép đóng KHÔNG xóa hết nét ⇒ L̂ chứa chữ ⇒ R̂ = I/L̂
    làm chữ "biến mất" ⇒ độ chính xác sụp.
  * s đủ lớn hơn w ⇒ ổn định; s quá lớn ⇒ L̂ quá trơn, không theo kịp biến thiên
    của L ⇒ giảm dần ở tầng nặng.
  ⇒ Ngưỡng dưới dự đoán: s ≈ w (đo w từ dữ liệu phát triển bằng biến đổi khoảng cách).

Khảo sát thêm (ít nhất 3 giá trị mỗi kỹ thuật):
  * ngưỡng trên R̂ (Otsu vs cố định)
  * cửa sổ Sauvola (phương pháp tham chiếu)

Chạy trên TẬP PHÁT TRIỂN (cùng tập dùng để chọn tham số) — tập đánh giá không bị
dùng để chọn bất kỳ tham số nào.
Đầu ra: results/E2/
"""
from __future__ import annotations

from dataclasses import replace

import cv2
import numpy as np
import pandas as pd
from skimage.morphology import skeletonize

from _common import RESULTS, load_index
from _eval import METHODS, clf, evaluate, plates
from _plot import plt, save, show_grid
from bienso.binarize import NORM_H, odd, to_gray_norm
from bienso.pipeline import draw_result, run

OUT = RESULTS / "E2"
CLOSE_K = [0.02, 0.04, 0.06, 0.10, 0.15, 0.20, 0.30, 0.45]


def stroke_width_px(df: pd.DataFrame, n=150) -> np.ndarray:
    """Bề rộng nét chữ (pixel, ở chiều cao chuẩn NORM_H) = 2 × khoảng cách tới biên
    đo trên khung xương của ký tự (nhị phân hóa cục bộ trong khung ký tự tham chiếu)."""
    ws = []
    for pid in df.id.sample(min(n, len(df)), random_state=0):
        p = plates()[pid]
        img = p.load()
        g = to_gray_norm(img)
        s = NORM_H / img.shape[0]
        for b in p.chars:
            x0, y0 = max(0, int(b.x * s)), max(0, int(b.y * s))
            roi = g[y0 : int((b.y + b.h) * s), x0 : int((b.x + b.w) * s)]
            if roi.size < 50:
                continue
            _, bw = cv2.threshold(roi, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
            dt = cv2.distanceTransform(bw, cv2.DIST_L2, 3)
            sk = skeletonize(bw > 0)
            if sk.sum() > 0:
                ws.append(2 * float(np.median(dt[sk])))
    return np.array(ws)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    dev = load_index("dev")
    sub = pd.concat([g.sample(min(len(g), 110), random_state=0) for _, g in dev.groupby("tier")])

    # --- bề rộng nét ⇒ dự đoán ngưỡng dưới của s
    ws = stroke_width_px(dev)
    w50, w95 = np.percentile(ws, [50, 95])
    print(f"Bề rộng nét chữ (px @H={NORM_H}): trung vị {w50:.1f}, p95 {w95:.1f}")
    print(f"⇒ Dự đoán: cần s > {w95:.1f}px ⇔ close_k > {w95 / NORM_H:.3f}")

    base = METHODS["proposed"]
    rows = []
    for k in CLOSE_K:
        r = evaluate(sub, {"proposed": replace(base, close_k=k)})
        row = dict(close_k=k, s_px=odd(k * NORM_H), exact=r.exact.mean(), char_acc=r.char_acc.mean())
        row.update({f"exact_{t}": v for t, v in r.groupby("tier").exact.mean().items()})
        rows.append(row)
        print(row)
    sweep = pd.DataFrame(rows)
    sweep.to_csv(OUT / "e2_close_k.csv", index=False)

    # ngưỡng trên R̂
    rows = []
    for t in [-1.0, 0.5, 0.65, 0.8, 0.9]:
        r = evaluate(sub, {"proposed": replace(base, r_thresh=t)})
        rows.append(dict(r_thresh="Otsu" if t < 0 else t, exact=r.exact.mean(), char_acc=r.char_acc.mean(),
                         **{f"exact_{k}": v for k, v in r.groupby("tier").exact.mean().items()}))
    pd.DataFrame(rows).to_csv(OUT / "e2_r_thresh.csv", index=False)
    print(pd.DataFrame(rows).round(3).to_string(index=False))

    # Sauvola (tham chiếu)
    rows = []
    for w in [0.10, 0.25, 0.40, 0.60]:
        r = evaluate(sub, {"ref_sauvola": replace(METHODS["ref_sauvola"], sauvola_w=w)})
        rows.append(dict(sauvola_w=w, exact=r.exact.mean(), char_acc=r.char_acc.mean(),
                         **{f"exact_{k}": v for k, v in r.groupby("tier").exact.mean().items()}))
    pd.DataFrame(rows).to_csv(OUT / "e2_sauvola_w.csv", index=False)

    # --- biểu đồ khảo sát s
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    for t, c in zip(["1_nhe", "2_trung_binh", "3_nang"], ["#9ecae1", "#4292c6", "#08306b"]):
        ax.plot(sweep.s_px, sweep[f"exact_{t}"], "o-", color=c, label=f"tầng {t}")
    ax.axvspan(0, w95, color="#c0392b", alpha=0.12)
    ax.axvline(w95, color="#c0392b", ls="--", lw=1)
    ax.text(w95 + 0.5, 0.05, f"dự đoán: s > bề rộng nét\n(p95 = {w95:.1f}px)", color="#c0392b", fontsize=8)
    chosen = odd(base.close_k * NORM_H)
    ax.axvline(chosen, color="k", ls=":", lw=1)
    ax.text(chosen + 0.5, 0.9, f"chọn s={chosen}px", fontsize=8)
    ax.set_xlabel(f"Kích thước phần tử cấu trúc s (px, H={NORM_H})")
    ax.set_ylabel("Tỷ lệ đọc đúng cả biển (tập phát triển)")
    ax.set_ylim(0, 1)
    ax.legend(fontsize=8)
    save(fig, OUT / "e2_khao_sat_s.png")

    # --- ảnh trực quan: một biển mỗi tầng × các giá trị s
    picks = [sub[sub.tier == t].sort_values("U").iloc[-1].id for t in ["1_nhe", "2_trung_binh", "3_nang"]]
    grid, titles = [], []
    for pid in picks:
        p = plates()[pid]
        for k in [0.04, base.close_k, 0.45]:
            out = run(p.load(), replace(base, close_k=k), clf(), plate=p)
            grid.append([out.gray, out.steps["2_nen_L"], out.steps["3_phan_xa_R"], out.steps["5_nhi_phan"], draw_result(out.gray, out)])
            titles.append(f"{p.text}\ns={odd(k * NORM_H)}px → {out.text}")
    show_grid(grid, titles, ["Xám I", "Nền L̂ (đóng)", "R̂ = I/L̂", "Nhị phân", "Tách ký tự"], OUT / "e2_anh_theo_s.png")

    fig_intermediate(picks[-1])
    print(f"Đã lưu E2 vào {OUT}")


def fig_intermediate(pid: str) -> None:
    """Ảnh trung gian từng bước, cột thẳng hàng theo ý nghĩa: baseline vs biến thể vs đề xuất."""
    p = plates()[pid]
    grid, titles = [], []
    for name in ["baseline_otsu", "ablation_gauss", "proposed", "ref_sauvola"]:
        out = run(p.load(), METHODS[name], clf(), plate=p)
        st = out.steps
        L = st.get("2_nen_L", st.get("2_nguong_cuc_bo"))
        grid.append([st["1_xam"], L, st.get("3_phan_xa_R"), st["5_nhi_phan"], draw_result(out.gray, out)])
        titles.append(f"{name}\n→ {out.text}")
    cols = ["Ảnh xám I", "Nền L̂ (hoặc mặt ngưỡng cục bộ)", "Đã bù sáng R̂ = I/L̂", "Nhị phân (trắng = mực)", "Ký tự tách được"]
    show_grid(grid, titles, cols, OUT / "e2_anh_trung_gian.png")


if __name__ == "__main__":
    import sys

    if "--chi-hinh" in sys.argv:  # chỉ vẽ lại hình trung gian (biển nặng nhất của tập con phát triển)
        dev = load_index("dev")
        sub = pd.concat([g.sample(min(len(g), 110), random_state=0) for _, g in dev.groupby("tier")])
        fig_intermediate(sub[sub.tier == "3_nang"].sort_values("U").iloc[-1].id)
    else:
        main()
