"""E3 — Loại bỏ thành phần (ablation) + so sánh định lượng theo tầng.

Thành phần được cho là xử lý C: ƯỚC LƯỢNG NỀN BẰNG PHÉP ĐÓNG + CHIA I/L̂.
  * proposed              — đầy đủ
  * baseline_otsu         — gỡ bỏ thành phần đó (giữ nguyên mọi bước còn lại:
                             cùng ngưỡng Otsu, cùng tách ký tự, cùng bộ phân loại)
  * ablation_gauss        — THAY phép đóng bằng lọc Gauss (kiểm tra vai trò của
                             tính phi tuyến MAX/MIN trong cơ chế)
  * proposed_no_format    — đề xuất nhưng bỏ ràng buộc định dạng biển (thành phần
                             dùng chung, để biết đóng góp của nó)
  * ref_sauvola, ref_clahe — phương pháp tham chiếu từ tài liệu

Chạy trên TẬP ĐÁNH GIÁ. Đầu ra: results/E3/
"""
from __future__ import annotations

import pandas as pd

from _common import RESULTS, TIER_VI, load_index
from _eval import METHODS, by_tier, ci95, evaluate_parallel
from _plot import COLORS, plt, save
from bienso.pipeline import LABELS_VI

OUT = RESULTS / "E3"
ORDER = ["baseline_otsu", "ablation_gauss", "ref_clahe", "ref_sauvola", "proposed_v1", "proposed", "closing_sauvola", "proposed_no_format"]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    test = load_index("test")
    res = evaluate_parallel(test, METHODS)
    nf = evaluate_parallel(test, {"proposed": METHODS["proposed"]}, use_format=False)
    nf["method"] = "proposed_no_format"
    res = pd.concat([res, nf], ignore_index=True)
    res.to_csv(OUT / "e3_per_plate.csv", index=False)

    n = res[res.method == "proposed"].tier.value_counts().sort_index()
    print("Số ảnh mỗi tầng (tập đánh giá):", {TIER_VI[k]: v for k, v in n.items()})
    for metric in ["exact", "char_acc", "seg_recall"]:
        t = by_tier(res, metric).reindex(ORDER)
        t.to_csv(OUT / f"e3_{metric}.csv")
        print(f"\n{metric} theo tầng:")
        print(t.round(3).to_string())

    # khoảng tin cậy 95%
    ci = res.groupby(["method", "tier"]).exact.agg(["mean", ci95]).unstack()
    ci.to_csv(OUT / "e3_exact_ci95.csv")

    # cặp so sánh trên cùng biển: đề xuất vs baseline (kiểm định dấu McNemar)
    from scipy.stats import binomtest

    piv = res.pivot_table(index=["id", "tier"], columns="method", values="exact").reset_index()
    rows = []
    for t, g in piv.groupby("tier"):
        b = int(((g.proposed == 1) & (g.baseline_otsu == 0)).sum())
        c = int(((g.proposed == 0) & (g.baseline_otsu == 1)).sum())
        pv = binomtest(b, b + c, 0.5).pvalue if b + c > 0 else 1.0
        rows.append(dict(tang=TIER_VI[t], de_xuat_dung_baseline_sai=b, baseline_dung_de_xuat_sai=c, p_McNemar=pv))
    mc = pd.DataFrame(rows)
    mc.to_csv(OUT / "e3_mcnemar.csv", index=False)
    print("\nMcNemar (đề xuất vs baseline, cùng biển):")
    print(mc.to_string(index=False))

    # biểu đồ
    tiers = ["1_nhe", "2_trung_binh", "3_nang"]
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    for name in ORDER:
        sub = res[res.method == name].groupby("tier")
        lab = LABELS_VI.get(name, "Đề xuất, bỏ ràng buộc định dạng")
        ls = "-" if name in ("baseline_otsu", "proposed") else "--"
        ax[0].plot(range(3), [sub.exact.mean()[t] for t in tiers], "o" + ls, color=COLORS[name], label=lab)
        ax[1].plot(range(3), [sub.char_acc.mean()[t] for t in tiers], "o" + ls, color=COLORS[name])
    for a, ttl in zip(ax, ["Tỷ lệ đọc đúng cả biển", "Độ chính xác ký tự"]):
        a.set_xticks(range(3), [TIER_VI[t] for t in tiers], fontsize=8)
        a.set_title(ttl)
        a.set_ylim(0, 1.02)
        a.grid(alpha=0.3)
    ax[0].legend(fontsize=7, loc="lower left")
    save(fig, OUT / "e3_theo_tang.png")
    print(f"\nĐã lưu E3 vào {OUT}")


if __name__ == "__main__":
    main()
