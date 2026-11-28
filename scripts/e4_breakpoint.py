"""E4 — Kiểm tra điểm gãy: làm nặng C có kiểm soát và đối chiếu dự đoán.

Đối tượng: các biển ở tầng NHẸ của tập đánh giá mà CẢ baseline lẫn đề xuất đều
đọc đúng khi chưa can thiệp (để mọi thất bại sau đó chỉ do C gây ra).
Ánh sáng được thay đổi trên ảnh thật theo mô hình I' = clip(round(I·F + n)),
n ~ N(0, σ=2) mô phỏng nhiễu cảm biến; lượng tử 8 bit và bão hòa 255 được giữ.

Ký hiệu đo trên từng biển (từ khung ký tự tham chiếu, ảnh chưa can thiệp):
    I_ink = mức xám của mực, I_bg = mức xám của nền, K = I_bg / I_ink
    T_R   = ngưỡng Otsu trên R̂ của chính phương pháp đề xuất

Dự đoán (viết TRƯỚC khi chạy — xem docs/TUYEN_BO_THACH_THUC.md):
 A. Bóng đổ mép sắc, hệ số suy giảm a (nhỏ = nặng):
    - Baseline gãy khi a < 1/K  (nền trong bóng tối hơn mực ngoài bóng ⇒ Ω > 1).
    - Đề xuất gãy khi a < 3σ_eff / (I_bg − I_ink)  (tương phản trong bóng chìm
      xuống dưới sàn nhiễu; σ_eff² = σ² + 1/12 do lượng tử hóa).
 B. Đốm lóa, hệ số khuếch đại đỉnh g (lớn = nặng):
    - Baseline gãy khi g > K  (mực trong vùng lóa sáng hơn nền ngoài vùng lóa).
    - Đề xuất gãy khi g > T_R · 255 / I_ink  (nền vùng lóa bị bão hòa ở 255 nên
      L̂ bị chặn; R̂ của mực = g·I_ink/255 vượt ngưỡng toàn cục T_R).
 C. Dải bóng hẹp bề rộng w (a = 0.35):
    - Đề xuất gãy khi w < s (s = kích thước phần tử cấu trúc): phép đóng lấp
      dải tối hẹp hơn s như thể đó là nét chữ ⇒ L̂ không chứa dải ⇒ dải bị coi
      là mực. Khi w > s, dải nằm trong L̂ và được bù.

Đầu ra: results/E4/
"""
from __future__ import annotations

import cv2
import numpy as np
import pandas as pd

from _common import RESULTS, load_index
from _eval import METHODS, clf, plates
from _plot import COLORS, plt, save, show_grid
from bienso.binarize import NORM_H, binarize, odd, to_gray_norm
from bienso.illumination import apply_illumination, field_glare, field_hard_shadow, field_stripe
from bienso.pipeline import draw_result, run

OUT = RESULTS / "E4"
SIGMA = 2.0
N_PLATES = 60
COMPARE = ["baseline_otsu", "ablation_gauss", "proposed_v1", "proposed", "ref_sauvola"]

SCEN = {
    "A_bong_do": dict(levels=[1.0, 0.8, 0.6, 0.45, 0.35, 0.25, 0.18, 0.12, 0.08, 0.05, 0.03], worse="down",
                      xlabel="hệ số suy giảm trong bóng a (nhỏ = nặng)"),
    "B_loa_sang": dict(levels=[1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 8.0], worse="up",
                       xlabel="hệ số khuếch đại đỉnh của đốm lóa g (lớn = nặng)"),
    "C_dai_bong": dict(levels=[3, 6, 10, 14, 18, 22, 28, 36, 48, 64], worse="none",
                       xlabel="bề rộng dải bóng w (px, H=160), a = 0.35"),
}


def field_for(scen: str, level, shape):
    if scen == "A_bong_do":
        return field_hard_shadow(shape, attenuation=level, angle_deg=60, softness=1.0)
    if scen == "B_loa_sang":
        return field_glare(shape, gain=level)
    return field_stripe(shape, width=int(level), attenuation=0.35)


def plate_stats(pid: str) -> dict:
    p = plates()[pid]
    img = p.load()
    g = to_gray_norm(img)
    s = NORM_H / img.shape[0]
    inks, bgs, glare_ink = [], [], None
    H, W = g.shape
    gc = np.array([0.65 * W, 0.35 * H])
    best_d = 1e9
    for b in p.chars:
        x0, y0, x1, y1 = int(b.x * s), int(b.y * s), int((b.x + b.w) * s), int((b.y + b.h) * s)
        roi = g[max(y0, 0) : y1, max(x0, 0) : x1]
        if roi.size == 0:
            continue
        ink = float(np.percentile(roi, 15))
        pad = max(2, (y1 - y0) // 4)
        ring = g[max(y0 - pad, 0) : y1 + pad, max(x0 - pad, 0) : x1 + pad]
        inks.append(ink)
        bgs.append(float(np.percentile(ring, 90)))
        d = np.linalg.norm(np.array([(x0 + x1) / 2, (y0 + y1) / 2]) - gc)
        if d < best_d:
            best_d, glare_ink = d, ink
    I_ink, I_bg = float(np.median(inks)), float(np.median(bgs))
    br = binarize(g, METHODS["proposed"])
    r = br.steps["3_phan_xa_R"]
    T_R = cv2.threshold(r, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[0] / 255.0
    sig_eff = np.sqrt(SIGMA**2 + 1 / 12)
    return dict(
        id=pid, I_ink=I_ink, I_bg=I_bg, K=I_bg / max(I_ink, 1), T_R=T_R, glare_ink=glare_ink,
        pred_A_base=I_ink / I_bg,
        pred_A_prop=3 * sig_eff / max(I_bg - I_ink, 1),
        pred_B_base=I_bg / max(glare_ink, 1),
        pred_B_prop=T_R * 255 / max(glare_ink, 1),
        pred_C_prop=odd(METHODS["proposed"].close_k * NORM_H),
        # v1: công thức A, B không phụ thuộc s / làm mờ ⇒ dùng chung; C phụ thuộc s
        pred_A_v1=3 * sig_eff / max(I_bg - I_ink, 1),
        pred_B_v1=T_R * 255 / max(glare_ink, 1),
        pred_C_v1=odd(METHODS["proposed_v1"].close_k * NORM_H),
    )


def observed_breakpoint(levels, ok: list[bool], worse: str):
    """A, B: mức nặng đầu tiên mà biển đọc sai (levels xếp theo độ nặng tăng dần).
    C (dải bóng, ``worse='none'``): bề rộng nhỏ nhất mà từ đó trở lên biển luôn đọc
    đúng ("bề rộng phục hồi") — dự đoán: = s. NaN nếu không bao giờ phục hồi."""
    if worse == "none":
        rec = np.nan
        for lv, o in zip(reversed(levels), reversed(ok)):
            if not o:
                break
            rec = lv
        return rec
    for lv, o in zip(levels, ok):
        if not o:
            return lv
    return np.nan  # không gãy trong dải khảo sát


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    test = load_index("test")
    light = test[test.tier == "1_nhe"].sample(frac=1, random_state=0)
    chosen = []
    for r in light.itertuples():
        p = plates()[r.id]
        img = p.load()
        if all(run(img, METHODS[m], clf(), plate=p).exact == 1 for m in ("baseline_otsu", "proposed")):
            chosen.append(r.id)
        if len(chosen) >= N_PLATES:
            break
    print(f"{len(chosen)} biển tầng nhẹ được cả hai phương pháp đọc đúng ⇒ dùng làm nền thí nghiệm")
    stats = pd.DataFrame([plate_stats(i) for i in chosen])
    stats.to_csv(OUT / "e4_thong_so_bien.csv", index=False)

    rows = []
    for scen, cfg in SCEN.items():
        for pid in chosen:
            p = plates()[pid]
            img = p.load()
            g0 = to_gray_norm(img)
            for li, lv in enumerate(cfg["levels"]):
                g = apply_illumination(g0, field_for(scen, lv, g0.shape), noise_sigma=SIGMA, seed=li)
                for m in COMPARE:
                    res = run(img, METHODS[m], clf(), plate=p, gray_override=g)
                    rows.append(dict(scen=scen, id=pid, level=lv, method=m, exact=res.exact, char_acc=res.char_acc))
        print(f"xong kịch bản {scen}")
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "e4_chi_tiet.csv", index=False)

    # --- đường cong + dự đoán
    fig, axes = plt.subplots(1, 3, figsize=(15, 3.8))
    summary = []
    for ax, (scen, cfg) in zip(axes, SCEN.items()):
        d = df[df.scen == scen]
        for m in COMPARE:
            c = d[d.method == m].groupby("level").exact.mean()
            ax.plot(c.index, c.values, "o-", color=COLORS[m], label=m)
        key = scen[0]
        for who, col in (("base", COLORS["baseline_otsu"]), ("prop", COLORS["proposed"])):
            k = f"pred_{key}_{who}"
            if k in stats:
                v = float(stats[k].median())
                ax.axvline(v, color=col, ls="--", lw=1)
                ax.text(v, 0.03 if who == "base" else 0.13, f" dự đoán\n {v:.2f}", color=col, fontsize=7)
        if cfg["worse"] == "down":
            ax.set_xscale("log")
            ax.invert_xaxis()
        ax.set_xlabel(cfg["xlabel"], fontsize=8)
        ax.set_ylim(0, 1.02)
        ax.set_title(scen)
        ax.grid(alpha=0.3)
        # điểm gãy quan sát theo từng biển
        for m, who in (("baseline_otsu", "base"), ("proposed_v1", "v1"), ("proposed", "prop")):
            obs = []
            for pid, g in d[d.method == m].groupby("id"):
                g = g.set_index("level").reindex(cfg["levels"])
                obs.append(dict(id=pid, obs=observed_breakpoint(cfg["levels"], list(g.exact == 1), cfg["worse"])))
            obs = pd.DataFrame(obs).merge(stats, on="id")
            k = f"pred_{key}_{who}"
            row = dict(kich_ban=scen, phuong_phap=m,
                       gay_quan_sat_trung_vi=obs.obs.median(),
                       ty_le_khong_gay_hoac_khong_phuc_hoi=float(obs.obs.isna().mean()))
            if k in obs:
                row["gay_du_doan_trung_vi"] = float(obs[k].median())
                ok = obs.dropna(subset=["obs"])
                if len(ok) > 5 and ok[k].nunique() > 1:
                    row["spearman_du_doan_vs_quan_sat"] = ok[[k, "obs"]].corr(method="spearman").iloc[0, 1]
            summary.append(row)
    axes[0].set_ylabel("Tỷ lệ đọc đúng cả biển")
    axes[0].legend(fontsize=7)
    save(fig, OUT / "e4_duong_cong_gay.png")
    sm = pd.DataFrame(summary)
    sm.to_csv(OUT / "e4_doi_chieu_du_doan.csv", index=False)
    print("\nĐối chiếu điểm gãy dự đoán vs quan sát:")
    print(sm.round(3).to_string(index=False))

    # --- ảnh minh họa: một biển, mỗi kịch bản ở mức vừa và nặng
    pid = chosen[0]
    p = plates()[pid]
    img = p.load()
    g0 = to_gray_norm(img)
    grid, titles = [], []
    for scen, lv in [("A_bong_do", 0.25), ("A_bong_do", 0.05), ("B_loa_sang", 3.0), ("B_loa_sang", 6.0), ("C_dai_bong", 6), ("C_dai_bong", 36)]:
        g = apply_illumination(g0, field_for(scen, lv, g0.shape), noise_sigma=SIGMA, seed=1)
        row = [g]
        names = []
        for m in ("baseline_otsu", "proposed"):
            res = run(img, METHODS[m], clf(), plate=p, gray_override=g)
            row += [res.steps["5_nhi_phan"], draw_result(g, res)]
            names.append(f"{m}: {res.text}")
        grid.append(row)
        titles.append(f"{scen} = {lv}\n" + "\n".join(names))
    show_grid(grid, titles, ["Ảnh đã làm nặng", "Otsu: nhị phân", "Otsu: tách", "Đề xuất: nhị phân", "Đề xuất: tách"], OUT / "e4_minh_hoa.png")
    print(f"Đã lưu E4 vào {OUT}")


if __name__ == "__main__":
    main()
