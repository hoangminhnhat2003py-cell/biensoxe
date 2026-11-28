"""E5: đánh giá cặp trên ảnh thật với tối/mờ giả lập và nhiều seed nhiễu.

Bootstrap theo biển: không coi các seed là ảnh độc lập. Cấu hình khóa trên dev.
"""
from __future__ import annotations
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
import time
import cv2
import numpy as np
import pandas as pd
from _common import MODEL, ROOT, RESULTS, load_index
from _eval import METHODS, clf, plates
from _plot import plt, save, show_grid
from _conditions import CONDITIONS, LABELS, STOCHASTIC, degrade
from bienso.binarize import to_gray_norm
from bienso.metrics import char_accuracy
from bienso.pipeline import draw_result, run
from bienso.recognize import CharClassifier
from bienso.robust import collect_hypotheses, select_hypotheses

OUT = RESULTS / "E5"
_ROBUST = None
_PROFILE = None


def init_worker():
    cv2.setNumThreads(1)


def evaluate_plate(task):
    global _ROBUST, _PROFILE
    if _ROBUST is None:
        _ROBUST = CharClassifier.load(MODEL.with_name("char_svm_robust.pkl"))
        _PROFILE = json.loads((ROOT / "configs" / "robust.json").read_text(encoding="utf-8"))["profile"]
    pid, tier, repeats = task
    p = plates()[pid]
    img = p.load()
    gray = to_gray_norm(img)
    rows = []
    for cond in CONDITIONS:
        for rep in range(repeats if cond in STOCHASTIC else 1):
            g = degrade(gray, cond, pid, rep)
            predictions = []
            for m in ("baseline_otsu", "proposed", "ref_sauvola", "closing_sauvola"):
                start = time.perf_counter()
                r = run(img, METHODS[m], clf(), plate=p, gray_override=g)
                predictions.append((m, r.line1, r.line2, time.perf_counter()-start))
            start = time.perf_counter()
            r = run(img, METHODS["proposed"], _ROBUST, plate=p, gray_override=g)
            predictions.append(("proposed_augmented", r.line1, r.line2, time.perf_counter()-start))
            start = time.perf_counter()
            hs, _ = collect_hypotheses(g, _ROBUST, METHODS)
            elapsed = time.perf_counter()-start
            for method, profile in (("robust_legacy", "legacy"), ("robust", _PROFILE)):
                a, b, *_ = select_hypotheses(hs, profile)
                predictions.append((method, a, b, elapsed))
            for m, a, b, seconds in predictions:
                rows.append(dict(cond=cond, id=pid, tier=tier, repeat=rep, method=m,
                                 gt=p.text, pred=f"{a}-{b}", exact=float(a == p.line1 and b == p.line2),
                                 char_acc=char_accuracy(a, b, p.line1, p.line2), seconds=seconds))
    return rows


def bootstrap(values, groups=None, seed=2026):
    x = np.asarray(values, float)
    rng = np.random.default_rng(seed)
    # Mọi ảnh của cùng biển và mọi seed nhiễu đi cùng một cụm bootstrap.
    codes, unique = pd.factorize(groups if groups is not None else np.arange(len(x)))
    sums = np.bincount(codes, weights=x)
    counts = np.bincount(codes)
    sample = rng.integers(len(unique), size=(2000, len(unique)))
    means = sums[sample].sum(axis=1) / counts[sample].sum(axis=1)
    return np.quantile(means, [.025, .975])


def summarize(df):
    per_plate = df.groupby(["cond", "tier", "method", "id", "gt"])[["exact", "char_acc"]].mean().reset_index()
    summary = []
    all_tiers = pd.concat([per_plate, per_plate.assign(tier="all")])
    for (cond, tier, method), g in all_tiers.groupby(["cond", "tier", "method"]):
        lo, hi = bootstrap(g.exact, g["gt"])
        summary.append(dict(cond=cond, tier=tier, method=method, n_images=len(g), n_plate_groups=g["gt"].nunique(),
                            exact=g.exact.mean(), exact_ci_low=lo, exact_ci_high=hi,
                            char_acc=g.char_acc.mean()))
    sm = pd.DataFrame(summary)
    sm.to_csv(OUT / "e5_by_tier_ci95.csv", index=False)
    sm[sm.tier != "all"].groupby(["cond", "method"])[["exact", "char_acc"]].mean().to_csv(OUT / "e5_macro_tiers.csv")
    for metric in ("exact", "char_acc"):
        table = sm[sm.tier == "all"].pivot(index="cond", columns="method", values=metric).reindex(CONDITIONS)
        table.to_csv(OUT / f"e5_{metric}.csv")
        print(f"\n{metric}\n{table.round(3).to_string()}", flush=True)
    paired = []
    for cond, group in all_tiers[all_tiers.tier == "all"].groupby("cond"):
        piv = group.pivot(index="id", columns="method", values="exact")
        for other in ("baseline_otsu", "proposed", "ref_sauvola", "closing_sauvola", "robust_legacy"):
            delta = piv.robust - piv[other]
            plate_groups = group.drop_duplicates("id").set_index("id")["gt"].reindex(delta.index)
            lo, hi = bootstrap(delta, plate_groups)
            paired.append(dict(cond=cond, reference=other, delta_exact=delta.mean(),
                               delta_ci_low=lo, delta_ci_high=hi, n_plates=len(delta)))
    pd.DataFrame(paired).to_csv(OUT / "e5_paired_differences.csv", index=False)
    table = sm[sm.tier == "all"].pivot(index="cond", columns="method", values="exact").reindex(CONDITIONS)
    fig, ax = plt.subplots(figsize=(12, 5))
    for m in ("baseline_otsu", "proposed", "ref_sauvola", "closing_sauvola", "robust"):
        ax.plot(range(len(CONDITIONS)), table[m], "o-", label=m)
    ax.set_xticks(range(len(CONDITIONS)), LABELS, rotation=30, ha="right", fontsize=8)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Tỷ lệ đọc đúng toàn biển")
    ax.grid(alpha=.3)
    ax.legend(fontsize=8)
    save(fig, OUT / "e5_dieu_kien_kho.png")


def examples(df):
    selected = []
    for cond in ("dark_015", "gauss_25", "motion_09", "dark_blur"):
        d = df[(df.cond == cond) & (df.repeat == 0)]
        piv = d.pivot(index="id", columns="method", values="exact")
        for kind, group in (("cai_thien", piv[(piv.robust == 1) & (piv.proposed == 0)]),
                            ("that_bai", piv[piv.robust == 0])):
            if not group.empty:
                selected.append((cond, group.index[0], kind))
    imgs, titles = [], []
    for cond, pid, kind in selected:
        p = plates()[pid]
        img = p.load()
        g0 = to_gray_norm(img)
        g = degrade(g0, cond, pid)
        r = run(img, METHODS["proposed"], clf(), plate=p, gray_override=g)
        pred = df[(df.cond == cond) & (df.id == pid) & (df.method == "robust") & (df.repeat == 0)].iloc[0].pred
        imgs.append([g0, g, r.steps["5_nhi_phan"], draw_result(g, r)])
        titles.append(f"{cond}: {kind}\nGT {p.text}\nCore {r.text}\nRobust {pred}")
    if imgs:
        show_grid(imgs, titles, ["Gốc", "Suy giảm", "Nhị phân lõi", "Tách ký tự lõi"], OUT / "e5_examples.png", cell=1.8)


def validate_results(df, manifest, repeats):
    methods = {"baseline_otsu", "proposed", "ref_sauvola", "closing_sauvola",
               "proposed_augmented", "robust_legacy", "robust"}
    keys = ["id", "cond", "repeat", "method"]
    if df.duplicated(keys).any():
        raise ValueError("Duplicate prediction rows")
    expected = {(pid, cond, rep, method) for pid in manifest.id for cond in CONDITIONS
                for rep in range(repeats if cond in STOCHASTIC else 1) for method in methods}
    actual = set(df[keys].itertuples(index=False, name=None))
    if actual != expected:
        raise ValueError(f"Incomplete evaluation: missing={len(expected-actual)}, unexpected={len(actual-expected)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-tier", type=int, default=20)
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--summarize-only", action="store_true", help="Tạo lại bảng/hình từ kết quả đã chạy đủ")
    args = ap.parse_args()
    if min(args.per_tier, args.repeats, args.workers) < 1:
        ap.error("Arguments must be positive")
    if args.summarize_only:
        metadata = json.loads((OUT / "metadata.json").read_text(encoding="utf-8"))
        data = pd.read_csv(OUT / "e5_chi_tiet.csv")
        validate_results(data, pd.read_csv(OUT / "manifest.csv"), metadata["arguments"]["repeats"])
        summarize(data)
        examples(data)
        return
    for p in (MODEL, MODEL.with_name("char_svm_robust.pkl"), ROOT / "configs" / "robust.json"):
        if not p.exists():
            raise SystemExit(f"Thiếu {p}; chạy train và optimize trước")
    OUT.mkdir(parents=True, exist_ok=True)
    index = load_index()
    keys = index.line1.astype(str) + "-" + index.line2.astype(str)
    if (index.assign(key=keys).groupby("key").split.nunique() > 1).any():
        raise SystemExit("Biển xuất hiện ở nhiều split: sửa dữ liệu trước khi đánh giá")
    test = index[index.split == "test"]
    sub = pd.concat([g.sample(min(len(g), args.per_tier), random_state=2026) for _, g in test.groupby("tier")])
    sub[["id", "tier", "split"]].to_csv(OUT / "manifest.csv", index=False)
    config = {name: (ROOT / "configs" / name).read_text(encoding="utf-8") for name in ("params.json", "robust.json")}
    metadata = dict(arguments=vars(args), config=config, n_plates=len(sub), conditions=CONDITIONS,
                    note="Synthetic dark/blur on real crops; test previously inspected, not a fresh blind test.",
                    timing="Robust methods share full candidate pool; concurrent workers; not deployment latency.")
    for name in ("char_svm.pkl", "char_svm_robust.pkl"):
        metadata[name + "_sha256"] = sha256((MODEL.parent / name).read_bytes()).hexdigest()
    (OUT / "metadata.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    t0 = time.time()
    rows = []
    with ProcessPoolExecutor(args.workers, initializer=init_worker) as pool:
        tasks = [(r.id, r.tier, args.repeats) for r in sub.itertuples()]
        for i, batch in enumerate(pool.map(evaluate_plate, tasks)):
            rows.extend(batch)
            pd.DataFrame(rows).to_csv(OUT / "e5_chi_tiet.csv", index=False)
            print(f"E5: {i+1}/{len(sub)} biển ({time.time()-t0:.0f}s)", flush=True)
    df = pd.DataFrame(rows)
    validate_results(df, sub, args.repeats)
    summarize(df)
    examples(df)
    print(f"Saved {OUT}; {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
