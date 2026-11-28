"""Chọn phương pháp lai và cấu hình bỏ phiếu CHỈ trên tập dev.

Lưu mọi ứng viên và ID để kiểm tra; không đọc ảnh/điểm test để chọn.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import json
import time

import cv2
import pandas as pd

from _common import MODEL, ROOT, RESULTS, load_index
from _eval import METHODS, clf, plates
from _conditions import degrade
from bienso.binarize import BinParams, to_gray_norm
from bienso.pipeline import run
from bienso.recognize import CharClassifier
from bienso.robust import collect_hypotheses, select_hypotheses

GRID = [BinParams(method="closing_sauvola", close_k=k, sauvola_w=w, sauvola_k=a)
        for k, w, a in [(.20, .25, .1), (.20, .25, .2), (.20, .40, .2),
                        (.30, .25, .1), (.30, .25, .2), (.30, .40, .2)]]
_ROBUST = None


def init_worker():
    cv2.setNumThreads(1)


def tune_image(row):
    pid, tier = row
    p = plates()[pid]
    img = p.load()
    gray = to_gray_norm(img)
    out = []
    for cond in ("clean", "dark_015", "gauss_25", "dark_blur"):
        g = degrade(gray, cond, pid)
        for i, bp in enumerate(GRID):
            r = run(img, bp, clf(), plate=p, gray_override=g)
            out.append(dict(id=pid, tier=tier, condition=cond, candidate=i,
                            exact=r.exact, char_acc=r.char_acc))
    return out


def tune_votes(row):
    global _ROBUST
    if _ROBUST is None:
        _ROBUST = CharClassifier.load(MODEL.with_name("char_svm_robust.pkl"))
    pid, tier = row
    p = plates()[pid]
    g0 = to_gray_norm(p.load())
    out = []
    for cond in ("clean", "dark_015", "gauss_25", "motion_09", "dark_blur"):
        hs, _ = collect_hypotheses(degrade(g0, cond, pid), _ROBUST, METHODS)
        for profile in ("legacy", "hybrid", "compact"):
            a, b, *_ = select_hypotheses(hs, profile)
            out.append(dict(id=pid, tier=tier, condition=cond, profile=profile,
                            exact=float(a == p.line1 and b == p.line2)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--per-tier", type=int, default=15)
    ap.add_argument("--votes-per-tier", type=int, default=8)
    args = ap.parse_args()
    RESULTS.mkdir(exist_ok=True)
    dev = load_index("dev")
    sub = pd.concat([g.sample(min(len(g), args.per_tier), random_state=42) for _, g in dev.groupby("tier")])
    sub[["id", "tier", "split"]].to_csv(RESULTS / "optimization_dev_manifest.csv", index=False)
    t0 = time.time()
    rows = []
    with ProcessPoolExecutor(args.workers, initializer=init_worker) as pool:
        for i, batch in enumerate(pool.map(tune_image, list(zip(sub.id, sub.tier)))):
            rows.extend(batch)
            if (i + 1) % 5 == 0:
                print(f"Hybrid dev: {i+1}/{len(sub)} ({time.time()-t0:.0f}s)", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "optimization_hybrid_details.csv", index=False)
    score = df.groupby(["candidate", "tier", "condition"]).exact.mean().groupby("candidate").mean()
    score.rename("macro_exact").to_csv(RESULTS / "optimization_hybrid_scores.csv")
    best = int(score.idxmax())
    cfg_path = ROOT / "configs" / "params.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg["closing_sauvola"] = asdict(GRID[best])
    cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    # Pool mới nạp cấu hình lai đã chọn, không dùng cấu hình cũ trong worker.
    votes = pd.concat([g.head(args.votes_per_tier) for _, g in sub.groupby("tier")])
    rows = []
    with ProcessPoolExecutor(args.workers, initializer=init_worker) as pool:
        for i, batch in enumerate(pool.map(tune_votes, list(zip(votes.id, votes.tier)))):
            rows.extend(batch)
            print(f"Vote dev: {i+1}/{len(votes)} ({time.time()-t0:.0f}s)", flush=True)
    vd = pd.DataFrame(rows)
    vd.to_csv(RESULTS / "optimization_vote_details.csv", index=False)
    scores = vd.groupby(["profile", "tier", "condition"]).exact.mean().groupby("profile").mean()
    scores.rename("macro_exact").to_csv(RESULTS / "optimization_vote_scores.csv")
    # Khi hòa điểm, ưu tiên cấu hình ít nhánh hơn.
    priority = {"compact": 0, "legacy": 1, "hybrid": 2}
    profile = sorted(scores.index, key=lambda x: (-scores[x], priority[x]))[0]
    config = dict(profile=profile, selection_split="dev", per_tier=args.per_tier,
                  votes_per_tier=args.votes_per_tier, seed=42,
                  objective="mean exact across tiers and conditions", hybrid_candidate=best,
                  scores=scores.to_dict())
    (ROOT / "configs" / "robust.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(json.dumps(config, indent=2), flush=True)


if __name__ == "__main__":
    main()
