"""Kiểm tra hồi quy nhánh phối cảnh trên dev trước khi bật cho giao diện."""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import json
import cv2
import pandas as pd
from _common import MODEL, RESULTS, load_index
from _eval import METHODS, plates
from bienso.binarize import to_gray_norm
from bienso.dataset import is_valid_moto_plate
from bienso.recognize import CharClassifier
from bienso.robust import collect_hypotheses, select_hypotheses

_C = None


def evaluate(task):
    global _C
    cv2.setNumThreads(1)
    if _C is None:
        _C = CharClassifier.load(MODEL.with_name("char_svm_robust.pkl"))
    pid, tier = task
    p = plates()[pid]
    hs, _ = collect_hypotheses(to_gray_norm(p.load()), _C, METHODS, profile="legacy", rectify=True)
    raw = [h for h in hs if not h.variant.startswith("nan_phoi_canh/")]
    strict = [replace(h, valid=is_valid_moto_plate(h.line1, h.line2)) for h in raw]
    rows = []
    for name, pool in (("strict_old", strict), ("expanded_format", raw), ("geometry", hs)):
        a, b, *_ = select_hypotheses(pool, "legacy")
        rows.append(dict(id=pid, tier=tier, method=name, gt=p.text, pred=f"{a}-{b}",
                         exact=float(a == p.line1 and b == p.line2), n_hypotheses=len(pool)))
    return rows


def main():
    dev = load_index("dev")
    sub = pd.concat([g.sample(min(len(g), 8), random_state=71) for _, g in dev.groupby("tier")])
    with ProcessPoolExecutor(4) as pool:
        rows = [r for batch in pool.map(evaluate, list(zip(sub.id, sub.tier))) for r in batch]
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "geometry_dev.csv", index=False)
    score = df.groupby(["method", "tier"]).exact.mean().unstack()
    print(score.to_string())
    print(df.pivot(index="id", columns="method", values="exact").to_string())


if __name__ == "__main__":
    main()
