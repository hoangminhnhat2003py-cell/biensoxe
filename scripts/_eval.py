"""Hàm đánh giá dùng chung cho E1–E4 và chọn tham số."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd

from _common import MODEL, ROOT, TIER_VI, load_all_plates
from bienso.binarize import BinParams
from bienso.pipeline import METHODS, load_params, run
from bienso.recognize import CharClassifier

load_params(ROOT / "configs" / "params.json")  # tham số đã chọn trên tập phát triển

_CLF = None
_PLATES = None


def clf() -> CharClassifier:
    global _CLF
    if _CLF is None:
        if not MODEL.exists():
            raise SystemExit("Chưa có models/char_svm.pkl — chạy: python scripts/train_classifier.py")
        _CLF = CharClassifier.load(MODEL)
    return _CLF


def plates():
    global _PLATES
    if _PLATES is None:
        _PLATES = load_all_plates()
    return _PLATES


def evaluate(df: pd.DataFrame, methods: dict[str, BinParams], use_format=True, sp=None) -> pd.DataFrame:
    """Chạy mọi phương pháp trên mọi biển của ``df``; trả về bảng theo từng biển."""
    rows = []
    P = plates()
    for r in df.itertuples():
        p = P[r.id]
        img = p.load()
        for name, bp in methods.items():
            res = run(img, bp, clf(), plate=p, sp=sp, use_format=use_format)
            rows.append(
                dict(
                    id=r.id, tier=r.tier, U=r.U, omega=r.omega, method=name,
                    pred=res.text, gt=p.text, char_acc=res.char_acc, exact=res.exact,
                    seg_recall=res.seg_recall, seg_prec=res.seg_prec,
                )
            )
    return pd.DataFrame(rows)


def _evaluate_worker(task):
    import cv2
    cv2.setNumThreads(1)
    row, methods, use_format = task
    return evaluate(pd.DataFrame([row]), methods, use_format=use_format).to_dict("records")


def evaluate_parallel(df, methods, use_format=True, workers=4):
    from concurrent.futures import ProcessPoolExecutor
    tasks = [(row, methods, use_format) for row in df.to_dict("records")]
    with ProcessPoolExecutor(workers) as pool:
        rows = [row for batch in pool.map(_evaluate_worker, tasks) for row in batch]
    return pd.DataFrame(rows)


def by_tier(res: pd.DataFrame, metric="char_acc") -> pd.DataFrame:
    """Bảng: hàng = phương pháp, cột = tầng (+ toàn tập), giá trị = trung bình."""
    t = res.pivot_table(index="method", columns="tier", values=metric, aggfunc="mean")
    t["toan_tap"] = res.groupby("method")[metric].mean()
    t.columns = [TIER_VI.get(c, c) for c in t.columns]
    return t


def tier_counts(res: pd.DataFrame) -> dict:
    one = res[res.method == res.method.iloc[0]]
    return one.tier.value_counts().sort_index().to_dict()


def ci95(x) -> float:
    x = np.asarray(x, float)
    return 1.96 * x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else 0.0


def with_params(bp: BinParams, **kw) -> BinParams:
    return replace(bp, **kw)
