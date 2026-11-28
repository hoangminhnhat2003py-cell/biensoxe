"""Đo cache crop trên cùng dev, xác nhận chuỗi/điểm không thay đổi."""
import json
from dataclasses import replace
import time
import cv2
import numpy as np
import pandas as pd
from _common import MODEL, RESULTS, load_index
from _eval import METHODS, plates
from bienso.binarize import to_gray_norm
from bienso.recognize import CharClassifier
from bienso.robust import _read, variants


def main():
    cv2.setNumThreads(1)
    c = CharClassifier.load(MODEL.with_name("char_svm_robust.pkl"))
    bins = [METHODS["proposed"], replace(METHODS["proposed"], close_k=.3), METHODS["ref_sauvola"]]
    sub = load_index("dev").sample(5, random_state=48)
    rows = []
    for i, pid in enumerate(sub.id):
        vs = variants(to_gray_norm(plates()[pid].load()))
        results = {}
        for cached in ([False, True] if i % 2 == 0 else [True, False]):
            cache = {} if cached else None
            start = time.perf_counter()
            readings = [_read(g, bp, c, cache)[:3] for g in vs.values() for bp in bins]
            elapsed = time.perf_counter() - start
            results[cached] = readings
            rows.append(dict(id=pid, cached=cached, seconds=elapsed))
        assert [r[:2] for r in results[False]] == [r[:2] for r in results[True]]
        np.testing.assert_allclose([r[2] for r in results[False]], [r[2] for r in results[True]], atol=1e-12)
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "benchmark_robust.csv", index=False)
    medians = df.groupby("cached").seconds.median()
    summary = dict(n_images=len(sub), uncached_median_seconds=medians[False],
                   cached_median_seconds=medians[True], speedup=medians[False]/medians[True],
                   predictions_identical=True, note="Concurrent E5/training load; indicative CPU timing only.")
    (RESULTS / "benchmark_robust.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
