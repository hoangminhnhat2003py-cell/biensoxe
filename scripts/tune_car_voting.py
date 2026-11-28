"""Chọn cách tổng hợp ô tô trên car-dev, không dùng ảnh người dùng để chọn trọng số."""
from concurrent.futures import ProcessPoolExecutor
import json
import cv2
import pandas as pd
from _common import ROOT, MODEL, RESULTS
from _eval import METHODS
from _conditions import degrade
from bienso.dataset import imread
from bienso.binarize import to_gray_norm
from bienso.recognize import CharClassifier
from bienso.robust import collect_hypotheses, select_hypotheses
from bienso.vehicles import plate_layout

_C = None
PROFILES = ("legacy", "car_balanced", "car_raw_consensus")


def evaluate(row):
    global _C
    cv2.setNumThreads(1)
    if _C is None:
        _C = CharClassifier.load(MODEL.with_name("char_svm_car.pkl"))
    g0 = to_gray_norm(imread(row["path"]))
    rows = []
    for cond in ("clean", "dark_015", "gauss_25", "dark_blur"):
        gray = degrade(g0, cond, row["id"])
        hs, _ = collect_hypotheses(gray, _C, METHODS, profile="car_balanced",
                                  layout=plate_layout(gray), plate_kind="car")
        for profile in PROFILES:
            a, b, *_ = select_hypotheses(hs, profile, "car")
            rows.append(dict(id=row["id"], condition=cond, profile=profile,
                             gt=row["line1"]+"-"+row["line2"], pred=a+"-"+b,
                             exact=float(a == row["line1"] and b == row["line2"])))
    return rows


def main():
    index = pd.read_csv(ROOT / "data" / "car_index.csv", dtype={"line1": str, "line2": str})
    dev = index[index.split == "dev"]
    rows = []
    with ProcessPoolExecutor(4) as pool:
        for i, batch in enumerate(pool.map(evaluate, dev.to_dict("records"))):
            rows.extend(batch)
            if (i+1) % 20 == 0:
                print(f"Car vote dev: {i+1}/{len(dev)}", flush=True)
    data = pd.DataFrame(rows)
    data.to_csv(RESULTS / "car_voting_dev.csv", index=False)
    # Mỗi nội dung biển và mỗi điều kiện có trọng số bằng nhau.
    scores = data.groupby(["profile", "condition", "gt"]).exact.mean().groupby("profile").mean()
    table = data.groupby(["profile", "condition"]).exact.mean().unstack()
    print(table.round(4).to_string(), flush=True)
    print("Plate-balanced scores", scores.to_dict(), flush=True)
    order = {"legacy": 0, "car_balanced": 1, "car_raw_consensus": 2}
    best = sorted(scores.index, key=lambda p: (-scores[p], order[p]))[0]
    path = ROOT / "configs" / "robust.json"
    config = json.loads(path.read_text(encoding="utf-8"))
    config.update(car_profile=best, car_selection_split="dev", car_vote_scores=scores.to_dict(),
                  car_vote_objective="mean exact by plate text and condition", car_dev_images=len(dev))
    path.write_text(json.dumps(config, indent=2), encoding="utf-8")
    print("Selected", best, flush=True)


if __name__ == "__main__":
    main()
