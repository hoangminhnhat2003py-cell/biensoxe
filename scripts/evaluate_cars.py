"""Đánh giá ô tô riêng, không gộp với kết quả E1–E5 xe máy."""
from concurrent.futures import ProcessPoolExecutor
import json
import hashlib
import cv2
import pandas as pd
from _common import MODEL, ROOT, RESULTS
from _eval import METHODS
from _conditions import degrade
from bienso.binarize import to_gray_norm
from bienso.dataset import imread
from bienso.metrics import char_accuracy
from bienso.pipeline import run
from bienso.recognize import CharClassifier
from bienso.robust import recognize_robust
from bienso.vehicles import plate_layout
from evaluate_conditions import bootstrap

_CAR = None


def evaluate(row):
    global _CAR
    cv2.setNumThreads(1)
    if _CAR is None:
        _CAR = CharClassifier.load(MODEL.with_name("char_svm_car.pkl"))
    image = imread(row["path"])
    g0 = to_gray_norm(image)
    rows = []
    for condition in ("clean", "dark_015", "gauss_25"):
        gray = degrade(g0, condition, row["id"])
        layout = plate_layout(gray)
        predictions = []
        for method in ("baseline_otsu", "proposed", "closing_sauvola"):
            r = run(image, METHODS[method], _CAR, gray_override=gray, layout=layout, plate_kind="car")
            predictions.append((method, r.line1, r.line2))
        r = recognize_robust(gray, _CAR, METHODS, layout=layout, plate_kind="car")
        predictions.append(("robust_car", r.line1, r.line2))
        for method, a, b in predictions:
            rows.append(dict(id=row["id"], gt=row["line1"]+"-"+row["line2"], pred=a+"-"+b,
                             condition=condition, method=method, layout=layout,
                             exact=float(a == row["line1"] and b == row["line2"]),
                             char_acc=char_accuracy(a, b, row["line1"], row["line2"])))
    return rows


def main():
    index = pd.read_csv(ROOT / "data" / "car_index.csv", dtype={"line1": str, "line2": str})
    test = index[index.split == "test"]
    train_keys = set((index[index.split == "train"].line1+"-"+index[index.split == "train"].line2))
    assert not train_keys & set(test.line1+"-"+test.line2)
    out = RESULTS / "cars"
    out.mkdir(exist_ok=True)
    test.to_csv(out / "manifest.csv", index=False)
    rows = []
    with ProcessPoolExecutor(4) as pool:
        for i, batch in enumerate(pool.map(evaluate, test.to_dict("records"))):
            rows.extend(batch)
            if (i+1) % 10 == 0:
                print(f"Car test {i+1}/{len(test)}", flush=True)
    data = pd.DataFrame(rows)
    data.to_csv(out / "per_plate.csv", index=False)
    summary = []
    for (condition, method), group in data.groupby(["condition", "method"]):
        lo, hi = bootstrap(group.exact, group["gt"])
        summary.append(dict(condition=condition, method=method, n_images=len(group),
                            exact=group.exact.mean(), char_acc=group.char_acc.mean(),
                            ci_low=lo, ci_high=hi))
    result = pd.DataFrame(summary)
    result.to_csv(out / "summary.csv", index=False)
    print(result.round(3).to_string(index=False), flush=True)
    (out / "metadata.json").write_text(json.dumps(dict(split="test by plate text", n_images=len(test),
        n_plate_groups=(test.line1+"-"+test.line2).nunique(),
        model_sha256=hashlib.sha256(MODEL.with_name("char_svm_car.pkl").read_bytes()).hexdigest(),
        params=json.loads((ROOT / "configs" / "params.json").read_text(encoding="utf-8")),
        robust_config=json.loads((ROOT / "configs" / "robust.json").read_text(encoding="utf-8")),
        layout_counts=test.layout.value_counts().to_dict(),
        caveat="Mostly one-line car crops. Dark/blur are synthetic. Not an accuracy estimate for all two-line car plates."), indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
