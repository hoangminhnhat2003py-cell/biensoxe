"""Classifier ô tô riêng; không dùng dữ liệu test xe máy để huấn luyện."""
import hashlib
import json
import cv2
import numpy as np
import pandas as pd
from _common import EXT_DIR, MODEL, ROOT, RESULTS, load_index, load_all_plates
from train_classifier import local_char
from bienso.binarize import NORM_H, to_gray_norm
from bienso.degrade import random_degrade
from bienso.recognize import CharClassifier, char_feature
from bienso.vehicles import load_car_folder


def main():
    cv2.setNumThreads(1)
    plates = load_car_folder(EXT_DIR)
    index = load_index()
    held_out = set(index[index.split == "test"].line1 + "-" + index[index.split == "test"].line2)
    rows = []
    for p in plates:
        key = int.from_bytes(hashlib.sha256(("car2026:"+p.text).encode()).digest()[:4], "little") % 10
        split = "train" if key < 7 else "dev" if key < 9 else "test"
        if p.text in held_out:
            split = "test"
        rows.append(dict(id=p.path.stem, path=str(p.path), line1=p.line1, line2=p.line2,
                         layout=p.layout, split=split, source="public_yolo"))
    df = pd.DataFrame(rows)
    df.to_csv(ROOT / "data" / "car_index.csv", index=False)
    by_id = {p.path.stem: p for p in plates}
    rng = np.random.default_rng(2026)
    x, y = [], []
    for pid in df[df.split == "train"].id:
        p = by_id[pid]
        image = p.load()
        g = to_gray_norm(image)
        scale = NORM_H / image.shape[0]
        for gray in (g, random_degrade(g, rng)):
            for b in p.chars:
                for aug in range(2):
                    dx, dy = (0, 0) if aug == 0 else rng.integers(-2, 3, 2)
                    crop = local_char(gray, b.x*scale+dx, b.y*scale+dy, b.w*scale, b.h*scale)
                    if crop is not None and crop.size:
                        x.append(char_feature(crop))
                        y.append(b.ch)
    print(f"Car train: {len(x)} character samples; {df.groupby('split').size().to_dict()}", flush=True)
    # Bổ sung độ phủ chữ cái (ví dụ M) từ dev xe máy. Một số chữ không xuất hiện
    # trong car-train; SVM không thể dự đoán một lớp chưa được huấn luyện.
    car_held_out = set(df[df.split != "train"].line1 + "-" + df[df.split != "train"].line2)
    motorcycle_plates = load_all_plates()
    counts = {}
    extra_samples = 0
    for pid in index[index.split == "dev"].id:
        p = motorcycle_plates[pid]
        if p.text in car_held_out:
            continue
        image = p.load()
        gray = to_gray_norm(image)
        scale = NORM_H / image.shape[0]
        for b in p.chars:
            if counts.get(b.ch, 0) >= 200:
                continue
            crop = local_char(gray, b.x*scale, b.y*scale, b.w*scale, b.h*scale)
            if crop is not None and crop.size:
                x.append(char_feature(crop))
                y.append(b.ch)
                counts[b.ch] = counts.get(b.ch, 0)+1
                extra_samples += 1
    print(f"Extra motorcycle-dev character coverage: {extra_samples}; total {len(x)}", flush=True)
    classifier = CharClassifier().fit(np.stack(x), y)
    classifier.save(MODEL.with_name("char_svm_car.pkl"))
    truth, predicted = [], []
    for pid in df[df.split == "dev"].id:
        p = by_id[pid]
        image = p.load()
        gray = to_gray_norm(image)
        scale = NORM_H / image.shape[0]
        for b in p.chars:
            crop = local_char(gray, b.x*scale, b.y*scale, b.w*scale, b.h*scale)
            if crop is not None and crop.size:
                truth.append(b.ch)
                predicted.append(classifier.model.predict(char_feature(crop)[None])[0])
    summary = dict(split_counts=df.groupby("split").size().to_dict(), train_characters=len(x),
                   extra_motorcycle_dev_characters=extra_samples,
                   dev_characters=len(truth), dev_character_accuracy=float(np.mean(np.array(truth)==predicted)),
                   group_split="SHA256 of plate text, seed car2026; original motorcycle test excluded from train", 
                   layout_counts=df.layout.value_counts().to_dict())
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "car_classifier.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
