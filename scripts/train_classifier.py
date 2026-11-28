"""Huấn luyện bộ phân loại ký tự HOG + SVM trên TẬP PHÁT TRIỂN.

Mẫu ký tự lấy từ khung ký tự tham chiếu. Mỗi khung được nhị phân hóa CỤC BỘ
bằng Otsu ngay trong khung — trong một khung nhỏ cỡ một ký tự, chiếu sáng gần
như hằng ⇒ mẫu sạch, không thiên vị phương pháp nhị phân hóa nào được so sánh.
Tăng cường: dịch khung ±2 px, co/giãn nét 1 px (mô phỏng sai lệch khi tách).
"""
from __future__ import annotations

import time

import cv2
import numpy as np
from sklearn.model_selection import GroupShuffleSplit

import sys

from _common import MODEL, load_all_plates, load_index
from bienso.degrade import random_degrade
from bienso.binarize import NORM_H, to_gray_norm
from bienso.recognize import CharClassifier, char_feature

RNG = np.random.default_rng(0)


def local_char(gray: np.ndarray, x, y, w, h) -> np.ndarray | None:
    H, W = gray.shape
    x0, y0, x1, y1 = max(0, int(x) - 2), max(0, int(y) - 2), min(W, int(x + w) + 2), min(H, int(y + h) + 2)
    roi = gray[y0:y1, x0:x1]
    if roi.size < 20:
        return None
    _, b = cv2.threshold(roi, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    n, _, st, _ = cv2.connectedComponentsWithStats(b, connectivity=8)
    if n < 2:
        return None
    i = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    bx, by, bw, bh = st[i, :4]
    return b[by : by + bh, bx : bx + bw]


def main():
    robust = "--robust" in sys.argv  # thêm mẫu ký tự từ ảnh bị làm tối / mờ (chế độ thực tế)
    out_path = MODEL.with_name("char_svm_robust.pkl") if robust else MODEL
    dev = load_index("dev")
    plates = load_all_plates()
    X, y, groups = [], [], []
    t0 = time.time()
    k3 = np.ones((2, 2), np.uint8)
    for pid in dev.id:
        p = plates[pid]
        if not p.chars:
            continue
        img = p.load()
        g0 = to_gray_norm(img)
        s = NORM_H / img.shape[0]
        grays = [g0] + ([random_degrade(g0, RNG) for _ in range(2)] if robust else [])
        for g in grays:
            for b in p.chars:
                for aug in range(3):
                    dx, dy = (0, 0) if aug == 0 else RNG.integers(-2, 3, 2)
                    c = local_char(g, b.x * s + dx, b.y * s + dy, b.w * s, b.h * s)
                    if c is None or c.shape[0] < 8:
                        continue
                    if aug == 1:
                        c = cv2.dilate(c, k3)
                    elif aug == 2:
                        c = cv2.erode(c, k3)
                    X.append(char_feature(c))
                    y.append(b.ch)
                    groups.append(p.text)
    X = np.stack(X)
    print(f"{len(y)} mẫu ký tự từ {len(dev)} biển phát triển ({time.time() - t0:.1f}s)")
    vals, cnt = np.unique(y, return_counts=True)
    print("Số mẫu theo lớp:", dict(zip(vals, cnt)))

    # kiểm tra nội bộ trên tập phát triển (hold-out 20%) — chỉ để biết bộ phân loại ổn
    tr, va = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=0).split(X, y, groups))
    assert not (set(np.asarray(groups)[tr]) & set(np.asarray(groups)[va]))
    Xtr, Xva = X[tr], X[va]
    ytr, yva = np.asarray(y)[tr], np.asarray(y)[va]
    clf = CharClassifier().fit(Xtr, ytr)
    acc = float(np.mean(clf.model.predict(Xva) == np.array(yva)))
    print(f"Độ chính xác ký tự (hold-out theo biển, robust={robust}): {acc:.4f}")
    import json
    from _common import RESULTS
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / ("classifier_robust_validation.json" if robust else "classifier_validation.json")).write_text(
        json.dumps(dict(accuracy=acc, train_samples=len(tr), validation_samples=len(va),
                        grouping="plate_text_before_augmentation_split", overlap=0, robust=robust), indent=2), encoding="utf-8")

    clf = CharClassifier().fit(X, y)
    clf.save(out_path)
    print(f"Đã lưu {out_path}")


if __name__ == "__main__":
    main()
