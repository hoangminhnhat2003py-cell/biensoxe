"""Chạy luồng tải ảnh trên thư mục ảnh của người dùng; không đưa ảnh này vào train."""
import argparse
import json
import cv2
from _common import ROOT, MODEL, RESULTS
from _eval import METHODS
from bienso.binarize import to_gray_norm
from bienso.dataset import imread
from bienso.detect import PlateDetector
from bienso.recognize import CharClassifier
from bienso.robust import recognize_robust
from bienso.vehicles import plate_layout


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--directory", default=str(ROOT.parent / "ảnh"))
    args = parser.parse_args()
    from pathlib import Path
    cv2.setNumThreads(1)
    detector = PlateDetector()
    motor = CharClassifier.load(MODEL.with_name("char_svm_robust.pkl"))
    car = CharClassifier.load(MODEL.with_name("char_svm_car.pkl"))
    rows = []
    for path in sorted(Path(args.directory).iterdir()):
        if path.suffix.lower() not in (".png", ".jpg", ".jpeg", ".webp", ".bmp"):
            continue
        image = imread(path)
        detections = detector.detect(image)
        for i, d in enumerate(detections):
            gray = to_gray_norm(d.crop(image))
            layout = plate_layout(gray)
            kind = "car" if layout == "single_line" else "motorcycle"
            r = recognize_robust(gray, car if kind == "car" else motor, METHODS,
                                 layout=layout, plate_kind=kind)
            if layout == "two_line" and len(r.line1) == 3:
                kind = "car"
                r = recognize_robust(gray, car, METHODS, layout=layout, plate_kind=kind)
            rows.append(dict(file=str(path), detection=i, box=[d.x, d.y, d.w, d.h],
                             detector_score=d.score, layout=layout, kind=kind,
                             prefix=r.line1, serial=r.line2))
    out = RESULTS / "uploads"
    out.mkdir(exist_ok=True)
    (out / "predictions.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(rows, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
