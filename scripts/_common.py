"""Tiện ích dùng chung cho các script thực nghiệm."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
for _s in (sys.stdout, sys.stderr):  # console Windows mặc định cp1252 → in được tiếng Việt
    try:
        _s.reconfigure(encoding="utf-8")
    except Exception:
        pass

import pandas as pd  # noqa: E402

from bienso.dataset import Plate, load_csv_folder, load_yolo_folder  # noqa: E402

EXT_DIR = ROOT / "data" / "external" / "yolo_plate_ocr_dataset"
OWN_DIR = ROOT / "data" / "own"
INDEX = ROOT / "data" / "index.csv"
RESULTS = ROOT / "results"
MODEL = ROOT / "models" / "char_svm.pkl"

# Tiêu chí phân tầng theo U = tỷ số chiếu sáng nền max/min trên bề mặt biển.
# Ngưỡng cố định trước khi chạy thí nghiệm (xem docs/TUYEN_BO_THACH_THUC.md).
TIERS = [("1_nhe", 1.0, 1.15), ("2_trung_binh", 1.15, 1.40), ("3_nang", 1.40, float("inf"))]
TIER_VI = {"1_nhe": "Nhẹ (U<1.15)", "2_trung_binh": "Trung bình (1.15≤U<1.40)", "3_nang": "Nặng (U≥1.40)"}


def tier_of(U: float) -> str:
    for name, lo, hi in TIERS:
        if lo <= U < hi:
            return name
    return TIERS[-1][0]


def load_all_plates() -> dict[str, Plate]:
    """Trả về {id: Plate} cho mọi nguồn dữ liệu (id = nguồn/tên tệp)."""
    plates = {}
    if EXT_DIR.exists():
        for p in load_yolo_folder(EXT_DIR):
            if "xemay" in p.name:  # chỉ biển xe máy
                plates[f"ext/{p.name}"] = p
    if (OWN_DIR / "labels.csv").exists():
        for p in load_csv_folder(OWN_DIR):
            plates[f"own/{p.path.stem}"] = p
    return plates


def load_index(split: str | None = None) -> pd.DataFrame:
    if not INDEX.exists():
        raise SystemExit("Chưa có data/index.csv — chạy: python scripts/prepare_data.py")
    df = pd.read_csv(INDEX, dtype={"id": str, "line1": str, "line2": str})
    if split:
        df = df[df.split == split]
    return df.reset_index(drop=True)
