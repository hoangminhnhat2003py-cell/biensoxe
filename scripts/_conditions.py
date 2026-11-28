"""Các can thiệp cố định; seed phụ thuộc ID, không phụ thuộc phương pháp."""
from hashlib import sha256

from bienso.degrade import dark, gauss_blur, motion_blur

CONDITIONS = ["clean", "dark_030", "dark_015", "dark_008", "gauss_15", "gauss_25",
              "gauss_35", "motion_09", "motion_15", "dark_blur"]
LABELS = ["Gốc", "Tối ×0.30", "Tối ×0.15", "Tối ×0.08", "Gauss σ=1.5", "Gauss σ=2.5",
          "Gauss σ=3.5", "Chuyển động 9px", "Chuyển động 15px", "Tối ×0.2 + Gauss σ=2"]
STOCHASTIC = {"dark_030", "dark_015", "dark_008", "dark_blur"}


def degrade(gray, condition, pid, repeat=0):
    seed = int.from_bytes(sha256(f"{pid}:{condition}:{repeat}".encode()).digest()[:4], "little")
    if condition == "clean":
        return gray
    if condition.startswith("dark_") and condition != "dark_blur":
        return dark(gray, {"dark_030": .30, "dark_015": .15, "dark_008": .08}[condition], seed=seed)
    if condition.startswith("gauss_"):
        return gauss_blur(gray, {"gauss_15": 1.5, "gauss_25": 2.5, "gauss_35": 3.5}[condition])
    if condition.startswith("motion_"):
        return motion_blur(gray, 9 if condition == "motion_09" else 15, 10)
    if condition == "dark_blur":
        return dark(gauss_blur(gray, 2), .2, seed=seed)
    raise ValueError(condition)
