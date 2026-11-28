"""Giao diện: nhận dạng biển số ô tô và xe máy dưới ánh sáng không đều.

Chạy:  .\\run.ps1 app      (hoặc .venv\\Scripts\\streamlit run app.py)

Luồng chính: tải ảnh → tự tìm biển (mô hình dựng sẵn, chỉ để cắt vùng, không tính
điểm) → phương pháp của nhóm xử lý ánh sáng + tách + nhận dạng ký tự → biển số.
"""
from __future__ import annotations

import csv
import datetime as dt
import json
import sys
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from bienso.binarize import NORM_H, odd, to_gray_norm  # noqa: E402
from bienso.dataset import CharBox, Plate, imread, imwrite, is_valid_plate_text  # noqa: E402
from bienso.illumination import (  # noqa: E402
    apply_illumination,
    field_glare,
    field_hard_shadow,
    field_stripe,
    measure_c,
)
from bienso.pipeline import LABELS_VI, METHODS, draw_result, load_params, run  # noqa: E402
from bienso.metrics import char_accuracy  # noqa: E402
from bienso.recognize import CharClassifier  # noqa: E402
from bienso.robust import recognize_robust  # noqa: E402
from bienso.degrade import dark, gauss_blur, motion_blur  # noqa: E402
from bienso.vehicles import plate_layout, is_valid_car_plate  # noqa: E402

STEP_VI = {
    "1_xam": "Ảnh xám I",
    "2_nen_L": "Nền chiếu sáng L̂",
    "3_phan_xa_R": "Phản xạ R̂ = I / L̂",
    "2_nguong_cuc_bo": "Ngưỡng cục bộ",
    "2_clahe": "Sau CLAHE",
    "4_nguong_cuc_bo": "Ngưỡng Sauvola trên ảnh đã bù sáng",
    "5_nhi_phan": "Nhị phân (trắng = mực)",
}
OWN = ROOT / "data" / "own"
TIER = lambda U: "Nhẹ" if U < 1.15 else ("Trung bình" if U < 1.40 else "Nặng")  # noqa: E731

st.set_page_config(page_title="Nhận dạng biển số ô tô và xe máy", layout="wide")


@st.cache_resource
def get_clf():
    path = ROOT / "models" / "char_svm.pkl"
    return CharClassifier.load(path) if path.exists() else None


@st.cache_resource
def get_clf_robust():
    path = ROOT / "models" / "char_svm_robust.pkl"
    return CharClassifier.load(path) if path.exists() else None


@st.cache_resource
def get_clf_car(model_version: int = 0):
    path = ROOT / "models" / "char_svm_car.pkl"
    return CharClassifier.load(path) if path.exists() else None


@st.cache_resource
def get_detector():
    try:
        from bienso.detect import MODEL, PlateDetector

        return PlateDetector() if MODEL.exists() else None
    except Exception:
        return None


@st.cache_data
def get_index():
    p = ROOT / "data" / "index.csv"
    if not p.exists():
        return None
    import pandas as pd

    return pd.read_csv(p, dtype={"id": str, "line1": str, "line2": str})


@st.cache_data
def get_car_index():
    import pandas as pd
    path = ROOT / "data" / "car_index.csv"
    return pd.read_csv(path, dtype={"id": str, "line1": str, "line2": str}) if path.exists() else None


def fmt_plate(l1: str, l2: str) -> str:
    """59U2 + 09978 → 59-U2 / 099.78"""
    a = f"{l1[:2]}-{l1[2:]}" if len(l1) > 3 else l1
    b = f"{l2[:3]}.{l2[3:]}" if len(l2) == 5 else l2
    return f"{a}  {b}".strip()


load_params(ROOT / "configs" / "params.json")
clf = get_clf()
clf_r = get_clf_robust()
car_model_path = ROOT / "models" / "char_svm_car.pkl"
clf_car = get_clf_car(car_model_path.stat().st_mtime_ns if car_model_path.exists() else 0)
det = get_detector()

st.title("Nhận dạng biển số ô tô và xe máy")
st.caption("Tải ảnh lên → máy tự tìm biển số → đọc ký tự. Phương pháp đề xuất bù ánh sáng không đều (bóng đổ, lóa, tối).")
if clf is None:
    st.error("Chưa có mô hình ký tự. Chạy `.\\run.ps1 setup` trước.")
    st.stop()

# ---------------------------------------------------------------- sidebar (nâng cao)
ADV_KEYS = ["adv_methods", "adv_ck", "adv_otsu", "adv_rt", "adv_fmt", "adv_scen", "adv_a", "adv_ang", "adv_g", "adv_w", "adv_noise"]
ADV_KEYS += ["adv_dark", "adv_blur", "adv_motion", "adv_motion_angle"]

# mặc định (dùng khi chế độ nâng cao TẮT)
chosen = ["proposed", "baseline_otsu"]
params = dict(METHODS)
use_format = True
scen, level, ang, noise = "Không", None, 60, 0.0
dark_factor, blur_sigma, motion_length, motion_angle = 1.0, 0.0, 1, 0

with st.sidebar:
    st.header("Nguồn ảnh")
    src = st.radio("Nguồn", ["Tải ảnh lên", "Ảnh mẫu trong tập đánh giá"], label_visibility="collapsed")
    vehicle_mode = st.selectbox("Loại biển", ["Tự nhận dạng", "Xe máy", "Ô tô"],
                               help="Chọn Ô tô nếu biển có seri như 73A; chọn Xe máy cho seri như 89L1.")
    layout_mode = st.selectbox("Bố cục biển", ["Tự động", "Hai dòng", "Một dòng"],
                              help="Dùng khi ảnh cắt quá rộng hoặc máy chọn sai bố cục.")
    robust_on = st.toggle("Chế độ thực tế (chịu tối & mờ)", value=True,
                          help="Thử nhiều cách tăng tương phản / khử nhiễu / làm nét rồi bỏ phiếu chọn kết quả hợp lệ. "
                               "Tắt để xem riêng phương pháp lõi của đề tài.")
    st.divider()
    adv = st.toggle("Chế độ nâng cao", value=False,
                    help="Dành cho thuyết trình / thí nghiệm. Dùng bình thường thì để TẮT.")
    if adv:
        if st.button("↺ Khôi phục mặc định", width="stretch"):
            for k in ADV_KEYS:
                st.session_state.pop(k, None)
            st.rerun()
        with st.expander("Phương pháp so sánh", expanded=True):
            chosen = st.multiselect("So sánh", list(METHODS), default=["baseline_otsu", "proposed"],
                                    format_func=lambda k: LABELS_VI[k], key="adv_methods")
            if "proposed" not in chosen:
                chosen = ["proposed"] + chosen
            base = METHODS["proposed"]
            ck = st.slider("Kích thước phép đóng s / H", 0.02, 0.45, float(base.close_k), 0.01, key="adv_ck",
                           help="Phải lớn hơn bề rộng nét chữ (≈ 0.06 H), nhưng nhỏ hơn vùng bóng. Mặc định 0.20.")
            st.caption(f"s = {odd(ck * NORM_H)} px (H chuẩn = {NORM_H}px)")
            use_otsu_r = st.checkbox("Ngưỡng Otsu trên R̂", value=base.r_thresh < 0, key="adv_otsu")
            rt = -1.0 if use_otsu_r else st.slider("Ngưỡng cố định trên R̂", 0.3, 0.95, 0.75, 0.01, key="adv_rt")
            params["proposed"] = replace(base, close_k=ck, r_thresh=rt)
            use_format = st.checkbox("Ràng buộc định dạng biển VN", value=True, key="adv_fmt")
        with st.expander("Làm nặng ánh sáng (E4)", expanded=True):
            scen = st.selectbox("Kịch bản", ["Không", "Bóng đổ mép sắc", "Đốm lóa", "Dải bóng hẹp"], key="adv_scen")
            if scen == "Bóng đổ mép sắc":
                level = st.slider("Hệ số suy giảm a (nhỏ = tối)", 0.02, 1.0, 0.3, 0.01, key="adv_a")
                ang = st.slider("Góc mép bóng (độ)", 0, 180, 60, key="adv_ang")
            elif scen == "Đốm lóa":
                level = st.slider("Khuếch đại đỉnh g", 1.0, 8.0, 3.0, 0.1, key="adv_g")
            elif scen == "Dải bóng hẹp":
                level = st.slider("Bề rộng dải w (px @H=160)", 2, 80, 10, key="adv_w")
            noise = st.slider("Nhiễu cảm biến σ", 0.0, 8.0, 2.0, 0.5, key="adv_noise") if scen != "Không" else 0.0
        if scen != "Không":
            st.warning("Đang làm nặng ánh sáng giả lập — kết quả không phải của ảnh gốc.")
        with st.expander("Thử thiếu sáng và mờ (E5)"):
            dark_factor = st.slider("Hệ số sáng", 0.05, 1.0, 1.0, 0.05, key="adv_dark")
            blur_sigma = st.slider("Mờ mất nét σ (px @H=160)", 0.0, 4.0, 0.0, 0.5, key="adv_blur")
            motion_length = st.slider("Mờ chuyển động (px @H=160)", 1, 17, 1, 2, key="adv_motion")
            motion_angle = st.slider("Hướng chuyển động (độ)", -45, 45, 0, 5, key="adv_motion_angle")
            st.caption("Can thiệp giả lập trên ảnh đã cắt; hệ số sáng nhỏ hơn 1 kèm nhiễu σ=3.")

# ---------------------------------------------------------------- lấy ảnh biển
plates: list[tuple[np.ndarray, str]] = []  # (ảnh biển đã cắt, mô tả)
gt1 = gt2 = ""
sample_row = None

if src == "Tải ảnh lên":
    up = st.file_uploader("Chọn ảnh có biển số ô tô hoặc xe máy (jpg, png...)", type=["jpg", "jpeg", "png", "bmp", "webp"])
    if up is None:
        st.info("Tải một ảnh lên để bắt đầu. Ảnh chụp cả xe hoặc ảnh chụp riêng biển số đều được.")
        st.stop()
    raw = cv2.imdecode(np.frombuffer(up.getvalue(), np.uint8), cv2.IMREAD_COLOR)
    if raw is None:
        st.error("Không đọc được ảnh.")
        st.stop()
    H0, W0 = raw.shape[:2]

    manual = st.toggle("Tự cắt vùng biển bằng tay", value=False, help="Bật khi máy không tìm thấy biển hoặc tìm sai.")
    if not manual:
        dets = det.detect(raw) if det is not None else []
        if dets:
            vis = raw.copy()
            for i, d in enumerate(dets):
                cv2.rectangle(vis, (d.x, d.y), (d.x + d.w, d.y + d.h), (0, 0, 255), max(2, W0 // 250))
                cv2.putText(vis, f"#{i + 1} {d.score:.2f}", (d.x, max(12, d.y - 4)), cv2.FONT_HERSHEY_SIMPLEX,
                            max(0.4, W0 / 1200), (0, 0, 255), max(1, W0 // 500))
            plates = [(d.crop(raw), f"Biển #{i + 1} (độ tin cậy tìm biển {d.score:.0%})") for i, d in enumerate(dets[:4])]
        else:
            vis = raw
            if W0 / H0 < 6.5 and max(H0, W0) < 1000:
                plates = [(raw, "Toàn bộ ảnh (coi như ảnh đã cắt sát biển)")]
                st.warning("Không tìm thấy biển trong ảnh — coi cả ảnh là biển số. Nếu sai, bật **Tự cắt vùng biển bằng tay**.")
            else:
                st.warning("Không tìm thấy biển số. Hãy bật **Tự cắt vùng biển bằng tay** ở trên.")
        with st.expander("Ảnh gốc + vùng biển tìm được", expanded=not plates):
            st.image(vis, channels="BGR", width=min(700, W0))
    else:
        c1, c2 = st.columns([1, 1])
        with c1:
            rot = st.slider("Xoay (độ)", -30.0, 30.0, 0.0, 0.5)
            x0, x1 = st.slider("Trái – phải (%)", 0, 100, (0, 100))
            y0, y1 = st.slider("Trên – dưới (%)", 0, 100, (0, 100))
        if rot != 0:
            M = cv2.getRotationMatrix2D((W0 / 2, H0 / 2), rot, 1.0)
            raw = cv2.warpAffine(raw, M, (W0, H0), borderMode=cv2.BORDER_REPLICATE)
        xa, xb = int(W0 * x0 / 100), max(int(W0 * x1 / 100), int(W0 * x0 / 100) + 10)
        ya, yb = int(H0 * y0 / 100), max(int(H0 * y1 / 100), int(H0 * y0 / 100) + 10)
        prev = raw.copy()
        cv2.rectangle(prev, (xa, ya), (xb, yb), (0, 0, 255), max(2, W0 // 300))
        with c2:
            st.image(prev, channels="BGR", caption="Vùng được cắt (khung đỏ) — cắt sát bề mặt biển", width="stretch")
        plates = [(raw[ya:yb, xa:xb], "Vùng cắt thủ công")]
    with st.expander("Nhập biển số đúng để chấm điểm (tùy chọn)"):
        c1, c2 = st.columns(2)
        gt1 = c1.text_input("Dòng 1 (vd 59U2)").strip().upper().replace("-", "")
        gt2 = c2.text_input("Dòng 2 (vd 09978)").strip().replace(".", "")
else:
    idx = get_car_index() if vehicle_mode == "Ô tô" else get_index()
    if idx is None:
        st.error("Chưa có data/index.csv — chạy `.\\run.ps1 setup`.")
        st.stop()
    test = idx[idx.split == "test"]
    if vehicle_mode == "Ô tô":
        sub = test.sort_values("id").reset_index(drop=True)
        st.caption("Ảnh ô tô từ tập test riêng; không thuộc phân tầng ánh sáng E1–E5 xe máy.")
    else:
        tier_pick = st.radio("Tầng ánh sáng", ["1_nhe", "2_trung_binh", "3_nang"], index=2, horizontal=True,
                             format_func=lambda t: {"1_nhe": "Nhẹ", "2_trung_binh": "Trung bình", "3_nang": "Nặng"}[t])
        sub = test[test.tier == tier_pick].sort_values("U", ascending=False).reset_index(drop=True)
    i = st.slider("Chọn ảnh", 0, len(sub) - 1, 0)
    selected_row = sub.iloc[i]
    sample_row = selected_row if vehicle_mode != "Ô tô" else None
    plates = [(imread(selected_row.path), f"Ảnh mẫu {Path(selected_row.path).stem}")]
    gt1, gt2 = selected_row.line1, str(selected_row.line2)

if not plates:
    st.stop()
has_gt = bool(gt1 and gt2)
gt_plate = Plate(path=Path("x"), line1=gt1, line2=gt2) if has_gt else None

# ---------------------------------------------------------------- xử lý từng biển
for img, desc in plates:
    st.divider()
    gray = to_gray_norm(img)
    degraded = dark_factor < 1 or blur_sigma > 0 or motion_length > 1
    if degraded:
        gray = motion_blur(gauss_blur(gray, blur_sigma), motion_length, motion_angle)
        if dark_factor < 1:
            gray = dark(gray, dark_factor, seed=0)
        st.info(f"Giả lập E5: sáng ×{dark_factor:.2f}, Gauss σ={blur_sigma:.1f}, chuyển động {motion_length}px.")
    if scen != "Không":
        shape = gray.shape
        F = (field_hard_shadow(shape, level, angle_deg=ang) if scen == "Bóng đổ mép sắc"
             else field_glare(shape, level) if scen == "Đốm lóa" else field_stripe(shape, int(level)))
        gray = apply_illumination(gray, F, noise_sigma=noise, seed=0)

    layout = plate_layout(gray) if layout_mode == "Tự động" else ("single_line" if layout_mode == "Một dòng" else "two_line")
    kind = "car" if vehicle_mode == "Ô tô" or (vehicle_mode == "Tự nhận dạng" and layout == "single_line") else "motorcycle"
    preliminary = None
    if robust_on and vehicle_mode == "Tự nhận dạng" and layout == "two_line":
        preliminary = recognize_robust(gray, clf_r or clf, params, layout=layout)
        if len(preliminary.line1) == 3:
            kind, preliminary = "car", None
    active_clf = clf_car if kind == "car" and clf_car is not None else clf
    robust_clf = clf_car if kind == "car" and clf_car is not None else clf_r or clf
    if kind == "car" and clf_car is None:
        st.warning("Chưa có bộ đọc ký tự ô tô. Chạy `.\\run.ps1 train-car`, sau đó khởi động lại ứng dụng.")
    st.caption(f"Cấu hình đọc: {'ô tô' if kind == 'car' else 'xe máy'} · {'một dòng' if layout == 'single_line' else 'hai dòng'}")
    results = {name: run(img, params[name], active_clf, plate=gt_plate, use_format=use_format,
                         gray_override=gray, layout=layout, plate_kind=kind) for name in chosen}
    best = results["proposed"]
    rr = None
    if robust_on:
        with st.spinner("Đang thử nhiều phương án tiền xử lý..."):
            rr = preliminary or recognize_robust(gray, robust_clf, params, layout=layout, plate_kind=kind)
        core = best
        best = replace(core, line1=rr.line1, line2=rr.line2, segs=rr.best.segs if rr.best else [],
                       gray=rr.best.gray if rr.best else gray,
                       steps={"1_xam": rr.best.gray, "5_nhi_phan": rr.best.binary} if rr.best else core.steps,
                       seg_recall=float("nan"), seg_prec=float("nan"))
        if has_gt:
            best.char_acc = char_accuracy(rr.line1, rr.line2, gt1, gt2)
            best.exact = float(rr.line1 == gt1 and rr.line2 == gt2)

    c1, c2 = st.columns([1, 2])
    with c1:
        st.image(gray, caption=desc, width="stretch", clamp=True)
    with c2:
        st.markdown("**Biển số đọc được**" + (" (chế độ thực tế)" if rr else " (phương pháp đề xuất)") + ":")
        if best.line1 or best.line2:
            st.markdown(
                f"<div style='font-size:2.6rem;font-weight:700;font-family:monospace;letter-spacing:.08em'>"
                f"{fmt_plate(best.line1, best.line2)}</div>",
                unsafe_allow_html=True,
            )
        else:
            st.markdown("### (không đọc được)")
        if has_gt:
            if best.exact == 1:
                st.success(f"Đúng ✓  (nhãn: {fmt_plate(gt1, gt2)})")
            else:
                st.error(f"Sai — nhãn đúng: {fmt_plate(gt1, gt2)} · độ chính xác ký tự {best.char_acc:.0%}")
        n_exp = len(best.line1) + len(best.line2)
        if n_exp and not is_valid_plate_text(best.line1, best.line2):
            st.warning("Chuỗi không khớp định dạng biển 2 dòng — có thể thiếu ký tự do ảnh nhỏ/mờ, biển bị che hoặc vùng cắt chưa đúng.")
        if len(best.line1) == 3:
            st.caption("Định dạng seri ô tô gồm 3 ký tự, ví dụ 73A. Các kết quả đánh giá ô tô được báo cáo riêng.")

        # đo U trên bề mặt biển: dùng khung các ký tự đã tách làm vùng đo (giống phép
        # đo chuẩn dùng khung ký tự tham chiếu) — tránh lẫn vùng tối ngoài biển
        seg_boxes = [CharBox("?", s.x, s.y, s.w, s.h, s.line) for s in best.segs]
        m = measure_c(best.gray, seg_boxes if len(seg_boxes) >= 4 else None)
        if sample_row is not None and scen == "Không" and not degraded:
            m = replace(m, U=float(sample_row.U), omega=float(sample_row.omega))
        st.caption(f"Độ chênh sáng U = {m.U:.2f} ({TIER(m.U)}) · Ω ước lượng = {m.omega:.2f} · pixel bão hòa {100 * m.sat:.1f}%")

        if rr is not None and rr.best is not None:
            vi = {"goc": "ảnh gốc", "tuong_phan": "tăng tương phản", "khu_nhieu": "tăng tương phản + khử nhiễu",
                  "lam_net": "khử nhiễu + làm nét", "lam_net_manh": "khử nhiễu + làm nét mạnh"}
            n_agree = sum((h.line1, h.line2) == (rr.line1, rr.line2) for h in rr.hyps)
            st.caption(f"Phương án thắng: {vi.get(rr.best.variant, rr.best.variant)} · {n_agree}/{len(rr.hyps)} phương án đồng ý")
            baseline = results.get("baseline_otsu")
            if baseline is not None and (baseline.line1, baseline.line2) != (rr.line1, rr.line2):
                st.warning(f"Các phương pháp chưa thống nhất. Otsu đọc: {fmt_plate(baseline.line1, baseline.line2)}. Hãy đối chiếu với ảnh gốc.")
        others = [n for n in chosen if n != "proposed"] + (["proposed"] if rr else [])
        if others:
            lines = []
            for n in others:
                r = results[n]
                mark = "" if not has_gt else (" ✓" if r.exact == 1 else " ✗")
                lab = "Phương pháp lõi (không đa phương án)" if (n == "proposed" and rr) else LABELS_VI[n]
                lines.append(f"- {lab}: `{fmt_plate(r.line1, r.line2) or '—'}`{mark}")
            st.markdown("So sánh:\n" + "\n".join(lines))

    with st.expander("Xem từng bước xử lý (cho báo cáo / thuyết trình)"):
        if rr is not None and rr.best is not None:
            st.markdown("**Chế độ thực tế — các phương án tiền xử lý** (đọc bằng phương pháp đề xuất)")
            vcols = st.columns(len(rr.variants))
            for vc, (vn, vg) in zip(vcols, rr.variants.items()):
                h = next((h for h in rr.hyps if h.variant == vn and h.method == "de_xuat"), None)
                vc.image(vg, caption=vn, width="stretch", clamp=True)
                if h is not None:
                    vc.caption(f"`{fmt_plate(h.line1, h.line2) or '—'}` {'✓ hợp lệ' if h.valid else ''}")
            st.divider()
        cols = st.columns(len(chosen))
        for col, name in zip(cols, chosen):
            res = results[name]
            with col:
                st.markdown(f"**{LABELS_VI[name]}**  \n`{fmt_plate(res.line1, res.line2) or '—'}`")
                st.image(cv2.cvtColor(draw_result(gray, res), cv2.COLOR_BGR2RGB), caption="Ký tự tách được", width="stretch")
                for k, v in res.steps.items():
                    if isinstance(v, np.ndarray) and k in STEP_VI:
                        st.image(v, caption=STEP_VI[k], width="stretch", clamp=True)
                    elif isinstance(v, str):
                        st.caption(v)

    # lưu vào bộ tự chụp
    if src == "Tải ảnh lên":
        with st.expander("Lưu ảnh biển này vào bộ dữ liệu tự chụp"):
            st.caption("Lưu ảnh biển ĐÃ CẮT + nhãn vào data/own/. Sau đó chạy `.\\run.ps1 prepare` để đo U và phân tầng.")
            key = desc
            c1, c2, c3 = st.columns(3)
            s1 = c1.text_input("Dòng 1", value=gt1 or best.line1, key=f"l1{key}").strip().upper().replace("-", "")
            s2 = c2.text_input("Dòng 2", value=gt2 or best.line2, key=f"l2{key}").strip().replace(".", "")
            note = c3.text_input("Ghi chú (vd: bóng mái, 17h)", key=f"n{key}")
            split = st.radio("Tập", ["test", "dev"], horizontal=True, key=f"s{key}")
            st.caption("⚠️ Kiểm tra kỹ nhãn trước khi lưu — ô đã điền sẵn kết quả máy đọc, có thể sai.")
            if st.button("Lưu", key=f"b{key}", disabled=not (s1 and s2)):
                OWN.mkdir(parents=True, exist_ok=True)
                name = dt.datetime.now().strftime("own_%Y%m%d_%H%M%S_%f") + ".png"
                imwrite(OWN / name, img)
                new = not (OWN / "labels.csv").exists()
                with open(OWN / "labels.csv", "a", encoding="utf-8", newline="") as f:
                    w = csv.writer(f)
                    if new:
                        w.writerow(["file", "line1", "line2", "x", "y", "w", "h", "split", "note"])
                    w.writerow([name, s1, s2, "", "", "", "", split, note])
                st.success(f"Đã lưu {name}")

if adv:
    with st.sidebar.expander("Tham số đang dùng"):
        st.code(json.dumps({k: params[k].__dict__ for k in chosen}, indent=2, ensure_ascii=False))
