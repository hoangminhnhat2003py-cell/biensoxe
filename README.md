# Nhận dạng biển số ô tô và xe máy Việt Nam

Bài tập lớn môn Xử lý ảnh và Thị giác máy tính (121036).

Ứng dụng hỗ trợ **xe máy hai dòng**, **ô tô hai dòng** (ví dụ `73A / 14953`)
và **ô tô một dòng** (ví dụ `51G-29034`). Chọn `Loại biển` và `Bố cục biển`
trong thanh bên; để `Tự nhận dạng` / `Tự động` khi chưa biết. Nếu máy chọn sai,
chuyển trực tiếp sang `Ô tô` và đúng số dòng.

Phần thí nghiệm E1–E5 và tên đề tài trong báo cáo vẫn tập trung vào xe máy dưới
ánh sáng không đều. Kết quả ô tô được lưu riêng, không gộp số liệu hai tập.

- **Thách thức C:** ánh sáng không đều trên bề mặt biển (bóng đổ, chênh sáng, lóa).
- **Baseline:** ngưỡng Otsu toàn cục.
- **Phương pháp đề xuất P:** ước lượng nền chiếu sáng bằng phép đóng hình thái học
  xám, chia I/L̂ để bù chiếu sáng, rồi áp ngưỡng Otsu trên R̂.

Lập luận đầy đủ và các dự đoán điểm gãy nằm ở
[docs/TUYEN_BO_THACH_THUC.md](docs/TUYEN_BO_THACH_THUC.md).

## Cài đặt

Yêu cầu Windows + PowerShell, có [uv](https://docs.astral.sh/uv/) hoặc Python 3.12.

```powershell
cd BienSo_AnhSang
.\run.ps1 install      # tạo .venv riêng và cài thư viện (OpenCV, scikit-image, scikit-learn, Streamlit...)
```

**Dữ liệu công khai.** Tải bộ "Vietnamese License Plate Recognition", định dạng YOLO,
từ [repo winter2897](https://github.com/winter2897/Real-time-Auto-License-Plate-Recognition-with-Jetson-Nano/blob/main/doc/dataset.md).
Giải nén vào `data/external/yolo_plate_ocr_dataset/`, sao cho mỗi ảnh `X.jpg` có file nhãn `X.txt` đi kèm.

## Chạy

```powershell
.\run.ps1 setup        # đo U, phân tầng, chia tập dev/test → data/index.csv ; huấn luyện 2 bộ phân loại ký tự
.\run.ps1 tune         # (tùy chọn) chọn lại tham số trên tập phát triển → configs/params.json
.\run.ps1 optimize     # chọn cấu hình lai / bỏ phiếu trên dev, khóa configs/robust.json
.\run.ps1 train-car    # huấn luyện lại bộ ký tự ô tô; đã có sẵn models/char_svm_car.pkl
.\run.ps1 all          # chạy E1–E5 → results/E1..E5   (E4, E5 mất ~15–40 phút)
.\run.ps1 app          # mở giao diện thử nghiệm trên trình duyệt
```

Có thể chạy từng thí nghiệm riêng: `.\run.ps1 e1`, `e2`, `e3`, `e4`, `e5`.

**Ô tô.** `data/car_index.csv` lưu 490 ảnh ô tô có nhãn phù hợp cấu trúc OCR:
357 train, 84 dev, 49 test; mọi ảnh cùng nội dung biển nằm cùng tập. Bộ phân loại
ô tô riêng dùng thêm ký tự từ dev xe máy để phủ các lớp chữ ít gặp, loại trừ nội
dung biển car-dev/car-test và test xe máy khỏi huấn luyện. Tập ô tô chủ yếu là
biển một dòng; chưa đủ ảnh để suy ra độ chính xác tổng quát cho ô tô hai dòng.

```powershell
.\.venv\Scripts\python.exe scripts\evaluate_cars.py
.\.venv\Scripts\python.exe scripts\evaluate_user_images.py  # mặc định đọc ../ảnh/
```

Kết quả ô tô: `results/cars/summary.csv`, `per_plate.csv`, `manifest.csv`,
`metadata.json`. Các ca tối/mờ ô tô cũng là can thiệp giả lập trên ảnh thật.
Sau khi cập nhật mã/mô hình, dừng ứng dụng bằng `Ctrl+C` trong terminal và chạy lại
`.\run.ps1 app` để nạp bộ đọc mới.

Kiểm tra hiện tại trên 49 ảnh ô tô test (15 nội dung biển) cho exact 81,6% ở ảnh
gốc; mẫu phần lớn là biển một dòng. Ảnh hai dòng và ảnh ô tô tải lên cần kiểm tra
thêm, không dùng số này như cam kết cho mọi ảnh. Ảnh xe máy ban đêm trong `../ảnh/`
đọc được `17B3–49036`; biển `89L1–23895` còn thiếu ký tự cuối. Các lỗi này được
ghi nhận trong báo cáo và `results/uploads/predictions.json`.

**Sửa lỗi tổng hợp A/H trên ô tô.** Nhánh ô tô thêm Otsu gốc vào tập ứng viên,
gộp các ảnh nhị phân trùng nhau và không coi hai kernel phép đóng là hai họ độc
lập. Khi hai họ phương pháp trên ảnh gốc cùng đồng ý, ưu tiên đồng thuận đó trước
các biến thể tăng cường có tương quan. Cấu hình `car_raw_consensus` được chọn trên
84 ảnh car-dev ở bốn điều kiện, cân bằng theo nội dung biển. Ảnh người dùng
`73A–149.53` đã được kiểm tra và đọc đúng; không ghi cứng biển/chữ A trong thuật toán.
Chạy lại việc chọn cấu hình bằng `scripts/tune_car_voting.py` nếu thay dữ liệu.

E5 kiểm tra **60 ảnh thật (20 ảnh/tầng)** ở 10 điều kiện: ảnh gốc, thiếu sáng
×0.30/0.15/0.08, mờ Gauss σ=1.5/2.5/3.5, chuyển động 9/15 px và tối kèm mờ.
Các điều kiện có nhiễu chạy 2 seed trên mỗi ảnh. Mọi phương pháp dùng cùng ảnh
suy giảm; seed độc lập theo ID và lượt lặp. Khoảng tin cậy bootstrap giữ các ảnh
của cùng biển trong một cụm. Đây là kiểm tra giả lập trên ảnh thật, chưa thay thế
bộ ảnh tự chụp độc lập.

```powershell
# Mở rộng đánh giá; --per-tier 10000 dùng toàn bộ test hiện có.
.\.venv\Scripts\python.exe scripts\e5_dieu_kien_kho.py --per-tier 20 --repeats 2 --workers 4
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe scripts\benchmark_robust.py
# Sau E3 và E5: đồng bộ bảng vào báo cáo hiện có.
.\.venv\Scripts\python.exe scripts\update_report.py
```

Kết quả ở `results/E5/`: `e5_exact.csv`, `e5_char_acc.csv`,
`e5_by_tier_ci95.csv`, `e5_paired_differences.csv`, ảnh minh họa và `metadata.json`.
`manifest.csv` lưu chính xác ảnh đã đánh giá. Bộ phân loại thường và bộ tăng cường
được kiểm tra nội bộ theo **nội dung biển**, giữ mọi mẫu tăng cường cùng phía;
kết quả lưu ở `results/classifier*_validation.json`.
Nếu chỉ cần tạo lại bảng/hình từ một lượt E5 đã chạy đủ, thêm `--summarize-only`;
script sẽ từ chối nếu thiếu ảnh/điều kiện/seed hoặc có dòng dự đoán bị trùng.

Cấu hình mặc định được chọn bằng điểm dev. Nếu bản lai hòa điểm với bản cũ,
ưu tiên bản ít nhánh hơn; không dùng kết quả test để chọn lại cấu hình. Cache HOG/SVM
chỉ tái sử dụng kết quả của crop nhị phân giống hệt trong cùng một ảnh / classifier.
Các ca kiểm tra đối chiếu xác nhận chuỗi và điểm không thay đổi.

**Mô hình tìm biển (chỉ dùng trong giao diện).** Mô hình SSD-MobileNet từ repo winter2897
(`networks/az_plate/az_plate_ssdmobilenetv1.onnx`) được đặt ở `models/plate_detector/`. Đây
là mô hình dựng sẵn, chỉ dùng để *cắt vùng biển*; theo Mục 5 của đề, phần này không tính điểm.

**Tài liệu.**
- [docs/TUYEN_BO_THACH_THUC.md](docs/TUYEN_BO_THACH_THUC.md): tuyên bố thách thức A/B/C và các dự đoán.
- [docs/BAO_CAO.md](docs/BAO_CAO.md): báo cáo (bản nháp).
- [docs/DAN_Y_THUYET_TRINH.md](docs/DAN_Y_THUYET_TRINH.md): dàn ý slide, kịch bản demo, câu hỏi Q&A.

## Giao diện (`app.py`)

- **Tải ảnh lên.** Ảnh chụp cả xe hoặc ảnh chụp riêng biển đều được. Máy tự tìm biển;
  nếu không tìm được, bật "Tự cắt vùng biển bằng tay". Nhập nhãn đúng nếu muốn chấm điểm.
- **Chế độ thực tế** (bật mặc định, chịu được ảnh tối và mờ). Máy thử nhiều phương án:
  tăng tương phản, khử nhiễu Non-Local Means, làm nét bằng unsharp mask. Mỗi phương án được
  nhị phân hóa bằng nhiều cách, rồi máy bỏ phiếu chọn chuỗi hợp lệ định dạng biển VN.
  Bộ đọc ký tự dùng ở chế độ này được huấn luyện thêm trên ảnh tối và mờ. Đánh giá ở E5.
- **Chế độ nâng cao** (tắt mặc định): chỉnh tham số, làm nặng ánh sáng giả lập để biểu
  diễn E4, hoặc chỉnh thiếu sáng / mờ Gauss / mờ chuyển động để demo E5. Có nút khôi phục mặc định.
- **Ảnh mẫu.** Duyệt tập đánh giá theo tầng, sắp theo U giảm dần.
- **So sánh nhiều phương pháp cạnh nhau**, kèm ảnh trung gian từng bước: ảnh xám,
  nền L̂, phản xạ R̂, nhị phân, ký tự tách được.
- **Làm nặng ánh sáng có kiểm soát** (bóng đổ, đốm lóa, dải bóng) để biểu diễn E4
  trực tiếp khi thuyết trình.
- **Lưu vào bộ tự chụp.** Ảnh đã cắt và nhãn được ghi vào `data/own/` và
  `data/own/labels.csv`. Sau đó chạy `.\run.ps1 prepare` để đưa vào phân tầng.
  Ảnh tự chụp mặc định thuộc tập đánh giá.

## Cấu trúc

```
bienso/              thư viện
  dataset.py         đọc ảnh + nhãn (YOLO / CSV tự gán)
  illumination.py    đo U, Ω ; ước lượng nền (phép đóng / Gauss) ; tạo ánh sáng có kiểm soát cho E4
  binarize.py        baseline Otsu, phương pháp đề xuất, Sauvola, CLAHE
  segment.py         tách ký tự bằng thành phần liên thông (dùng chung cho mọi phương pháp)
  recognize.py       HOG + SVM, ràng buộc định dạng biển VN (dùng chung)
  robust.py          chế độ thực tế: đa phương án tiền xử lý + bỏ phiếu (tối, mờ)
  degrade.py         làm tối / mờ có kiểm soát (E5, tăng cường dữ liệu)
  detect.py          tìm biển trong ảnh toàn cảnh (mô hình dựng sẵn, KHÔNG tính điểm)
  pipeline.py        ghép pipeline, danh sách phương pháp
  metrics.py         Levenshtein, độ chính xác ký tự, recall tách ký tự
scripts/
  prepare_data.py    đo C, phân tầng, chia tập → data/index.csv (tệp mô tả phân tầng)
  train_classifier.py
  tune_dev.py        chọn tham số trên tập phát triển
  e1_challenge.py    E1 chứng cứ thách thức
  e2_params.py       E2 khảo sát tham số + ảnh trung gian
  e3_ablation.py     E3 ablation + so sánh theo tầng
  e4_breakpoint.py   E4 điểm gãy + đối chiếu dự đoán
  e5_dieu_kien_kho.py E5 (mở rộng) thiếu sáng và mờ
  tune_dev_v2.py     kiểm tra phiên bản 2 (bỏ làm mờ sau phép đóng) trên tập phát triển
app.py               giao diện Streamlit
configs/params.json  tham số đã chọn trên tập phát triển
data/index.csv       chỉ mục: id, nhãn, U, K, Ω, tầng, tập (dev/test)
results/             bảng CSV + hình của E1–E4
docs/                tuyên bố thách thức
```

## Ảnh tự chụp: định dạng `data/own/labels.csv`

```
file,line1,line2,x,y,w,h,split,note
own_20261201_101500.png,59X1,23456,,,,,test,bóng mái 16h
```

- `x,y,w,h` là khung biển trong ảnh. Để trống nếu ảnh đã cắt sẵn.
- `split` nhận `test` (mặc định) hoặc `dev`.

**Quy ước gán nhãn.**
- Viết hoa, bỏ dấu `-` và `.`.
- Dòng 1 gồm số tỉnh và seri, ví dụ `59X1`. Dòng 2 là dãy số, ví dụ `23456`.
