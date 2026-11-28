# BÁO CÁO BÀI TẬP LỚN — XỬ LÝ ẢNH VÀ THỊ GIÁC MÁY TÍNH (121036)

# Nhận dạng biển số xe máy Việt Nam dưới ánh sáng không đều: bù chiếu sáng bằng phép đóng hình thái học

**Nhóm:** …  **Thành viên:** …  **Giảng viên:** …

> *Bản nháp. Các số liệu được sinh tự động bởi `scripts/e*.py`. Hình ảnh nằm trong `results/E1..E5/`.*

---

## 1. Đặt vấn đề

### 1.1. Tác vụ và động lực

Hệ thống đọc biển số xe máy được dùng ở bãi giữ xe, cổng trường và trạm kiểm soát.
Những nơi này thường có mái che, cột, cây và đèn pha. Vì vậy ánh sáng trên **bề mặt
một chiếc biển** hiếm khi đều: một nửa biển nằm trong bóng, nửa còn lại dưới nắng,
hoặc một góc biển bị đèn chiếu lóa.

Đề tài giải quyết tác vụ **đọc chuỗi ký tự của biển xe máy 2 dòng** (ví dụ `59-X1 / 234.56`)
từ ảnh biển đã được khoanh vùng. Trọng tâm là một chiều khó duy nhất: **ánh sáng không
đều**.

### 1.2. Tuyên bố thách thức

**A. Bối cảnh và thách thức**

- **Dữ liệu.** Ảnh biển số thật chụp ở bãi xe, lấy từ bộ dữ liệu công khai (Mục 2).
- **Thách thức C.** Cường độ chiếu sáng L(x,y) biến thiên ngay trên bề mặt một biển.
  Cường độ của C được đo bằng U = max/min của mức nền trên lưới 4×4.
- **Kiểu hạn chế F.** Pipeline thông thường gồm ngưỡng Otsu toàn cục, tách ký tự bằng
  thành phần liên thông, rồi nhận dạng. Dưới tác động của C, nó hỏng theo hai cách:
  - nền trong bóng bị coi là mực, làm ký tự dính thành mảng lớn và bị loại;
  - nét chữ ở vùng sáng bị coi là nền, làm ký tự bị mất.

  Biểu hiện quan sát được là chuỗi đọc ra **thiếu ký tự**, có khi mất trọn một dòng
  (Hình E1).
- **Giả định thu hẹp.**
  - *Góc nhìn và tỷ lệ:* biển đã được khoanh vùng và chụp gần chính diện; ảnh được
    chuẩn hóa về chiều cao 160 px.
  - *Biến thiên nội lớp:* chỉ xét biển xe máy dân sự 2 dòng, nền trắng, chữ đen.
  - *Nhiễu và mờ:* không xử lý trong phần lõi. Mục 2.3 kiểm tra rằng độ nét không khác
    nhau giữa các tầng.

**B. Lý thuyết của giải pháp.** Kỹ thuật P ước lượng nền chiếu sáng bằng **phép đóng
hình thái học xám**, rồi chuẩn hóa bằng phép chia R̂ = I/L̂, sau đó áp ngưỡng Otsu trên
R̂. Cơ chế và dự đoán điểm gãy được trình bày ở Mục 5.

**C. Tiêu chí kiểm chứng.**
- Thước đo: tỷ lệ đọc đúng toàn biển (thước đo chính), độ chính xác ký tự, và recall
  của bước tách ký tự. Tất cả được báo cáo theo từng tầng của C.
- Baseline: Otsu toàn cục. Mọi bước khác giống hệt phương pháp đề xuất.

Bản đầy đủ của tuyên bố, được viết **trước** khi chạy thí nghiệm trên tập đánh giá, nằm
ở `docs/TUYEN_BO_THACH_THUC.md`.

## 2. Dữ liệu

### 2.1. Nguồn gốc

Nhóm dùng bộ **Vietnamese License Plate Recognition** [8]. Bộ này gồm ảnh biển số cắt từ
camera ở bãi xe tại Việt Nam, có nhãn từng ký tự kèm khung bao (định dạng YOLO; lớp 0–9
là chữ số, 10–35 là A–Z). Repo không ghi giấy phép sử dụng, nên nhóm chỉ dùng cho mục
đích học tập.

Nhóm lọc các biển xe máy 2 dòng hợp lệ theo định dạng: dòng 1 gồm 2 số, 1 chữ, rồi 1
chữ hoặc số; dòng 2 gồm 4–5 số. Kết quả còn **1.742 biển**.

*(Bổ sung khi có: ảnh nhóm tự chụp, ghi rõ địa điểm, thời gian, thiết bị, đưa vào qua
`app.py` và lưu ở `data/own/labels.csv`.)*

### 2.2. Quy mô và cách chia tập

Bộ dữ liệu được chia 50/50 **theo nội dung biển số**: mọi ảnh của cùng một xe nằm chung
một tập, nhằm tránh rò rỉ ảnh gần trùng. Việc chia có cân bằng theo tầng, dùng seed cố
định.

| Tập | Nhẹ (U<1,15) | Trung bình (1,15≤U<1,40) | Nặng (U≥1,40) | Tổng |
|---|---|---|---|---|
| Phát triển | 482 | 302 | 81 | 865 |
| Đánh giá | 457 | 328 | 92 | 877 |

Tệp mô tả phân tầng là `data/index.csv`, gồm các cột id, nhãn, U, K, Ω, tầng và tập.

### 2.3. Cách C xuất hiện và cách đo

Trên mỗi biển, nhóm lấy hình chữ nhật bao các ký tự tham chiếu và chia thành lưới 4×4.
Trong mỗi ô, *mức nền* là phân vị 70 của các pixel nằm ngoài khung ký tự. Từ đó:

- **U = max/min** của mức nền giữa các ô, đo cường độ của C.
- **K** = nền/mực cục bộ, đo độ tương phản phản xạ. Trung vị trên tập phát triển là 2,5.
- **Ω ước lượng** dùng phân vị mực và nền trên lưới, là chỉ báo nguy cơ chồng lấn.
  Nó không phải tỷ số cực trị pixel thật và không quyết định chắc chắn OCR đúng/sai.

Phiên bản đầu của phép đo dùng cả ảnh cắt. Cách này khiến các biển *nghiêng* có U cao
giả tạo, vì ô ở góc dính vùng tối ngoài biển. Nhóm đã sửa bằng cách chỉ đo trên bề mặt
chứa ký tự.

**Phân tầng:** U < 1,15 là nhẹ, 1,15–1,40 là trung bình, U ≥ 1,40 là nặng. Ngưỡng được
cố định trước khi chạy thí nghiệm.

**Các chiều khó khác được giữ gần như không đổi giữa các tầng** (trung vị trên tập đánh
giá):

| Tầng | Độ nghiêng (độ) | Cỡ ký tự (px) | Độ nét (bất biến ánh sáng) |
|---|---|---|---|
| Nhẹ | 1,50 | 52,9 | 1,63 |
| Trung bình | 1,82 | 52,3 | 1,61 |
| Nặng | 1,93 | 53,2 | 1,65 |

Chỉ số độ nét bất biến ánh sáng được tính bằng phân vị 95 của độ lớn gradient trên ảnh
đã làm phẳng chiếu sáng. Chỉ số này gần như không tương quan với U (Spearman −0,04).

### 2.4. Nhãn tham chiếu

Nhãn ký tự và khung bao có sẵn trong bộ dữ liệu [8]. Nhóm kiểm tra ngẫu nhiên bằng mắt
và đối chiếu ánh xạ lớp. Quy ước gán nhãn: chữ viết hoa, bỏ dấu `-` và `.`; dòng 1 gồm
số tỉnh và seri, dòng 2 là dãy số.

*(Với ảnh tự chụp: nhãn nháp được tạo bằng giao diện, sau đó nhóm kiểm tra lại từng ảnh.)*

## 3. Công trình liên quan

- **Ngưỡng toàn cục Otsu [1].** Phương pháp chọn ngưỡng cực đại hóa phương sai giữa hai
  lớp trên histogram. Nó giả định histogram có hai đỉnh: nền và mực. Giả định này bị phá
  khi L biến thiên, và đó chính là baseline của nhóm.
- **Ngưỡng cục bộ Niblack/Sauvola [2].** Mỗi pixel có ngưỡng riêng, tính từ trung bình và
  độ lệch chuẩn trong một cửa sổ. Phương pháp này xử lý được biến thiên chậm của L, nhưng
  phụ thuộc kích thước cửa sổ. Nhóm dùng Sauvola làm phương pháp tham chiếu.
- **CLAHE [3].** Cân bằng histogram cục bộ có giới hạn tương phản. Nhóm dùng làm tham chiếu.
- **Lọc đồng hình [4].** Mô hình I = L·R. Lấy log để biến thành tổng, lọc thông cao để bỏ
  L. Nhóm **kế thừa** mô hình nhân và phép chuẩn hóa bằng phép chia, nhưng **thay** bộ
  lọc tuyến tính bằng phép toán hình thái học.
- **Trừ nền bằng "rolling ball" và top-hat [5], [6].** Ước lượng nền bằng phép mở/đóng
  với phần tử cấu trúc lớn hơn đối tượng; phổ biến trong ảnh y sinh và ảnh văn bản. Nhóm
  **chuyển** ý tưởng này sang biển số và **sửa** ba điểm:
  - dùng phép **chia** thay cho phép trừ, cho đúng với mô hình nhân;
  - chọn kích thước phần tử cấu trúc s theo **bề rộng nét chữ đo được trên dữ liệu**;
  - suy ra **điều kiện gãy định lượng** rồi kiểm chứng bằng thí nghiệm.
- **Hệ thống ALPR [7].** Pipeline kinh điển gồm khoanh vùng, tách ký tự, nhận dạng; nhị
  phân hóa là khâu nhạy với ánh sáng. Nhóm kế thừa cấu trúc pipeline này. Bộ phân loại
  ký tự dùng HOG [9] + SVM [10].

## 4. Phân tích thách thức (E1)

Baseline Otsu được chạy trên tập đánh giá đã phân tầng (`results/E1/`).

| Tầng | Số ảnh | Đọc đúng cả biển (±KTC95%) | Độ chính xác ký tự | Recall tách ký tự |
|---|---|---|---|---|
| Nhẹ | 457 | 0,705 ± 0,042 | 0,904 | 0,916 |
| Trung bình | 328 | 0,454 ± 0,054 | 0,835 | 0,844 |
| Nặng | 92 | **0,065** ± 0,051 | 0,652 | 0,646 |

![E1 — đường cong](../results/E1/e1_duong_cong.png)

**Đối chiếu chỉ báo Ω ước lượng.** Lý thuyết ở Mục 5 áp dụng cho cực trị pixel thật.
Số liệu dưới đây dùng Ω ước lượng từ phân vị, chỉ kiểm tra sự liên hệ với OCR:

| Ω | ≤0,6 | 0,6–0,8 | 0,8–1,0 | 1,0–1,2 | >1,2 |
|---|---|---|---|---|---|
| Số ảnh | 444 | 333 | 83 | 13 | 4 |
| Đọc đúng | 0,716 | 0,447 | 0,120 | **0,000** | **0,000** |

Không có biển nào với Ω ước lượng > 1 được baseline đọc đúng trong 17 ảnh quan sát.
Xu hướng này hỗ trợ cơ chế chồng lấn nhưng không chứng minh điều kiện cần/đủ cho OCR.
Otsu tối ưu phương sai giữa lớp, không trực tiếp tối ưu sai số pixel hoặc đọc biển,
nên có thể thất bại cả khi vẫn tồn tại một ngưỡng tách lớp tốt hơn.

**Kiểm tra các yếu tố gây nhiễu.**
- Độ nghiêng, cỡ ký tự và độ nét gần như không đổi giữa các tầng (Mục 2.3).
- Tương quan Spearman với độ chính xác ký tự của baseline: U là −0,42, Ω là −0,51, độ
  nghiêng 0,03, cỡ ký tự 0,10.
- Độ nét có ảnh hưởng riêng (0,33), nhưng *độc lập* với U (tương quan riêng phần của U
  khi đã cố định độ nét là −0,43).

Các quan sát này hỗ trợ giả thuyết C đóng góp vào sự sụt giảm theo tầng; chúng chưa
loại bỏ mọi yếu tố gây nhiễu. Can thiệp có kiểm soát E4 bổ sung bằng chứng cơ chế.

**Ảnh thất bại tiêu biểu** (Hình `e1_anh_that_bai.png`). Biển `52U4-9980` có U = 1,54 và
Ω = 1,11. Otsu coi cả nửa trên tối của biển là mực, nên mất toàn bộ ký tự. Với các biển
`59D1-01978`, `52L2-6661` và `85D1-01611`, nền ở góc trên bị tối, các ký tự dòng 1 dính
vào mảng nền tối và bị loại, nên **mất trọn dòng 1**.

![E1 — ảnh thất bại](../results/E1/e1_anh_that_bai.png)

## 5. Cơ sở lý thuyết của giải pháp

### 5.1. Mô hình và điều kiện gãy của baseline

Mô hình tạo ảnh (toán tử điểm, Ch.2): **I(x,y) = L(x,y)·R(x,y)**, với phản xạ của nền
R_nền ≈ 0,8 và của mực R_mực ≈ 0,1–0,2.

Một ngưỡng toàn cục T tách đúng mực khỏi nền khi và chỉ khi
max(L·R_mực) < T < min(L·R_nền). Điều kiện này tương đương **Ω < 1**.

Khi phản xạ mỗi lớp gần hằng số, ta có xấp xỉ Ω ≈ U/K. Đây là giới hạn tách pixel
trong mô hình lý tưởng, không phải ngưỡng gãy chắc chắn của pipeline OCR. Phép đo
thực tế dùng phân vị nên được ký hiệu **Ω ước lượng**.
Trên dữ liệu, K có trung vị khoảng 2,5. Với biển có tương phản kém (K nhỏ), baseline
gãy ngay ở U khoảng 1,3–1,5.

### 5.2. Kỹ thuật P và cơ chế

1. **Ước lượng nền bằng phép đóng xám** (Ch.4 hình thái học, Ch.2 lọc phi tuyến):
   L̂ = (I ⊕ B_s) ⊖ B_s, trong đó B_s là đĩa đường kính s.
   - Phép dãn xám là bộ lọc **MAX**. Nét chữ tối có bề rộng w < s, nên trong mọi cửa sổ
     s×s đều còn pixel nền sáng, và MAX sẽ xóa nét chữ.
   - Phép co (**MIN**) đưa biên của vùng sáng về đúng chỗ. Nhờ đó các bước nhảy của L có
     kích thước lớn hơn s, như mép bóng đổ, được **giữ nguyên**.
   - Kết quả: L̂ ≈ L·R_nền.
2. **Chuẩn hóa bằng phép chia:** R̂ = I/L̂ ≈ R/R_nền. Đại lượng này **không còn phụ
   thuộc L**: nền xấp xỉ 1, mực xấp xỉ 1/K ở *mọi* vị trí. Điều kiện Ω < 1 được khôi phục
   trên R̂, nên một ngưỡng Otsu toàn cục trên R̂ lại có nghĩa. Nhóm dùng phép chia chứ
   không dùng phép trừ vì mô hình là phép nhân: log I = log L + log R.
3. **So với lọc đồng hình tuyến tính** (L̂ = G_σ * I):
   - bộ lọc Gauss lấy *trung bình* cả nét chữ tối, nên L̂ bị kéo xuống quanh chữ và
     tương phản giảm;
   - bộ lọc Gauss làm nhòe mép bóng.

   Phép đóng là phép phi tuyến kiểu MAX/MIN, nên tránh được cả hai vấn đề.

### 5.3. Vị trí trên thang tính mới

Nhóm tự đánh giá ở **mức 2–3**:
- *Kết hợp:* mô hình nhân của lọc đồng hình [4] với bộ ước lượng nền hình thái học [5].
- *Chuyển ngữ cảnh:* từ ảnh y sinh và ảnh văn bản sang biển số, kèm lập luận cơ chế
  vì sao phù hợp với C.
- *Có suy dẫn định lượng dự đoán trước* các điểm gãy (Mục 5.4), rồi kiểm chứng bằng E2
  và E4.

### 5.4. Dự đoán điểm gãy (viết trước thí nghiệm)

| Mã | Điều kiện | Dự đoán |
|---|---|---|
| D1 | Dữ liệu thật | Baseline gãy khi Ω ≥ 1 |
| D2 | Bóng mép sắc, hệ số suy giảm a | Baseline gãy khi a < 1/K. P gãy khi a < 3σ_eff/(I_nền − I_mực), tức tương phản chìm dưới sàn nhiễu |
| D3 | Đốm lóa, khuếch đại g | Baseline gãy khi g > K. P gãy khi g > T_R·255/I_mực, vì nền bão hòa ở 255 nên L̂ bị chặn |
| D4 | Dải bóng bề rộng w | P gãy khi w < s, vì phép đóng coi dải tối hẹp như một nét chữ |
| D5 | Kích thước s | P sụp khi s < bề rộng nét chữ w, và suy giảm khi s quá lớn |

## 6. Phương pháp

Pipeline gồm các bước sau. Mọi bước, trừ bước 2, đều **dùng chung** cho mọi phương pháp
được so sánh.

1. **Chuẩn hóa:** ảnh xám, chiều cao 160 px. Mọi tham số hình học được tính theo đơn vị H.
2. **Nhị phân hóa:** đây là *bước duy nhất khác nhau* giữa các phương pháp.
   - Baseline: Otsu trên I.
   - P: L̂ = close(I, s) với s = 0,20·H = 33 px, rồi R̂ = I/L̂, rồi Otsu trên R̂.
3. **Tách ký tự** (Ch.4): thành phần liên thông 8-lân cận; lọc lỏng; chia 2 dòng theo
   khoảng trống lớn nhất trên trục y; **gộp mảnh vỡ chồng nhau theo trục x *trước khi*
   lọc theo chiều cao**, để ký tự bị đứt nét không bị loại; lọc theo hình học ký tự; tách
   ký tự dính tại cực tiểu của hình chiếu dọc. Ký tự đầu hoặc cuối dòng của biển nghiêng
   vẫn được giữ.

   Các quyết định thiết kế đều được thử trên tập phát triển. *Mặt nạ bề mặt biển* và
   *tách ký tự dính mép bằng phép mở* làm kết quả giảm, nên đã bị loại.
4. **Nhận dạng** (Ch.3, Ch.5): đặc trưng HOG (9 hướng, ô 6×6) trên ký tự nhị phân
   chuẩn hóa 24×48, phân loại bằng SVM nhân RBF.
   - Bộ phân loại được huấn luyện **một lần** trên 22.566 mẫu ký tự của tập phát triển.
     Mỗi ký tự được nhị phân hóa *cục bộ* trong khung của nó, nên không thiên vị phương
     pháp nào. Đánh giá nội bộ được sửa sang chia theo nội dung biển, giữ toàn bộ
     mẫu tăng cường của cùng biển trong một phía. Điểm kiểm tra sạch sau sửa là 96,93%;
     không dùng lại điểm 99,6% của phép chia ngẫu nhiên từng mẫu tăng cường trước đây.
   - **Ràng buộc định dạng biển VN:** vị trí 1–2 là số, vị trí 3 là chữ cái, dòng 2 toàn
     số.
5. **Khoanh vùng biển trong ảnh toàn cảnh** (chỉ có trong giao diện): dùng mô hình dựng
   sẵn SSD-MobileNet [8], **không tính điểm** theo Mục 5 của đề. Mọi thí nghiệm chạy trên
   ảnh biển đã cắt sẵn.

## 7. Thiết lập thực nghiệm

- **Tập phát triển:** 865 biển, dùng để huấn luyện bộ phân loại và chọn *mọi* tham số.
  Việc chọn tham số dùng tập con phân tầng, tối đa 110 biển mỗi tầng, với mục tiêu là
  trung bình đều tỷ lệ đọc đúng của 3 tầng.
- **Tập đánh giá cũ:** 877 biển. E4 đã được dùng chẩn đoán và sửa v1 thành v2,
  vì vậy kết quả v2 trên tập này có tính khám phá, chưa phải đánh giá mù độc lập.
- **Phương pháp tham chiếu** cũng được chọn tham số với cùng ngân sách:
  - Sauvola: cửa sổ 0,25·H, k = 0,2.
  - CLAHE: clip 2, lưới 4×4.
  - Biến thể lọc Gauss: σ = 0,08·H, ngưỡng 0,8 trên R̂.
- **Hai phiên bản của P:**
  - v1: s = 0,15·H, có làm trơn Gauss σ = s/6 sau phép đóng. Đây là bản dùng khi viết
    các dự đoán.
  - v2: s = 0,20·H, bỏ bước làm trơn. Bản này được chọn sau chẩn đoán ở E4, và được
    kiểm tra lại trên tập phát triển (Mục 9).
- **Tái tạo:** `.\run.ps1 setup`, rồi `.\run.ps1 all`.

## 8. Kết quả

### 8.1. So sánh theo tầng và ablation (E3)

Bảng dưới là tỷ lệ đọc đúng cả biển trên tập đánh giá. Độ chính xác ký tự nằm trong
ngoặc.

| Phương pháp | Nhẹ (457) | Trung bình (328) | Nặng (92) | Toàn tập |
|---|---:|---:|---:|---:|
| Baseline Otsu | 0.705 (0.904) | 0.454 (0.835) | 0.065 (0.652) | 0.544 |
| Nền Gauss + chia | 0.792 (0.954) | 0.713 (0.946) | 0.511 (0.880) | 0.733 |
| CLAHE + Otsu | 0.764 (0.959) | 0.515 (0.885) | 0.228 (0.750) | 0.615 |
| Sauvola | 0.829 (0.971) | 0.723 (0.947) | 0.457 (0.847) | 0.750 |
| Đề xuất v1 | 0.764 (0.949) | 0.695 (0.938) | 0.587 (0.905) | 0.719 |
| Đề xuất v2 | 0.783 (0.951) | 0.698 (0.940) | 0.543 (0.878) | 0.726 |
| Bù sáng + Sauvola | 0.827 (0.970) | 0.704 (0.945) | 0.630 (0.921) | 0.761 |
| P v2 bỏ định dạng | 0.770 (0.954) | 0.668 (0.940) | 0.511 (0.898) | 0.705 |

Khoảng tin cậy 95% của tầng nặng là khoảng ±0,10, vì tầng này chỉ có 92 ảnh.

![E3](../results/E3/e3_theo_tang.png)

**Ablation: gỡ thành phần xử lý C.** Khi bỏ L̂ và phép chia, giữ nguyên mọi bước khác,
phương pháp trở về đúng baseline. Tầng nặng tụt từ 0,543 xuống **0,065**. Kiểm định
McNemar trên từng cặp biển:

| Tầng | P đúng, baseline sai | Baseline đúng, P sai | p |
|---|---|---|---|
| Nhẹ | 56 | 20 | 4·10⁻⁵ |
| Trung bình | 96 | 16 | 4·10⁻¹⁵ |
| Nặng | 45 | 1 | 1·10⁻¹² |

Kết quả hỗ trợ đóng góp của thành phần xử lý C. Kiểm định McNemar ở bảng trên
coi từng ảnh là độc lập, trong khi dữ liệu có nhiều ảnh cùng biển, nên p-value
này chỉ mang tính tham khảo. CI bootstrap theo cụm nội dung biển và CI chênh lệch
cặp được bổ sung trong `e3_cluster_ci95.csv` và `e3_paired_cluster.csv`.

**Đọc kết quả:**
1. P giảm ít hơn baseline và Sauvola: từ tầng nhẹ sang tầng nặng giảm 0,24 (v2) hoặc
   0,18 (v1), so với 0,37 của Sauvola và 0,64 của baseline. Bản mở rộng **bù sáng +
   Sauvola** đạt 0,630 ở tầng nặng và 0,761 toàn tập, so với 0,543 và 0,726 của v2.
   Đây là chênh lệch quan sát được; CI chênh lệch cặp theo cụm biển nằm trong
   `results/E3/e3_paired_cluster.csv`, không suy ý nghĩa thống kê từ thứ hạng.
2. **Sauvola tốt hơn P ở tầng nhẹ và trung bình.** Lý do là ngưỡng cục bộ còn thích
   nghi với tương phản cục bộ (K thay đổi theo vị trí), trong khi P dùng một ngưỡng duy
   nhất trên R̂.
3. Trên dữ liệu thật, khác biệt giữa phép đóng và lọc Gauss ở tầng nặng (0,543 so với
   0,511) **nằm trong khoảng tin cậy**. Lợi thế cơ chế của phép đóng chỉ thể hiện rõ dưới
   bóng có **mép sắc** (E4). Dữ liệu thật ở bãi xe chủ yếu có chênh sáng biến thiên chậm.

### 8.2. Khảo sát tham số (E2)

Khảo sát được chạy trên tập con phân tầng của **tập phát triển** (301 ảnh: 110 nhẹ,
110 trung bình, 81 nặng). Tập đánh
giá không được dùng để chọn bất kỳ tham số nào.

**Kích thước phần tử cấu trúc s (kiểm chứng dự đoán D5).** Bề rộng nét chữ được đo bằng
2 × biến đổi khoảng cách trên khung xương của ký tự: trung vị 7,6 px, p95 là **9,3 px**.
Từ đó, dự đoán trước khi chạy là s phải lớn hơn khoảng 9,3 px.

| s (px) | 3 | 7 | 11 | 17 | 25 | **33** | 49 | 73 |
|---|---|---|---|---|---|---|---|---|
| Nhẹ | 0,00 | 0,31 | 0,56 | 0,74 | 0,75 | **0,79** | 0,79 | 0,77 |
| Trung bình | 0,00 | 0,15 | 0,46 | 0,66 | 0,78 | **0,75** | 0,71 | 0,63 |
| Nặng | 0,00 | 0,17 | 0,42 | 0,52 | 0,59 | **0,60** | 0,57 | 0,33 |

![E2](../results/E2/e2_khao_sat_s.png)

**Nhận xét theo lý thuyết.**
- Với s ≤ 7 px (nhỏ hơn bề rộng nét chữ), phép đóng không xóa hết nét, nên L̂ còn chứa
  chữ. Khi đó R̂ = I/L̂ ≈ 1 trên cả nét chữ, và chữ "biến mất". Kết quả sụp về 0, **đúng
  như dự đoán**.
- Kết quả tăng nhanh khi s vượt ngưỡng nét chữ, rồi ổn định trong khoảng 25–49 px.
- Khi s quá lớn (73 px), L̂ quá trơn và không theo kịp biến thiên của L. Tầng nặng giảm
  mạnh, từ 0,60 xuống 0,33, còn tầng nhẹ gần như không đổi. Tầng nhẹ không đổi vì khi L
  gần đều thì độ trơn của L̂ không còn quan trọng.

**Ngưỡng trên R̂.** Nhóm so sánh ngưỡng Otsu với ngưỡng cố định 0,5 / 0,65 / 0,8 / 0,9.
Otsu đạt 0,728, tốt nhất. Ngưỡng cố định tốt nhất là 0,65, đạt 0,688. Lý do là K thay đổi
giữa các biển, khoảng 1,7–4, nên vị trí của đỉnh mực trên R̂ (≈ 1/K) cũng dịch theo, và
Otsu thích nghi được với điều đó.

**Cửa sổ Sauvola (tham chiếu).** Nhóm thử các cửa sổ 0,10 / 0,25 / 0,40 / 0,60 H, cho kết
quả 0,568 / **0,757** / 0,701 / 0,645. Cửa sổ nhỏ làm vỡ nét. Cửa sổ lớn suy biến dần về
ngưỡng toàn cục: tầng nặng chỉ còn 0,32 ở cửa sổ 0,60 H.

**Ảnh trung gian.** Hình `e2_anh_trung_gian.png` cho thấy rõ cơ chế. Với biến thể lọc
Gauss, nền ước lượng **bị kéo tối ngay tại vị trí các ký tự**, vì bộ lọc tuyến tính lấy
trung bình cả nét mực. Với phép đóng, nền ước lượng là một mặt sáng liền và không chứa
chữ. Hình `e2_anh_theo_s.png` so sánh trực quan ba giá trị s.

![E2 — ảnh trung gian](../results/E2/e2_anh_trung_gian.png)

### 8.3. Điểm gãy (E4)

**Thiết lập.** Nhóm lấy 60 biển ở tầng nhẹ của tập đánh giá mà cả baseline lẫn P đều
đọc đúng. Mọi thất bại xảy ra sau đó vì vậy chỉ do C gây ra.

Ánh sáng được thay đổi trên chính ảnh thật theo công thức I' = clip(round(I·F + n)),
với n ~ N(0, σ=2). Công thức này giữ lại lượng tử hóa 8 bit, hiện tượng bão hòa ở 255 và
nhiễu cảm biến.

Điểm gãy được **dự đoán riêng cho từng biển**, từ I_mực, I_nền và T_R đo trên ảnh chưa
bị can thiệp, theo các công thức ở Mục 5.4.

![E4](../results/E4/e4_duong_cong_gay.png)

| Kịch bản | Phương pháp | Gãy dự đoán (trung vị) | Gãy quan sát (trung vị) | Spearman dự đoán–quan sát |
|---|---|---|---|---|
| A. Bóng mép sắc (a ↓) | Baseline | 0,37 | 0,60 | 0,33 |
| | P v1 | 0,043 | 0,18 | 0,34 |
| | **P v2** | **0,043** | **0,05** | 0,38 |
| B. Đốm lóa (g ↑) | Baseline | 2,61 | 2,0 | **0,79** |
| | P v2 | **1,93** | **2,0** | **0,76** |
| C. Dải bóng (w = bề rộng phục hồi) | Baseline, Gauss, Sauvola, P v1 | — | không phục hồi | — |
| | **P v2** | **33 px (= s)** | **36 px** | — |

**Đối chiếu với dự đoán.**

- **D2 (bóng mép sắc) đúng với v2.**
  - P v2 trụ đến a = 0,12, khi đó vẫn đọc đúng 83% số biển. Nó gãy ở a ≈ 0,05, rất gần
    sàn nhiễu dự đoán là 0,043.
  - Baseline gãy *sớm hơn* giới hạn 1/K (0,6 so với 0,37). Lý do là Ω < 1 chỉ là điều
    kiện *cần*; Otsu không đặt ngưỡng tối ưu, nên gãy trước khi chạm giới hạn đó.
  - Sauvola và biến thể lọc Gauss đều gãy ở khoảng a ≈ 0,45. Đây là bằng chứng trực tiếp
    rằng **tính phi tuyến MAX/MIN của phép đóng là thứ tạo ra khác biệt** dưới bóng có mép
    sắc.
- **D3 (lóa) đúng, kể cả kết luận bất lợi cho P.** Lý thuyết dự đoán P gãy ở g ≈ 1,9, sớm
  hơn hoặc ngang baseline ở 2,6. Lý do: khi nền vùng lóa bão hòa ở 255, L̂ bị chặn, nên
  R̂ của mực = g·I_mực/255 vượt ngưỡng T_R. Thông tin **đã mất trước khi đến bước bù sáng**,
  nên không phép chia nào khôi phục được. Quan sát cho thấy cả bốn phương pháp đều gãy ở
  g ≈ 2. Tương quan Spearman 0,76 giữa điểm gãy dự đoán và điểm gãy quan sát theo từng
  biển cho thấy công thức nắm đúng cơ chế.
- **D4 (dải bóng) sai với v1, đúng với v2.** P v2 thất bại với mọi dải hẹp hơn s và phục
  hồi từ w = 36 px, sát với s = 33 px. Phép đóng chỉ "nhìn thấy" bóng có kích thước lớn hơn
  phần tử cấu trúc. Mọi phương pháp còn lại đều không bao giờ phục hồi.

![E4 — minh họa](../results/E4/e4_minh_hoa.png)

### 8.4. Mở rộng: thiếu sáng và mờ (E5)

Đánh giá trên **60 ảnh test cũ**, lấy tối đa 20 ảnh/tầng, gồm 60 nội dung biển khác nhau.
Mỗi ảnh được kiểm tra ở 10 điều kiện. Bốn điều kiện có nhiễu chạy 2 seed độc lập
theo ID/lượt lặp; các điều kiện còn lại chạy một lần. Mọi phương pháp nhận cùng
ảnh suy giảm. Seed không được coi là ảnh độc lập; khoảng tin cậy bootstrap 2.000
lượt giữ toàn bộ ảnh của cùng nội dung biển trong một cụm.

Bảng dưới là **tỷ lệ đọc đúng toàn biển**, không phải độ chính xác ký tự.

| Điều kiện | Otsu | P lõi | Sauvola | Bù sáng + Sauvola | Chế độ thực tế [CI 95%] |
|---|---:|---:|---:|---:|---:|
| Gốc | 41.7% | 71.7% | 65.0% | 73.3% | 80.0% [70.0%; 90.0%] |
| Tối ×0.30 | 38.3% | 63.3% | 63.3% | 69.2% | 79.2% [69.2%; 88.3%] |
| Tối ×0.15 | 29.2% | 43.3% | 48.3% | 48.3% | 76.7% [66.6%; 85.8%] |
| Tối ×0.08 | 10.0% | 15.0% | 15.0% | 9.2% | 50.8% [39.2%; 62.5%] |
| Gauss σ=1.5 | 28.3% | 66.7% | 68.3% | 73.3% | 78.3% [68.3%; 88.3%] |
| Gauss σ=2.5 | 21.7% | 56.7% | 55.0% | 65.0% | 76.7% [66.7%; 86.7%] |
| Gauss σ=3.5 | 3.3% | 45.0% | 35.0% | 36.7% | 66.7% [55.0%; 78.3%] |
| Chuyển động 9px | 21.7% | 53.3% | 51.7% | 58.3% | 73.3% [61.7%; 83.3%] |
| Chuyển động 15px | 0.0% | 0.0% | 1.7% | 0.0% | 11.7% [5.0%; 20.0%] |
| Tối ×0.2 + Gauss σ=2 | 22.5% | 45.0% | 43.3% | 52.5% | 71.7% [60.8%; 81.7%] |

![E5 — thiếu sáng và mờ](../results/E5/e5_dieu_kien_kho.png)

![E5 — ca cải thiện và thất bại](../results/E5/e5_examples.png)

**Chọn cấu hình.** Sáu cấu hình bù sáng + Sauvola được khảo sát trên 45 ảnh dev
với bốn điều kiện. Ba cấu hình bỏ phiếu được so sánh trên 24 ảnh dev
với năm điều kiện. Mục tiêu là trung bình đều exact qua tầng và điều kiện.
Cấu hình khóa là `legacy`. Điểm dev: compact: 69.2%; hybrid: 72.5%; legacy: 72.5%.
Khi hòa điểm ưu tiên cấu hình ít nhánh hơn. Bản lai được giữ làm phương
pháp so sánh, không khẳng định nó tốt hơn trong mọi điều kiện.

**Ablation E5.** `proposed_augmented` giữ nguyên P lõi và thay riêng classifier
để đo ảnh hưởng tăng cường dữ liệu; `robust_legacy` và `robust` dùng cùng bộ
phân loại tăng cường, giúp đối chiếu cấu hình bỏ phiếu đã chọn.

**Dữ liệu kiểm tra.** Đây là tối/mờ giả lập trên ảnh biển thật đã cắt, không phải
thử nghiệm thu nhận ảnh ban đêm hoặc mờ chuyển động thật. Test cũ đã được dùng
chẩn đoán v1→v2; chưa có tập ảnh mới để xác nhận mù. Các số ở đây là đánh giá
mở rộng trên test cũ, không phải chứng minh tối ưu toàn cục.

CSV theo ảnh/seed, phân tầng, CI và chênh lệch cặp nằm trong `results/E5/`.
`metadata.json` lưu cấu hình và SHA-256 mô hình. Thời gian robust trong CSV là
thời gian pool ứng viên dùng chung khi chạy nhiều worker, không phải latency
của cấu hình triển khai riêng.

### 8.5. Mở rộng ứng dụng: biển ô tô một dòng và hai dòng

Phạm vi E1–E5 phía trên vẫn là xe máy. Ứng dụng được mở rộng để đọc cả ô tô:
seri như `73A` hoặc `51LD`, dãy số 4–5 ký tự; biển dài một dòng và biển vuông hai dòng.
Biển một dòng dùng bước tách riêng, ước lượng bề rộng ký tự từ các thành phần ảnh
thay vì dùng tỷ lệ nét của biển xe máy. Nhánh phối cảnh chỉ thử khi tìm được tứ giác
nền biển đủ lớn, lồi và có độ nghiêng đáng kể; không dùng nhãn ký tự để nắn ảnh.

Từ nguồn YOLO hiện có lọc được 490 ảnh phù hợp cấu trúc ô tô: 357 train, 84 dev,
49 test. Chia nhóm theo nội dung biển bằng SHA-256 với seed cố định, mọi ảnh cùng
biển nằm cùng phía. Test gồm 49 ảnh nhưng chỉ 15 nội dung biển khác nhau; CI bootstrap
theo nhóm biển. Trong toàn bộ 490 ảnh chỉ có hai biển hai dòng, nên chưa thể suy ra
độ chính xác tổng quát cho ô tô hai dòng. Có thể chọn loại xe và bố cục thủ công
trong ứng dụng khi chế độ tự động chọn sai.

Bộ ký tự ô tô riêng được huấn luyện từ 11.396 mẫu car-train có tăng cường và 2.878
mẫu từ dev xe máy để bổ sung các lớp chữ ít gặp. Mọi nội dung car-dev/car-test và
test xe máy được loại khỏi phần bổ sung. Điểm ký tự trên crop tham chiếu car-dev
là 99,70%; đây không phải tỷ lệ đọc đúng toàn biển. Tập test đã được dùng chẩn đoán
lỗi tách ký tự quá rộng và thiếu độ phủ lớp chữ trong quá trình mở rộng; các kết
quả dưới là kiểm tra phát triển, chưa phải một lần xác nhận mù độc lập.

| Điều kiện trên 49 ảnh test ô tô | Exact chế độ thực tế | Độ chính xác ký tự |
|---|---:|---:|
| Ảnh gốc | 81,6% | 93,0% |
| Giảm sáng ×0,15, nhiễu σ=3 | 81,6% | 93,0% |
| Mờ Gauss σ=2,5 | 81,6% | 93,0% |

Không kết luận giảm sáng/mờ giúp nhận dạng tốt hơn từ chênh lệch nhỏ này; mẫu nhỏ,
ảnh cùng biển có tương quan và CI chồng lấn rộng. Kết quả từng ảnh, CI, mô hình
và chỉ mục nằm trong `results/cars/` và `data/car_index.csv`.

**Ảnh người dùng trong thư mục `ảnh`.** Ảnh `image.png` chứa hai xe máy ban đêm.
Luồng detector → crop → OCR
đọc đúng `17B3–49036`; biển còn lại đọc `89L1–2389`, thiếu ký tự cuối so với nội
dung nhìn thấy `89L1–23895`. Đây là ca thất bại được giữ lại, không đưa vào train
hoặc tự sửa chuỗi theo nhãn. Kết quả tái chạy lưu ở `results/uploads/predictions.json`.

Ảnh ô tô `Screenshot 2026-11-28 115144.png` được bổ sung sau đó. Phiên bản bỏ
phiếu cũ đọc `73H–14953`, mặc dù Otsu và Sauvola trên ảnh gốc đều đọc đúng A.
Hai kích thước kernel của cùng phép đóng tạo các lỗi tương quan nhưng được tính
thành nhiều phiếu, làm kết quả sai lấn át. Bản sửa thêm Otsu vào ứng viên ô tô,
gộp ảnh nhị phân trùng nhau, cân bằng theo họ thuật toán và thử ưu tiên đồng thuận
giữa hai họ độc lập trên ảnh gốc. Trong ba chính sách được kiểm tra trên 84 ảnh
car-dev, bốn điều kiện, `car_raw_consensus` đạt điểm cân bằng theo biển 81,64%,
so với 80,77% của chính sách cũ. Chọn cấu hình bằng dev; ảnh lỗi chỉ dùng chẩn đoán
và kiểm tra hồi quy. Bản sửa đọc đúng `73A–14953` trên chính ảnh bổ sung đó.

## 9. Thảo luận

### 9.1. Đối chiếu với lý thuyết ở Mục 5

| Dự đoán | Kết quả | Giải thích |
|---|---|---|
| D1: nguy cơ gãy khi Ω cao | **Phù hợp quan sát** | 0/17 ảnh có Ω ước lượng > 1 đọc đúng; phân vị không phải cực trị thật, không suy ra điều kiện cần/đủ OCR. |
| D2: P gãy ở sàn nhiễu (a ≈ 0,04) | **Sai với v1, đúng với v2** | Xem 9.2 |
| D3: P gãy khi lóa vượt T_R·255/I_mực | **Đúng**, kể cả kết luận bất lợi cho P | Bão hòa làm mất thông tin trước bước bù sáng |
| D4: dải bóng chỉ được bù khi w > s | **Sai với v1, đúng với v2** | Xem 9.2 |
| D5: P sụp khi s < bề rộng nét | **Đúng** | s ≤ 7 px cho tỷ lệ đọc đúng 0–0,3 |

### 9.2. Một dự đoán sai và chẩn đoán của nó

Phiên bản 1 có thêm bước làm trơn Gauss sau phép đóng. Mục đích của bước này là xóa dạng
"khối" do phần tử cấu trúc để lại, một quyết định thẩm mỹ chưa được kiểm chứng.

E4 cho thấy hai lệch lạc so với dự đoán:
- trong kịch bản bóng đổ, v1 gãy ở a ≈ 0,18 thay vì 0,04;
- trong kịch bản dải bóng, v1 không bao giờ phục hồi, dù dải rộng hơn s.

Ảnh nhị phân cho thấy *mép* bóng hiện thành **một đường mực mảnh** nối liền các ký tự.
Nguyên nhân: bước làm trơn làm nhòe bước nhảy của L̂ qua mép bóng, nên ở phía tối của
mép, L̂ lớn hơn L thật, R̂ = I/L̂ thấp và bị coi là mực. Nói cách khác, bước này đi ngược
đúng tính chất "giữ mép" mà lập luận cơ chế dựa vào.

Khi bỏ bước làm trơn (v2), D2 và D4 đều đúng.

Trên **tập phát triển**, v1 và v2 cho kết quả gần nhau (0,723 so với 0,717).
Tuy nhiên, sửa thiết kế xuất phát từ chẩn đoán E4 trên ảnh test, nên không được coi
test cũ là một lần xác nhận mù của v2. Trên **tập đánh giá cũ**, v2
nhỉnh hơn ở tầng nhẹ (0,783 so với 0,764) và kém hơn ở tầng nặng (0,543 so với 0,587). Cả
hai chênh lệch đều nằm trong khoảng tin cậy.

**Bài học:** mọi bước "phụ" trong pipeline đều phải được kiểm tra xem có phá giả thiết cơ
chế hay không.

### 9.3. Giả định nào giữ vững, giả định nào yếu nhất

**Giữ vững.**
- *Mô hình nhân I = L·R:* phép chia khôi phục được điều kiện Ω < 1, theo E1 và E3.
- *Nét chữ hẹp hơn s:* bề rộng nét chữ có p95 = 9,3 px, nhỏ hơn nhiều so với s = 33 px.

**Yếu nhất: "sau khi bù sáng, một ngưỡng toàn cục là đủ".** Giả định này ngầm cho rằng
độ tương phản phản xạ K là hằng số trên cả biển. Thực tế, K thay đổi do bụi bẩn, sơn chữ
bị mòn và nét dập nổi.

Đây chính là lý do **Sauvola thắng P ở tầng nhẹ và trung bình**: ngưỡng cục bộ thích nghi
được với K cục bộ. Nhưng Sauvola thua P ở tầng nặng và trong E4, vì cửa sổ của nó không
phân biệt được "bóng" với "chữ".

Kết hợp **bù sáng bằng phép đóng rồi dùng Sauvola trên R̂** đã được kiểm tra bổ sung
ở E3/E5. Tham số chọn trên dev; kết quả E3 toàn tập là 0,761, cao hơn mức 0,726 của
P lõi. Không suy ra rằng bản lai tốt hơn ở mọi điều kiện: ở tầng trung bình, Sauvola
trực tiếp vẫn nhỉnh hơn (0,723 so với 0,704).

**Nới lỏng giả định "không bão hòa"** (lóa, E4-B): mọi phương pháp dựa trên ảnh 8 bit đều
gãy ở g ≈ 2. Cần xử lý ở tầng thu nhận ảnh, ví dụ giảm phơi sáng hoặc HDR.

**Nới lỏng giả định "biển chính diện"**: phép đo U bị nhiễm bởi vùng ngoài biển (Mục 2.3),
và bước tách ký tự mất ký tự ở đầu dòng.

**Nới lỏng giả định "đủ sáng, đủ nét"**: xem E5.

### 9.4. Hạn chế của đánh giá

- Bộ dữ liệu công khai chỉ chứa C ở mức vừa phải. Tầng nặng chỉ có 92 ảnh, nên khoảng tin
  cậy rộng (±0,10).
- E4 dùng ánh sáng *giả lập* trên ảnh thật. Bóng thật còn có vùng nửa tối và ánh sáng màu.
- Mô hình I = L·R là xấp xỉ trên ảnh xám 8 bit đã qua xử lý camera; gamma, nén và
  phản xạ gương không được mô hình hóa đầy đủ. Nhân mức xám trong E4/E5 chưa tương
  đương một phép thay đổi chiếu sáng vật lý có hiệu chuẩn.
- Cần bổ sung ảnh nhóm tự chụp ở điều kiện bóng đổ thật, theo quy trình ở README.

## 10. Kết luận

1. **Ánh sáng không đều là thách thức thật và đo được.**
   - Baseline Otsu giảm từ 0,705 xuống 0,065 tỷ lệ đọc đúng khi U tăng.
   - Ω ước lượng cao đi kèm baseline kém; kết quả hỗ trợ cơ chế chồng lấn mức xám.
   - Các chiều khó khác được giữ gần như không đổi giữa các tầng.
2. **Bù sáng bằng phép đóng hình thái học kết hợp phép chia** khôi phục điều kiện tồn tại
   ngưỡng toàn cục.
   - Tầng nặng tăng từ 0,065 lên 0,54–0,59; bản lai đạt 0,630.
   - Ablation xác nhận thành phần này chịu lực.
   - P có đường cong suy giảm phẳng nhất trong các phương pháp được thử.
3. **Lý thuyết dự đoán gần các điểm gãy trung vị**: sàn nhiễu a ≈ 0,04, bão hòa khi lóa
   g ≈ 1,9, dải bóng phục hồi khi w > s, và s phải lớn hơn bề rộng nét chữ. Một dự đoán sai
   ban đầu đã dẫn tới việc phát hiện và sửa một lỗi thiết kế.
4. **Giới hạn.**
   - Lóa sáng gây bão hòa.
   - Biến thiên tương phản cục bộ: ở đây Sauvola tốt hơn.
   - Mờ chuyển động mạnh.

**Hướng mở rộng:**
- Mở rộng kiểm chứng ngưỡng cục bộ trên R̂ bằng tập ảnh mới chưa dùng để thiết kế.
- Chọn s thích nghi theo bề rộng nét đo trên từng biển.
- Giải chập (Wiener) cho mờ chuyển động.
- Bổ sung dữ liệu tự chụp ban đêm và ảnh có bóng thật.

## 11. Phụ lục

**Bảng phân công** (nhóm tự điền):

| Thành viên | Công việc |
|---|---|
| … | … |

**Các tệp kết quả:** `results/E1..E5/*.csv`, `*.png`. Chỉ mục dữ liệu: `data/index.csv`.
Tham số đã chọn: `configs/params.json`.

## 12. Tài liệu tham khảo

[1] N. Otsu, "A threshold selection method from gray-level histograms," *IEEE Trans. Syst., Man, Cybern.*, vol. SMC-9, no. 1, pp. 62–66, Jan. 1979.

[2] J. Sauvola and M. Pietikäinen, "Adaptive document image binarization," *Pattern Recognit.*, vol. 33, no. 2, pp. 225–236, 2000.

[3] K. Zuiderveld, "Contrast limited adaptive histogram equalization," in *Graphics Gems IV*, P. S. Heckbert, Ed. San Diego, CA, USA: Academic Press, 1994, pp. 474–485.

[4] A. V. Oppenheim, R. W. Schafer, and T. G. Stockham, "Nonlinear filtering of multiplied and convolved signals," *Proc. IEEE*, vol. 56, no. 8, pp. 1264–1291, Aug. 1968.

[5] S. R. Sternberg, "Biomedical image processing," *Computer*, vol. 16, no. 1, pp. 22–34, Jan. 1983.

[6] P. Soille, *Morphological Image Analysis: Principles and Applications*, 2nd ed. Berlin, Germany: Springer, 2003.

[7] S. Du, M. Ibrahim, M. Shehata, and W. Badawy, "Automatic license plate recognition (ALPR): A state-of-the-art review," *IEEE Trans. Circuits Syst. Video Technol.*, vol. 23, no. 2, pp. 311–325, Feb. 2013.

[8] winter2897, "Real-time Auto License Plate Recognition with Jetson Nano," GitHub repository, 2020. [Online]. Available: https://github.com/winter2897/Real-time-Auto-License-Plate-Recognition-with-Jetson-Nano

[9] N. Dalal and B. Triggs, "Histograms of oriented gradients for human detection," in *Proc. IEEE Conf. Comput. Vis. Pattern Recognit. (CVPR)*, 2005, pp. 886–893.

[10] C. Cortes and V. Vapnik, "Support-vector networks," *Mach. Learn.*, vol. 20, no. 3, pp. 273–297, 1995.

[11] R. Szeliski, *Computer Vision: Algorithms and Applications*, 2nd ed. Cham, Switzerland: Springer, 2022.
