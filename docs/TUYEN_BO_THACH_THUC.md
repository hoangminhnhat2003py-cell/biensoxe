# Tuyên bố thách thức

**Đề tài:** Nhận dạng biển số xe máy Việt Nam (2 dòng) dưới ánh sáng không đều
**Môn:** Xử lý ảnh và Thị giác máy tính (121036)

> Tài liệu này được viết **trước** khi chạy E1–E4 trên tập đánh giá. Các con số dự
> đoán ở mục B được tính từ tập phát triển hoặc từ công thức. Kết quả thực nghiệm
> được đối chiếu với các dự đoán này trong báo cáo, kể cả khi dự đoán sai.

---

## A. Bối cảnh và thách thức

**Tác vụ.** Đọc chuỗi ký tự trên biển số xe máy 2 dòng, ví dụ `59-X1 / 234.56`, từ
ảnh biển đã được khoanh vùng. Hệ thống này phục vụ bãi giữ xe tự động, cổng trường
và trạm kiểm soát. Các nơi này thường có mái che, cột hoặc đèn pha, nên ánh sáng trên
biển hiếm khi đều.

**Dữ liệu.**
- *Bộ phát triển và đánh giá chính:* bộ "Vietnamese License Plate Recognition" công
  khai trên GitHub (winter2897). Bộ gồm ảnh biển đã cắt, có nhãn từng ký tự kèm khung
  bao. Sau khi lọc, còn 1.742 biển xe máy 2 dòng hợp lệ. Ảnh chụp ở bãi xe, trong
  điều kiện thực tế. Repo không ghi giấy phép, nên nhóm chỉ dùng cho mục đích học tập.
- *Bộ tự chụp* (sẽ bổ sung): nhóm chụp ở bãi xe trường vào nhiều thời điểm: nắng
  gắt, bóng mái, chiều tối, đèn pha. Ảnh được đưa vào qua giao diện `app.py`.

**Thách thức C: ánh sáng không đều trên bề mặt biển.** Cường độ chiếu sáng L(x,y)
thay đổi trong phạm vi một biển, do bóng đổ, chênh sáng theo hướng hoặc đốm lóa.

**Đo cường độ C.** Đại lượng đo là **U = max/min** của mức nền trên lưới 4×4 phủ bề
mặt biển. Mức nền là phân vị 70 của các pixel nằm ngoài khung ký tự.
- U = 1 nghĩa là chiếu sáng đều.
- U = 2 nghĩa là chỗ sáng nhất sáng gấp đôi chỗ tối nhất.

**Phân tầng.** Ngưỡng được cố định trước khi chạy thí nghiệm.

| Tầng | Tiêu chí | Số ảnh đánh giá |
|---|---|---|
| Nhẹ | U < 1,15 | 457 |
| Trung bình | 1,15 ≤ U < 1,40 | 328 |
| Nặng | U ≥ 1,40 | 92 |

**Kiểu hạn chế F.** Cách làm thông thường là nhị phân hóa bằng một ngưỡng toàn cục
(Otsu), rồi tách ký tự bằng thành phần liên thông. Khi gặp C, nó hỏng theo ba kiểu
quan sát được:
1. Vùng nền trong bóng bị coi là mực, làm các ký tự dính thành một mảng lớn và bị loại.
2. Nét chữ ở vùng sáng bị coi là nền, làm ký tự đứt nét hoặc mất hẳn.
3. Hệ quả là chuỗi đọc ra **thiếu ký tự**.

**Giả định thu hẹp** (cố định các chiều khó không phải C):

| Chiều khó | Cách cố định | Vì sao chấp nhận được |
|---|---|---|
| Góc nhìn và tỷ lệ | Biển đã được khoanh vùng và chụp gần chính diện. Ảnh được chuẩn hóa về chiều cao 160 px. | Ở bãi xe hoặc cổng, camera đặt cố định. Bước khoanh vùng có thể dùng detector dựng sẵn và không được tính điểm. |
| Biến thiên nội lớp | Chỉ xét biển xe máy dân sự 2 dòng, nền trắng, chữ đen. | Đây là loại biển phổ biến nhất. Font chữ được quy định thống nhất. |
| Nhiễu và mờ | Không xử lý riêng. | E1 kiểm tra rằng độ nét không khác nhau đáng kể giữa các tầng. |

## B. Lý thuyết của giải pháp

**Mô hình tạo ảnh.** Đây là toán tử điểm (Ch.2):

  I(x,y) = L(x,y) · R(x,y)

Trong đó R là hệ số phản xạ: nền khoảng 0,8, mực khoảng 0,1–0,2.

**Vì sao baseline gãy.** Một ngưỡng toàn cục T chỉ tách đúng mực khỏi nền khi tồn tại
T thỏa max(I_mực) < T < min(I_nền). Đặt:

  **Ω = max(I_mực) / min(I_nền)**

Với cực trị thật của hai lớp, **Ω ≥ 1** nghĩa là không tồn tại ngưỡng toàn cục tách
hoàn hảo từng pixel. Trong mã, **Ω ước lượng** dùng phân vị mực và nền trên lưới,
nên chỉ là chỉ báo thực nghiệm; không phải điều kiện cần/đủ cho đọc đúng toàn biển.
Quan hệ Ω ≈ U/K chỉ là xấp xỉ khi phản xạ mỗi lớp gần hằng số và vị trí mực/nền
đủ đại diện cho các mức chiếu sáng. K có trung vị trên dev khoảng 2,5.

**Kỹ thuật P.** Ước lượng nền chiếu sáng bằng **phép đóng hình thái học xám**, sau đó
chia ảnh cho nền này để bù chiếu sáng, rồi áp ngưỡng Otsu toàn cục trên ảnh đã bù:

  L̂ = close(I, s),  R̂ = I / L̂,  T = Otsu(R̂)

**Cơ chế.** Phần này liên hệ với Ch.2 (toán tử điểm, lọc) và Ch.4 (hình thái học).
1. *Phép dãn xám là bộ lọc MAX* trong cửa sổ s×s. Nét chữ tối có bề rộng w < s, nên
   mọi cửa sổ đều còn pixel nền sáng, và MAX sẽ xóa nét chữ đi. Phép co (MIN) sau đó
   đưa biên vùng sáng về đúng vị trí. Kết quả: L̂ ≈ L · R_nền.
2. Khi đó R̂ = I / L̂ ≈ R / R_nền, **không còn phụ thuộc L**. Mọi pixel nền đều xấp xỉ 1,
   mọi pixel mực đều xấp xỉ 1/K. Vì vậy một ngưỡng toàn cục trên R̂ lại tồn tại.
3. Dùng phép chia chứ không dùng phép trừ, vì mô hình là phép nhân: lấy log thì
   log I = log L + log R.

**So với lọc đồng hình kinh điển** (lọc thông thấp tuyến tính để ước lượng L):
- Bộ lọc tuyến tính lấy *trung bình* cả nét chữ tối, nên L̂ bị kéo xuống quanh chữ và
  tương phản của chữ giảm.
- Nó cũng làm nhòe mép bóng sắc, gây quầng sáng hoặc tối dọc theo mép.
- Phép đóng là phép phi tuyến kiểu MAX/MIN. Nó không bị nét tối kéo xuống và giữ được
  bước nhảy của L ở thang lớn hơn s.

**Phần nhóm tự đóng góp** (mức 2–3 theo thang tính mới):
- *Thay* bước ước lượng nền tuyến tính của lọc đồng hình bằng phép đóng hình thái học.
  Lý do là dữ liệu có mép bóng sắc và nét chữ tối dày.
- *Chọn s theo bề rộng nét chữ* đo được trên dữ liệu, tức một điều kiện đủ có định lượng.
- *Suy ra công thức điểm gãy* cho từng biển (xem bên dưới) và kiểm chứng bằng E4.

**Dự đoán điểm thất bại** (viết trước khi chạy thí nghiệm):

| Mã | Kịch bản | Baseline gãy khi | P gãy khi |
|---|---|---|---|
| D1 | Dữ liệu thật | Ω ≥ 1 | Hiếm, chỉ khi có các điều kiện ở D2–D5 |
| D2 | Bóng mép sắc, suy giảm a | a < 1/K ≈ 0,4 | a < 3σ_eff / (I_nền − I_mực) ≈ 0,05 (tương phản trong bóng chìm dưới sàn nhiễu) |
| D3 | Đốm lóa, khuếch đại g | g > K ≈ 2,5 | g > T_R · 255 / I_mực (nền vùng lóa bị bão hòa ở 255 nên L̂ bị chặn) |
| D4 | Dải bóng hẹp bề rộng w | mọi w, nếu a < 1/K | **w < s**: phép đóng coi dải tối hẹp như một nét chữ |
| D5 | Kích thước phép đóng s | không áp dụng | s < bề rộng nét chữ: L̂ còn chứa chữ, nên R̂ làm mất chữ |

**Hạn chế đã biết trước.** P vẫn dùng một ngưỡng toàn cục trên R̂. Vì vậy nó không xử
lý được trường hợp *thông tin đã mất*: pixel bão hòa ở 255 hoặc chìm dưới mức nhiễu.

## C. Tiêu chí kiểm chứng

**Thước đo định lượng:**
- *Tỷ lệ đọc đúng toàn biển* (exact match): thước đo chính.
- *Độ chính xác ký tự* = 1 − khoảng cách Levenshtein / số ký tự.
- *Recall tách ký tự*: tỷ lệ ký tự tham chiếu được tách ra với IoU ≥ 0,5. Thước đo này
  cô lập ảnh hưởng của bước nhị phân hóa.

Tất cả được báo cáo **theo từng tầng**, kèm số ảnh mỗi tầng và khoảng tin cậy 95%.

**Baseline.** Otsu toàn cục trên ảnh xám thô. Các bước còn lại *giống hệt* phương pháp
đề xuất: cùng bước tách ký tự, cùng bộ phân loại HOG + SVM, cùng ràng buộc định dạng.

**Phương pháp tham chiếu thêm** (từ tài liệu): Sauvola (ngưỡng cục bộ) và CLAHE + Otsu.
Tham số của chúng cũng được chọn trên tập phát triển với cùng ngân sách.

**Quy tắc.**
- Mọi tham số được chọn trên **tập phát triển**.
- Tập phát triển và tập đánh giá được chia **theo nội dung biển số**, nên không có ảnh
  của cùng một xe xuất hiện ở cả hai tập.

---

## Phụ lục: sửa đổi sau thí nghiệm (ghi nhận trung thực)

**Phiên bản 1** là bản được dùng khi viết các dự đoán ở trên. Sau phép đóng, bản này
có thêm một bước làm trơn Gauss với σ = s/6, nhằm bỏ dạng "khối" do phần tử cấu trúc
để lại. Tham số s = 0,15·H được chọn trên tập phát triển.

**Điều E4 cho thấy.** Kết quả lệch so với dự đoán ở hai chỗ:
- **D2 (bóng đổ mép sắc).** Phiên bản 1 gãy ở a ≈ 0,18, trong khi dự đoán là a ≈ 0,04.
- **D4 (dải bóng).** Phiên bản 1 gãy ở *mọi* bề rộng w, kể cả w lớn hơn s. Như vậy dự
  đoán "w > s thì ổn" là **sai**.

**Chẩn đoán.** Ảnh nhị phân cho thấy *mép* vùng bóng hiện thành một đường mực mảnh.
Đường này nối liền các ký tự với nhau, khiến bước tách ký tự loại bỏ cả cụm.

Nguyên nhân là bước làm trơn Gauss sau phép đóng. Nó làm nhòe bước nhảy của L̂ qua
mép bóng, đi ngược đúng tính chất "giữ mép" mà lập luận cơ chế dựa vào. Cụ thể, ở phía
tối của mép, L̂ bị ước lượng cao hơn thực tế, nên R̂ = I/L̂ thấp và bị coi là mực.

**Kiểm chứng chẩn đoán.** Thí nghiệm được làm trên 30 biển của E4. Khi bỏ bước làm trơn:
- Kịch bản bóng đổ trụ được đến a = 0,12, khi đó vẫn đọc đúng 87% số biển.
- Kịch bản dải bóng gãy khi w < s và phục hồi khi w > s, **đúng như dự đoán D4**.

**Phiên bản 2.** Bỏ bước làm trơn. Trước khi áp dụng, mình kiểm tra trên **tập phát
triển** (xem `results/tune_dev_v2.csv`):
- Trên ảnh thật, có hay không bước làm trơn cho độ chính xác tương đương, chênh lệch
  nằm trong sai số thống kê.
- Giá trị s tốt nhất khi không làm trơn là 0,20·H.

Phiên bản 2 được chọn dựa trên **lý thuyết cơ chế, kết quả trên tập phát triển
và chẩn đoán từ E4**. Vì E4 dùng ảnh từ test, test đã gián tiếp ảnh hưởng quyết định
thiết kế: kết quả v2 trên tập cũ mang tính khám phá, không phải xác nhận mù độc lập.
Cả hai phiên bản đều được báo cáo trong E3 và E4. Cần tập ảnh mới chưa từng dùng
để thiết kế/chọn tham số nếu muốn xác nhận độc lập.

Theo công thức D4, với s mới = 0,20·H = 33 px, dự đoán điểm phục hồi của dải bóng là
**w ≈ 33 px**.
