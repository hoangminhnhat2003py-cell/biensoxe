# Dàn ý thuyết trình (15–20 phút) + chuẩn bị Q&A

**Nguyên tắc chung:** trục 2 (lý thuyết) có trọng số lớn nhất. Vì vậy mỗi slide nên trả
lời câu hỏi **"vì sao"**, không chỉ "làm gì". Hình nằm trong `results/`.

| # | Slide | Nội dung chính | Hình hoặc demo |
|---|---|---|---|
| 1 | Tiêu đề | Đề tài, nhóm. Một câu tóm tắt: *"Bù sáng bằng phép đóng hình thái học để đọc biển số dưới bóng đổ"* | — |
| 2 | Bài toán thực tế | Bãi xe và cổng trường có bóng mái, đèn pha, nên ánh sáng trên biển không đều | Ảnh biển có bóng (tập đánh giá, tầng Nặng) |
| 3 | Tuyên bố thách thức | C = ánh sáng không đều; F = Otsu mất ký tự; các giả định thu hẹp (biển đã khoanh vùng, chính diện, xe máy 2 dòng) | Bảng A/B/C |
| 4 | Dữ liệu và phân tầng | 1.742 biển; chia theo nội dung biển số; U = max/min mức nền; 3 tầng | Bảng phân tầng và ảnh mẫu mỗi tầng |
| 5 | **E1: thách thức có thật** | Baseline 0,705 → 0,454 → 0,065. Với Ω > 1 thì 0/17 biển đọc đúng. Độ nghiêng và độ nét không đổi giữa các tầng | `E1/e1_duong_cong.png`, `E1/e1_anh_that_bai.png` |
| 6 | **Lý thuyết: vì sao Otsu gãy** | I = L·R. Ngưỡng toàn cục tồn tại ⇔ Ω < 1 ⇔ U < K | Vẽ 2 histogram: biển đều sáng và biển có bóng |
| 7 | **Kỹ thuật P và cơ chế** | Dãn = MAX xóa nét chữ (w < s); co = MIN trả mép bóng về chỗ; R̂ = I/L̂ không còn phụ thuộc L | `E2/e2_anh_trung_gian.png` (so sánh L̂ của phép đóng với L̂ của Gauss) |
| 8 | Dự đoán điểm gãy | Bảng D1–D5, *viết trước khi chạy thí nghiệm* | Bảng |
| 9 | E2: tham số s | s < bề rộng nét (9,3 px) thì sụp; khoảng tốt là 25–49 px; s quá lớn thì tầng nặng giảm | `E2/e2_khao_sat_s.png` |
| 10 | **E3: so sánh và ablation** | P phẳng nhất và tốt nhất ở tầng nặng; gỡ thành phần thì về 0,065. Nói thẳng: Sauvola tốt hơn ở tầng nhẹ và trung bình | `E3/e3_theo_tang.png` + bảng McNemar |
| 11 | **E4: điểm gãy, dự đoán khớp** | Bóng sắc gãy ở a = 0,05 (dự đoán 0,043); lóa ở g = 2,0 (dự đoán 1,93); dải bóng phục hồi ở w = 36 (dự đoán 33) | `E4/e4_duong_cong_gay.png` |
| 12 | **Một dự đoán sai và cách chẩn đoán** | v1 có làm mờ sau phép đóng nên mép bóng thành đường mực; bỏ đi (v2) thì đúng dự đoán; kiểm tra lại trên tập phát triển | `E4/e4_minh_hoa.png` |
| 13 | E5: tối và mờ (mở rộng) | Chế độ thực tế gồm đa phương án và bỏ phiếu | `E5/e5_dieu_kien_kho.png` |
| 14 | **Demo trực tiếp** | Xem mục Demo bên dưới | `.\run.ps1 app` |
| 15 | Thảo luận và kết luận | Giả định yếu nhất là "K không đổi trên biển", nên đề xuất kết hợp phép đóng với ngưỡng cục bộ. Giới hạn: lóa, mờ chuyển động | — |

## Demo (2–3 phút), chạy thử trước buổi thuyết trình

1. Mở app (`.\run.ps1 app`). Tải lên **ảnh xe chụp ngoài đường**. Máy tự tìm biển và đọc
   biển số. Nói rõ: *"Bước tìm biển dùng mô hình dựng sẵn, không tính điểm. Phần nhóm làm
   bắt đầu từ ảnh biển."*
2. Chọn "Ảnh mẫu trong tập đánh giá", tầng **Nặng**. Baseline mất cả dòng 1, còn P đọc
   đúng. Mở mục "Xem từng bước" để chỉ cho người nghe thấy L̂ và R̂.
3. Bật **Chế độ nâng cao**, chọn "Bóng đổ mép sắc", kéo a từ 1 xuống 0,3 (baseline gãy),
   rồi xuống khoảng 0,05 (P gãy). Nói: *"Đây là điểm gãy, đúng với công thức dự đoán."*
4. Vẫn trong chế độ nâng cao, kéo s xuống 0,03. Kết quả đọc sai. Nói: *"s nhỏ hơn bề rộng
   nét chữ nên phép đóng không xóa được chữ."* Bấm "Khôi phục mặc định".

## Câu hỏi giảng viên dễ hỏi

**H: Vì sao không dùng YOLO hay EasyOCR cho xong?**
Đ: Đề bài không tính điểm cho mô hình dựng sẵn khi nó làm phần khó. Nhóm chỉ dùng
detector để *cắt vùng biển* trong giao diện. Toàn bộ phần xử lý ánh sáng, tách ký tự và
nhận dạng là kỹ thuật truyền thống do nhóm cài đặt và phân tích. Mọi thí nghiệm E1–E4
chạy trên ảnh đã cắt sẵn.

**H: Phép đóng khác gì lọc thông thấp trong lọc đồng hình?**
Đ: Lọc Gauss lấy trung bình, nên nét chữ tối kéo L̂ xuống, và bước nhảy ở mép bóng bị
nhòe. Phép đóng dùng MAX rồi MIN: miễn là nét chữ hẹp hơn s thì nó bị xóa hoàn toàn, và
mép bóng lớn hơn s được giữ nguyên. Bằng chứng ở E4-A: lọc Gauss gãy ở a ≈ 0,45, phép
đóng gãy ở a ≈ 0,05.

**H: Vì sao chia mà không trừ?**
Đ: Mô hình là phép nhân I = L·R. Chia cho L̂ cho ra R, không phụ thuộc mức sáng. Trừ thì
chỉ đúng nếu L cộng vào ảnh. Với mô hình nhân, phép trừ để lại tương phản tỷ lệ với L,
nên vùng tối vẫn có tương phản thấp.

**H: Tại sao s = 33 px?**
Đ: Giá trị này được chọn trên tập phát triển. Lý thuyết cho cận dưới: s phải lớn hơn bề
rộng nét chữ (p95 = 9,3 px). E2 xác nhận kết quả sụp khi s ≤ 7 px. Cận trên: s càng lớn
thì L̂ càng trơn và không theo kịp bóng; với s = 73 px, tầng nặng giảm còn 0,33.

**H: Sauvola tốt hơn ở tầng nhẹ và trung bình, vậy P có ý nghĩa gì?**
Đ: P suy giảm chậm nhất và tốt nhất ở tầng nặng, đúng chỗ thách thức C mạnh. Dưới bóng
mép sắc (E4), Sauvola gãy ở a ≈ 0,45, còn P ở 0,05. Sauvola thắng ở tầng nhẹ vì thích nghi
với tương phản cục bộ, và đó chính là giả định yếu nhất của P. Hướng kết hợp: bù sáng bằng
phép đóng, rồi dùng ngưỡng cục bộ trên R̂.

**H: Có tinh chỉnh tham số trên tập đánh giá không?**
Đ: Không. Mọi tham số, kể cả của Sauvola và CLAHE, được chọn trên tập phát triển. Hai tập
được chia theo nội dung biển số. Việc đổi sang v2 dựa trên chẩn đoán từ E4 (ánh sáng giả
lập) và được kiểm tra lại trên tập phát triển.

**H: Nếu biển bị lóa thì sao?**
Đ: P không giúp được, và nhóm đã dự đoán điều này trước. Khi nền bão hòa ở 255, thông tin
đã mất. Đo được P gãy ở g ≈ 2, khớp công thức T_R·255/I_mực. Cần xử lý ở camera, ví dụ
giảm phơi sáng.

**H: Làm sao biết baseline sai là do ánh sáng chứ không phải do mờ hay nghiêng?**
Đ: Nhóm đo các chiều khó khác ở từng tầng: độ nghiêng, cỡ chữ và độ nét bất biến ánh sáng
gần như bằng nhau giữa các tầng. Độ nét có ảnh hưởng riêng nhưng không tương quan với U
(−0,04).

**H: Dự đoán của nhóm có sai không?**
Đ: Có. Với v1, dự đoán về dải bóng sai hoàn toàn. Nhóm chẩn đoán nguyên nhân là bước làm
mờ sau phép đóng phá tính chất giữ mép, rồi sửa thành v2. Sau khi sửa, dự đoán khớp đến
vài pixel (33 so với 36).

**H: Bộ phân loại ký tự có làm lệch kết quả so sánh không?**
Đ: Không. Bộ phân loại là một mô hình duy nhất, huấn luyện một lần trên tập phát triển và
dùng chung cho mọi phương pháp. Mỗi mẫu được nhị phân hóa cục bộ trong khung ký tự nên
giảm thiên vị giữa các phương pháp. Sau khi giữ toàn bộ mẫu tăng cường của cùng biển
trong một phía hold-out, điểm ký tự sạch là **96,93%**. Điểm 99,6% trước đây dùng
chia ngẫu nhiên từng mẫu tăng cường, không còn được dùng. Chỉ riêng điểm classifier
chưa đủ chứng minh toàn bộ lỗi OCR đến từ nhị phân hóa.

**H: Bản lai và chế độ chịu tối/mờ đã được kiểm tra chưa?**
Đ: Bản đóng hình thái + chia nền + Sauvola được chọn tham số trên dev, đạt exact 76,1%
trên 877 ảnh test cũ (P lõi: 72,6%); tầng nặng đạt 63,0% (P lõi: 54,3%).
Kết quả tối/mờ ở Mục 8.4 của báo cáo và `results/E5/`: cùng ảnh/seed giữa phương pháp,
CI theo nhóm nội dung biển. Không gọi đây là đánh giá mù: E4 trên test cũ đã ảnh hưởng
việc sửa v1 thành v2. Cần ảnh mới chưa dùng trong thiết kế để xác nhận độc lập.
