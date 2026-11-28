"""Nhận dạng biển số xe máy Việt Nam (2 dòng) dưới ánh sáng không đều.

Các module:
    dataset       đọc ảnh + nhãn (định dạng YOLO hoặc CSV tự gán)
    illumination  đo cường độ thách thức C và ước lượng nền chiếu sáng
    binarize      nhị phân hóa: baseline (Otsu) và phương pháp đề xuất
    segment       tách ký tự bằng thành phần liên thông
    recognize     nhận dạng ký tự bằng HOG + SVM, có ràng buộc định dạng biển VN
    pipeline      ghép các bước thành các phương pháp so sánh
    metrics       thước đo định lượng
"""
