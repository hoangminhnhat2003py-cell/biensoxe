"""Hiệu chỉnh phối cảnh từ biên nền biển, không dùng nhãn ký tự.

Chỉ nhận tứ giác lớn, lồi, có hình học hợp lý. Khi không đủ bằng chứng, giữ ảnh
gốc. Nhánh này dành cho ảnh tải lên; pipeline thí nghiệm ánh sáng vẫn độc lập.
"""
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Rectification:
    image: np.ndarray
    corners: np.ndarray
    displacement: float


def rectify_plate(gray: np.ndarray) -> Rectification | None:
    h, w = gray.shape
    if min(h, w) < 24:
        return None
    smooth = cv2.GaussianBlur(gray, (3, 3), .8)
    _, binary = cv2.threshold(smooth, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for contour in sorted(contours, key=cv2.contourArea, reverse=True)[:5]:
        area = cv2.contourArea(contour)
        if not .30 * h * w < area < .97 * h * w:
            continue
        perimeter = cv2.arcLength(contour, True)
        poly = cv2.approxPolyDP(contour, .025 * perimeter, True)
        if len(poly) != 4 or not cv2.isContourConvex(poly):
            continue
        points = poly.reshape(4, 2).astype(np.float32)
        # Sắp các đỉnh quanh tâm, bắt đầu từ góc trên trái.
        center = points.mean(axis=0)
        order = np.argsort(np.arctan2(points[:, 1] - center[1], points[:, 0] - center[0]))
        points = points[order]
        points = np.roll(points, -int(np.argmin(points.sum(axis=1))), axis=0)
        tl, tr, br, bl = points
        top, bottom = np.linalg.norm(tr-tl), np.linalg.norm(br-bl)
        left, right = np.linalg.norm(bl-tl), np.linalg.norm(br-tr)
        width, height = max(top, bottom), max(left, right)
        if not .65 < width / max(height, 1) < 6.5:
            continue
        # Tránh kéo giãn tứ giác gần suy biến hoặc khung ngoài ảnh.
        edges = np.roll(points, -1, axis=0) - points
        cosines = [abs(np.dot(edges[i], -edges[(i-1) % 4]) /
                       max(np.linalg.norm(edges[i])*np.linalg.norm(edges[(i-1) % 4]), 1)) for i in range(4)]
        if max(cosines) > .6:
            continue
        displacement = max(abs(tr[1]-tl[1]), abs(br[1]-bl[1]),
                           abs(bl[0]-tl[0]), abs(br[0]-tr[0])) / min(width, height)
        if displacement < .04:
            continue
        out_h = h
        out_w = max(24, int(round(out_h * width / height)))
        # Viền nền nhỏ giúp không cắt sát ký tự nằm gần rìa.
        pad = max(3, int(round(.025 * h)))
        target = np.float32([[pad, pad], [out_w-pad-1, pad],
                             [out_w-pad-1, out_h-pad-1], [pad, out_h-pad-1]])
        transform = cv2.getPerspectiveTransform(points, target)
        result = cv2.warpPerspective(gray, transform, (out_w, out_h), flags=cv2.INTER_CUBIC,
                                     borderMode=cv2.BORDER_REPLICATE)
        return Rectification(result, points, float(displacement))
    return None
