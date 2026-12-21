"""Xuất khung hình đều khoảng 2 khung/giây từ clip thử, vẽ các ID ByteTrack, để đếm biển bị sót.

Mô hình và cách bám giống hệt app_bytetrack.py: YOLO26n đợt 2, OpenVINO FP16, ảnh 512, iGPU,
tracker="bytetrack.yaml", xử lý đủ từng khung của video (cùng ID với lần chạy trich_bien_theo_id.py).
Khung xanh: ID đã đủ 5 khung, ứng dụng có cảnh báo. Khung vàng: ID chưa đủ 5 khung, ứng dụng không cảnh báo.
Số #N trên khung là số thứ tự ô trong danh_sach_id.csv.
Biển thật thuộc 20 lớp mà không có khung xanh ở khung hình nào là biển bị sót.
Kết quả: thư mục khung_dem_sot\\trang_01.jpg, trang_02.jpg, ... (6 khung hình mỗi trang).
Chạy: python dem_bien_sot.py
"""
import csv
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

THU_MUC = Path(__file__).resolve().parent
MO_HINH = THU_MUC.parent / "ai_model_package_512" / "yolo26n_bosung_512_fp16_openvino_model"
VIDEO = THU_MUC.parent / "output_xen_ke_25fps.mp4"
THIET_BI = "intel:gpu"
RA = THU_MUC / "khung_dem_sot"
CACH = 12  # lấy 1 khung mỗi 12 khung, khoảng 2 khung/giây ở clip 25 FPS
SO_KHUNG_XAC_NHAN = 5  # như app_bytetrack.py
SO_COT, SO_HANG, RONG, CAO, LE = 2, 3, 960, 540, 8  # 6 khung hình mỗi trang

# Số thứ tự ô và số khung của mỗi ID, lấy từ phiếu kiểm (chạy lại cùng video, cùng mô hình ra cùng ID)
with open(THU_MUC / "danh_sach_id.csv", encoding="utf-8-sig") as f:
    phieu = {int(r["id"]): (r["stt"], int(r["so_khung"])) for r in csv.DictReader(f)}


def chu(anh, noi_dung, x, y, mau):
    """Viết chữ có viền đen cho dễ đọc trên nền sáng."""
    cv2.putText(anh, noi_dung, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 5)
    cv2.putText(anh, noi_dung, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.9, mau, 2)


def ghi_trang(cac_khung, so):
    trang = np.full((SO_HANG * (CAO + LE), SO_COT * (RONG + LE), 3), 255, np.uint8)
    for i, anh in enumerate(cac_khung):
        y, x = (i // SO_COT) * (CAO + LE), (i % SO_COT) * (RONG + LE)
        trang[y:y + CAO, x:x + RONG] = anh
    cv2.imwrite(str(RA / f"trang_{so:02d}.jpg"), trang, [cv2.IMWRITE_JPEG_QUALITY, 85])


model = YOLO(str(MO_HINH), task="detect")
cap = cv2.VideoCapture(str(VIDEO))
fps = cap.get(cv2.CAP_PROP_FPS)
RA.mkdir(exist_ok=True)
cac_khung, so_trang, so_khung, id_thay, id_la = [], 0, 0, set(), set()
while True:
    ok, khung = cap.read()
    if not ok:
        break
    so_khung += 1
    kq = model.track(khung, imgsz=512, device=THIET_BI, tracker="bytetrack.yaml",
                     persist=True, verbose=False)[0]
    ids = kq.boxes.id.int().tolist() if kq.boxes.id is not None else []
    id_thay.update(ids)
    if so_khung % CACH:
        continue

    anh = khung.copy()
    for id_bien, (x1, y1, x2, y2) in zip(ids, kq.boxes.xyxy.int().tolist()):
        if id_bien not in phieu:
            id_la.add(id_bien)
        stt, n = phieu.get(id_bien, ("?", 0))
        mau = (0, 200, 0) if n >= SO_KHUNG_XAC_NHAN else (0, 220, 255)  # xanh: có cảnh báo, vàng: không
        cv2.rectangle(anh, (x1, y1), (x2, y2), mau, 3)
        chu(anh, f"#{stt}", x1, max(y1 - 8, 24), mau)
    anh = cv2.resize(anh, (RONG, CAO), interpolation=cv2.INTER_AREA)
    chu(anh, f"{so_khung / fps:.1f}s  khung {so_khung}", 10, 32, (255, 255, 255))
    cac_khung.append(anh)
    if len(cac_khung) == SO_COT * SO_HANG:
        so_trang += 1
        ghi_trang(cac_khung, so_trang)
        cac_khung = []
        print(f"  {so_khung} khung, {so_trang} trang")
cap.release()
if cac_khung:
    so_trang += 1
    ghi_trang(cac_khung, so_trang)

print(f"Xong: {so_khung} khung, {so_trang} trang trong {RA}")
print(f"ID gặp khi chạy: {len(id_thay)}; có trong danh_sach_id.csv: {len(id_thay & set(phieu))}/{len(phieu)}")
if id_la:
    print(f"CHÚ Ý: {len(id_la)} ID không có trong phiếu (cách bám khác lần trích phiếu): {sorted(id_la)[:20]}")
