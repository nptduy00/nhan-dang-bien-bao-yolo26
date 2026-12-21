"""Trích các biển ByteTrack bám được trên clip thử, mỗi ID một ô, để kiểm tra bằng mắt.

Mô hình và cách bám giống hệt app_bytetrack.py: YOLO26n đợt 2, OpenVINO FP16, ảnh 512, iGPU,
tracker="bytetrack.yaml", xử lý đủ từng khung của video.
Kết quả ghi vào thư mục này: danh_sach_id.csv và trang_01.jpg, trang_02.jpg, ...
Mỗi ô: bên trái là khung hình lúc ID hiện lần đầu (khung đỏ là biển),
bên phải là ảnh cắt rõ nhất (độ tin cậy cao nhất) của ID đó.
Cột lop_k3, lop_k5: lớp gặp nhiều nhất trong 3, 5 khung đầu của ID (để trống nếu ID không đủ số khung),
dùng để so cách cảnh báo ngay khung đầu với cách chờ đủ 3 hoặc 5 khung.
Nếu danh_sach_id.csv đã có cột đánh giá (danh_gia, trung_voi_stt, ghi_chu) thì giữ lại theo ID.
Chạy: python trich_bien_theo_id.py
"""
import csv
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

THU_MUC = Path(__file__).resolve().parent
MO_HINH = THU_MUC.parent / "ai_model_package_512" / "yolo26n_bosung_512_fp16_openvino_model"
VIDEO = THU_MUC.parent / "output_xen_ke_25fps.mp4"
THIET_BI = "intel:gpu"
SO_COT, SO_HANG = 2, 6  # 12 ô mỗi trang


def cat_bien(khung, x1, y1, x2, y2):
    """Cắt một ô vuông quanh biển, cạnh gấp đôi cạnh dài của biển, phóng về 180x180."""
    cx, cy, nua = (x1 + x2) // 2, (y1 + y2) // 2, max(x2 - x1, y2 - y1, 10)
    h, w = khung.shape[:2]
    anh = khung[max(0, cy - nua):min(h, cy + nua), max(0, cx - nua):min(w, cx + nua)]
    return cv2.resize(anh, (180, 180))


model = YOLO(str(MO_HINH), task="detect")
cap = cv2.VideoCapture(str(VIDEO))
fps = cap.get(cv2.CAP_PROP_FPS)
tong_khung = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
print(f"{VIDEO.name}: {tong_khung} khung, {fps:.1f} FPS")

cac_id = {}  # ID -> thông tin của biển đó
so_khung = 0
while True:
    ok, khung = cap.read()
    if not ok:
        break
    so_khung += 1
    kq = model.track(khung, imgsz=512, device=THIET_BI, tracker="bytetrack.yaml",
                     persist=True, verbose=False)[0]
    if so_khung % 500 == 0:
        print(f"  {so_khung}/{tong_khung} khung, {len(cac_id)} ID")
    if kq.boxes.id is None:
        continue

    for id_bien, lop, conf, (x1, y1, x2, y2) in zip(kq.boxes.id.int().tolist(), kq.boxes.cls.int().tolist(),
                                                     kq.boxes.conf.tolist(), kq.boxes.xyxy.int().tolist()):
        ten = kq.names[lop]
        if id_bien not in cac_id:
            anh_dau = khung.copy()
            cv2.rectangle(anh_dau, (x1, y1), (x2, y2), (0, 0, 255), 4)
            cac_id[id_bien] = {"lop_luc_bao": ten, "khung_dau": so_khung, "so_khung": 0, "conf_max": 0.0,
                               "dem_lop": Counter(), "lop_k3": "", "lop_k5": "",
                               "anh_dau": cv2.resize(anh_dau, (320, 180))}
        d = cac_id[id_bien]
        d["khung_cuoi"] = so_khung
        d["so_khung"] += 1
        d["dem_lop"][ten] += 1
        if d["so_khung"] == 3:
            d["lop_k3"] = d["dem_lop"].most_common(1)[0][0]
        if d["so_khung"] == 5:
            d["lop_k5"] = d["dem_lop"].most_common(1)[0][0]
        if conf > d["conf_max"]:
            d["conf_max"] = conf
            d["anh_cat"] = cat_bien(khung, x1, y1, x2, y2)
cap.release()
print(f"Xong: {so_khung} khung, {len(cac_id)} ID")

# Xếp theo thứ tự xuất hiện (cũng là thứ tự ứng dụng cảnh báo), đánh số thứ tự từ 1
ds = sorted(cac_id.items(), key=lambda x: x[1]["khung_dau"])

# Giữ lại phần đánh giá đã điền ở lần chạy trước (ghép theo ID)
file_csv = THU_MUC / "danh_sach_id.csv"
cu = {}
if file_csv.exists():
    with open(file_csv, encoding="utf-8-sig") as f:
        cu = {r["id"]: r for r in csv.DictReader(f)}
print(f"Ghép được đánh giá cũ cho {sum(str(i) in cu for i, _ in ds)}/{len(ds)} ID")

with open(file_csv, "w", newline="", encoding="utf-8-sig") as f:
    w = csv.writer(f)
    w.writerow(["stt", "id", "lop_luc_bao", "lop_k3", "lop_k5", "lop_nhieu_nhat", "giay_dau", "giay_cuoi",
                "so_khung", "conf_max", "danh_gia", "trung_voi_stt", "ghi_chu"])
    for stt, (id_bien, d) in enumerate(ds, 1):
        r = cu.get(str(id_bien), {})
        w.writerow([stt, id_bien, d["lop_luc_bao"], d["lop_k3"], d["lop_k5"], d["dem_lop"].most_common(1)[0][0],
                    round(d["khung_dau"] / fps, 1), round(d["khung_cuoi"] / fps, 1), d["so_khung"],
                    round(d["conf_max"], 2), r.get("danh_gia", ""), r.get("trung_voi_stt", ""), r.get("ghi_chu", "")])

# Ghép ô thành trang ảnh: mỗi ô 520x215, chữ ghi số thứ tự, lớp lúc cảnh báo, giây xuất hiện
so_o = SO_COT * SO_HANG
for trang in range(0, len(ds), so_o):
    anh_trang = np.full((SO_HANG * 215, SO_COT * 520, 3), 255, np.uint8)
    for i, (id_bien, d) in enumerate(ds[trang:trang + so_o]):
        y, x = (i // SO_COT) * 215, (i % SO_COT) * 520
        anh_trang[y:y + 180, x + 5:x + 325] = d["anh_dau"]
        anh_trang[y:y + 180, x + 335:x + 515] = d["anh_cat"]
        chu = f"#{trang + i + 1}  {d['lop_luc_bao']}  {d['khung_dau'] / fps:.1f}-{d['khung_cuoi'] / fps:.1f}s  ID {id_bien}"
        cv2.putText(anh_trang, chu, (x + 5, y + 203), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
    cv2.imwrite(str(THU_MUC / f"trang_{trang // so_o + 1:02d}.jpg"), anh_trang)
print(f"Đã ghi danh_sach_id.csv và {(len(ds) + so_o - 1) // so_o} trang ảnh vào {THU_MUC}")
