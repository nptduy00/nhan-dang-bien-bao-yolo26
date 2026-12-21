# Gom kết quả phân tích lỗi của yolo26s (đợt 1) thành bảng mỗi lớp một dòng: bang_lop_yeu.csv.
# Chạy trong thư mục yolo26s/phan_tich_loi:  python tong_hop.py
# Đầu vào: yolo26s_best_doi_tuong.csv, yolo26s_best_du_doan_thua.csv (do phan_tich_lop_yeu.py tạo ra trong 3.KetQuaHuanLuyen/ket_qua; chép vào thư mục này trước khi chạy)
import csv
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

DS = Path(r"E:\DoAnTotNghiepYOLO26\2.DuLieuHuanLuyen\dataset_20_v3")  # đường dẫn tới dataset_20_v3, sửa cho đúng máy đang chạy

# số biển mỗi lớp trong tập train của dataset_20_v3 (lấy từ stats.md)
TRAIN = {"P.102": 503, "P.103a": 47, "P.106a": 94, "P.123a": 175, "P.123b": 187, "P.124a": 92, "P.127": 1473,
         "P.130": 1147, "P.131a": 751, "R.301e": 30, "R.303": 55, "R.415": 184, "W.201a": 185, "W.205a": 51,
         "W.224": 405, "R.302a": 464, "W.245a": 373, "W.207": 453, "P.124c": 108, "W.201b": 112}
tl = {r["Class"]: r for r in csv.DictReader(open("../yolo26s_test/tung_lop.csv", encoding="utf-8"))}
dt = list(csv.DictReader(open("yolo26s_best_doi_tuong.csv", encoding="utf-8-sig")))
thua = list(csv.DictReader(open("yolo26s_best_du_doan_thua.csv", encoding="utf-8-sig")))
# số cụm ảnh có chứa lớp đó ở train và test (cột group của splits.csv)
cum = {"train": defaultdict(set), "test": defaultdict(set)}
for r in csv.DictReader(open(DS / "splits.csv")):
    if r["split"] in cum:
        for l in open(DS / r["split"] / "labels" / (r["key"].split("/")[1] + ".txt")):
            cum[r["split"]][list(TRAIN)[int(l.split()[0])]].add(r["group"])

bang = []
for n in TRAIN:
    rs = [r for r in dt if r["lop"] == n]
    c = Counter(r["ket_qua"] for r in rs)
    nham = Counter(r["du_doan"] for r in rs if r["ket_qua"] == "nham_lop")
    sz = [float(r["kich_thuoc"]) for r in rs]
    nguon, nguon_dung = Counter(r["nguon"] for r in rs), Counter(r["nguon"] for r in rs if r["ket_qua"] == "dung")
    vi_tri = Counter(f["vi_tri"] for f in thua if f["lop_du_doan"] == n)  # dự đoán thừa của lớp này nằm ở đâu
    bang.append(dict(lop=n, train=TRAIN[n], test=len(rs), mAP50=round(float(tl[n]["mAP50"]) * 100, 1),
                     dung=c["dung"], nham_lop=c["nham_lop"], bo_sot=c["bo_sot"],
                     nham_sang="; ".join(f"{k} {v}" for k, v in nham.most_common(3)),
                     kich_thuoc_trung_vi=round(float(np.median(sz)), 1), ti_le_duoi_20px=round(100 * sum(s < 20 for s in sz) / len(sz)),
                     dung_kaggle=f"{nguon_dung['Kaggle']}/{nguon['Kaggle']}", dung_roboflow=f"{nguon_dung['Roboflow']}/{nguon['Roboflow']}",
                     du_doan_thua=sum(vi_tri.values()), thua_tren_nen=vi_tri["nen"],
                     thua_tren_bien_khac="; ".join(f"{k.replace('gan_bien_', '')} {v}" for k, v in vi_tri.most_common(4) if k != "nen"),
                     train_cum=len(cum["train"][n]), test_cum=len(cum["test"][n])))
with open("bang_lop_yeu.csv", "w", newline="", encoding="utf-8-sig") as f:
    w = csv.DictWriter(f, fieldnames=list(bang[0]))
    w.writeheader()
    w.writerows(bang)

print("tương quan log(số mẫu train) và mAP50:", round(float(np.corrcoef(np.log([b["train"] for b in bang]), [b["mAP50"] for b in bang])[0, 1]), 2))
for a, b in [(0, 15), (15, 25), (25, 40), (40, 80), (80, 10000)]:
    g = [r for r in dt if a <= float(r["kich_thuoc"]) < b]
    print(f"kích thước {a}-{b}px: {len(g)} biển, đúng {100 * sum(r['ket_qua'] == 'dung' for r in g) / len(g):.0f}%")
