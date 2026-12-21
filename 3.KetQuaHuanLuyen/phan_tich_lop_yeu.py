# Phân tích lỗi theo lớp trên tập test (743 ảnh): mỗi biển thật xếp vào đúng / nhầm lớp / bỏ sót,
# mỗi dự đoán thừa ghi nằm trên nền hay đè lên biển khác. Ngưỡng tin cậy 0,25, ghép theo IoU >= 0,5.
# Chạy trong thư mục 3.KetQuaHuanLuyen:  python phan_tich_lop_yeu.py <mô hình> <tên kết quả> [cỡ ảnh, mặc định 640]
#   python phan_tich_lop_yeu.py yolo26n_bosung/yolo26n_bosung/weights/best.pt yolo26n_bosung_best
#   python phan_tich_lop_yeu.py ../4.ToiUuSuyLuan/mo_hinh/yolo26n_bosung_512_fp16_openvino_model yolo26n_bosung_512 512
# Kết quả trong ket_qua/: <tên>_doi_tuong.csv, <tên>_du_doan_thua.csv, <tên>_val/ (ma trận nhầm lẫn)
import csv, sys
from pathlib import Path

from ultralytics import YOLO

DATA = Path(r"E:\DoAnTotNghiepYOLO26\2.DuLieuHuanLuyen\dataset_20_v3")  # đường dẫn tới dataset_20_v3, sửa cho đúng máy đang chạy
MO_HINH, TEN = sys.argv[1], sys.argv[2]
CO = int(sys.argv[3]) if len(sys.argv) > 3 else 640
OUT = Path(__file__).resolve().parent / "ket_qua"

model = YOLO(MO_HINH, task="detect")
# 1. chấm mAP trên test, lưu ma trận nhầm lẫn
m = model.val(data=str(DATA / "data.yaml"), split="test", imgsz=CO, batch=8, device="cpu", project=str(OUT), name=f"{TEN}_val", exist_ok=True)
print("mAP@0.5", round(m.box.map50 * 100, 1), "mAP@0.5:0.95", round(m.box.map * 100, 1))
names = model.names


def iou(a, b):
    w = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - w * h
    return w * h / u if u > 0 else 0


def ghep(gb, preds, used, cung_lop=None):
    # dự đoán chưa dùng có IoU cao nhất với biển thật gb (chỉ xét cùng lớp nếu có cung_lop)
    best, bj = 0, -1
    for j, (pc, pb, ps) in enumerate(preds):
        if j not in used and (cung_lop is None or pc == cung_lop) and iou(gb, pb) > best:
            best, bj = iou(gb, pb), j
    return bj if best >= 0.5 else -1


# 2. dự đoán ở ngưỡng 0,25, ghép cùng lớp trước rồi mới xét nhầm lớp
doi_tuong, thua = [], []
anh = sorted((DATA / "test" / "images").iterdir())
for k in range(0, len(anh), 16):
    for p, r in zip(anh[k:k + 16], model.predict([str(p) for p in anh[k:k + 16]], imgsz=CO, conf=0.25, device="cpu", verbose=False)):
        h, w = r.orig_shape
        nguon = "Kaggle" if p.name.startswith("vnts") else "Roboflow"
        gts = []
        for line in (DATA / "test" / "labels" / (p.stem + ".txt")).read_text().split("\n"):
            if line.strip():
                c, cx, cy, bw, bh = map(float, line.split())
                gts.append((int(c), [(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h], max(bw * w, bh * h)))
        preds = [(int(c), b.tolist(), float(s)) for c, b, s in zip(r.boxes.cls, r.boxes.xyxy, r.boxes.conf)]
        used, kq = set(), []
        for gc, gb, gs in gts:
            j = ghep(gb, preds, used, gc)
            used.add(j)
            kq.append(["dung", names[gc]] if j >= 0 else None)
        for i, (gc, gb, gs) in enumerate(gts):
            if kq[i] is None:
                j = ghep(gb, preds, used)
                used.add(j)
                kq[i] = ["nham_lop", names[preds[j][0]]] if j >= 0 else ["bo_sot", ""]
            doi_tuong.append(dict(anh=p.name, nguon=nguon, lop=names[gc], ket_qua=kq[i][0], du_doan=kq[i][1], kich_thuoc=round(gs, 1)))
        for j, (pc, pb, ps) in enumerate(preds):
            if j not in used:
                tren = "nen"
                for gc, gb, gs in gts:
                    if iou(gb, pb) > 0.1:
                        tren = "gan_bien_" + names[gc]
                thua.append(dict(anh=p.name, nguon=nguon, lop_du_doan=names[pc], conf=round(ps, 3), vi_tri=tren,
                                 kich_thuoc=round(max(pb[2] - pb[0], pb[3] - pb[1]), 1)))
    print(f"{min(k + 16, len(anh))}/{len(anh)}")

# 3. ghi ra CSV (mở bằng Excel được)
for ten_file, ds in ((f"{TEN}_doi_tuong.csv", doi_tuong), (f"{TEN}_du_doan_thua.csv", thua)):
    with open(OUT / ten_file, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(ds[0]))
        w.writeheader()
        w.writerows(ds)
print("Xong:", len(doi_tuong), "biển,", sum(d["ket_qua"] == "dung" for d in doi_tuong), "đúng,",
      sum(d["ket_qua"] == "nham_lop" for d in doi_tuong), "nhầm lớp,", sum(d["ket_qua"] == "bo_sot" for d in doi_tuong), "bỏ sót,",
      len(thua), "dự đoán thừa")
