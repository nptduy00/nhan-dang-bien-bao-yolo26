# Lọc 2 bộ dữ liệu gốc về 20 lớp (ID 0-19) và sửa tỉ lệ ảnh Roboflow bị kéo về 640x640.
# Chạy trong thư mục 1.DuLieuGoc:  python filter_dataset_20.py
# Kết quả: 2.filtered/vnts_kaggle và 2.filtered/roboflow_qcvn (labels, manifest.csv, _report.json, ảnh Roboflow đã sửa)
import csv, io, json, re, statistics, zipfile
from collections import Counter, defaultdict
from pathlib import Path

import yaml
from PIL import Image

from class_map_20 import NAMES, ROBOFLOW_MAP, VNTS_MAP

BASE = Path(__file__).resolve().parent
RAW, OUT = BASE / "1.raw", BASE / "2.filtered"


def doc_dong(line):
    # dòng nhãn YOLO "lớp x y w h" -> (lớp, khung đã cắt trong ảnh)
    p = line.split()
    x, y, w, h = map(float, p[1:5])
    x0, y0, x1, y1 = max(0.0, x - w / 2), max(0.0, y - h / 2), min(1.0, x + w / 2), min(1.0, y + h / 2)
    return int(p[0]), ((x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0)


def ghi_dong(c, box):
    return f"{c} " + " ".join(f"{v:.6f}" for v in box)


def luu(out, rows, bao_cao):
    with open(out / "manifest.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["name", "image", "source_split", "orig_stem", "n_obj", "classes"])
        w.writerows(rows)
    json.dump(bao_cao, open(out / "_report.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"  Ảnh giữ lại: {bao_cao['images_kept']} / {bao_cao['images_seen']} | đối tượng: {bao_cao['objects_kept']}")
    for c, n in sorted(bao_cao["per_class"].items()):
        print(f"    {c:<7} {n}")


# ---- Kaggle: nhãn đánh số theo dòng của classes_vie.txt, ảnh giữ nguyên trong 1.raw/
def loc_kaggle():
    src, out = RAW / "vnts_kaggle", OUT / "vnts_kaggle"
    (out / "labels").mkdir(parents=True, exist_ok=True)
    ten_lop = (src / "classes_vie.txt").read_text(encoding="utf-8").splitlines()
    dem, bo, rows, so_anh = Counter(), Counter(), [], 0
    for lf in sorted((src / "labels").glob("*.txt")):
        so_anh += 1
        dong = []
        for line in lf.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            c, box = doc_dong(line)
            if c in VNTS_MAP:
                dong.append(ghi_dong(VNTS_MAP[c], box))
                dem[NAMES[VNTS_MAP[c]]] += 1
            else:
                bo[ten_lop[c]] += 1  # lớp ngoài 20 lớp: bỏ khung, biển coi như nền
        if not dong:  # ảnh không còn biển nào thì bỏ
            continue
        ten = "vnts_" + lf.stem
        (out / "labels" / f"{ten}.txt").write_text("\n".join(dong) + "\n", encoding="utf-8")
        lop = sorted({int(d.split()[0]) for d in dong})
        rows.append([ten, f"1.raw/vnts_kaggle/images/{lf.stem}.jpg", "all", lf.stem, len(dong), " ".join(map(str, lop))])
    luu(out, rows, dict(source="vnts_kaggle", images_seen=so_anh, images_kept=len(rows),
                        objects_kept=sum(r[4] for r in rows), per_class=dict(dem), dropped_source_classes=dict(bo)))


# ---- Roboflow: đọc thẳng trong file zip; ảnh bị ép 640x640 nên phải đoán tỉ lệ gốc
TI_LE = (16 / 9, 4 / 3, 1.0, 3 / 4, 9 / 16)
VIDEO = re.compile(r"(mov|mp4|avi|_out|frame)", re.I)  # tên khung hình cắt từ video


def lam_tron(a):
    # làm tròn về tỉ lệ khung hình phổ biến gần nhất
    gan = min(TI_LE, key=lambda t: abs(t - a) / t)
    return gan if abs(gan - a) / gan < 0.15 else min(max(a, 0.5), 2.0)


def co_moi(w, h, a):
    # giữ cạnh ngắn, giãn cạnh dài theo tỉ lệ a = rộng/cao
    if abs(a - w / h) / a < 0.02:
        return (w, h)
    return (round(h * a), h) if a >= 1 else (w, round(w / a))


def loc_roboflow():
    src, out = RAW / "roboflow_qcvn", OUT / "roboflow_qcvn"
    (out / "labels").mkdir(parents=True, exist_ok=True)
    (out / "images").mkdir(exist_ok=True)
    zf = zipfile.ZipFile(next(src.glob("*.zip")))
    ten_lop = yaml.safe_load(zf.read("data.yaml"))["names"]

    # lượt 1: đọc nhãn, đo rộng/cao của biển tròn (P.*, R.30*) để đoán tỉ lệ ảnh
    anh = {}
    for m in sorted(zf.namelist()):
        p = m.split("/")
        if len(p) != 3 or p[1] != "labels" or not p[2].endswith(".txt"):
            continue
        stem = p[2][:-4]
        goc = re.sub(r"_(jpg|jpeg|png)\.rf\.[0-9a-zA-Z]+$", "", stem, flags=re.I)  # bỏ đuôi Roboflow thêm vào
        hop = [doc_dong(l) for l in zf.read(m).decode().splitlines() if l.strip()]
        hop = [(ten_lop[c], b) for c, b in hop]
        rr = [b[2] / b[3] for ma, b in hop if ma.startswith(("P.", "R.30"))]
        anh[goc] = dict(split=p[0], stem=stem, hop=hop, nhom=re.sub(r"\d+$", "", goc),
                        a=1 / statistics.median(rr) if rr else None)

    # tỉ lệ theo nhóm tên ảnh; mọi khung hình video quay cùng máy nên dùng chung một tỉ lệ
    nhom = defaultdict(list)
    for v in anh.values():
        if v["a"]:
            nhom[v["nhom"]].append(v["a"])
    mac_dinh = statistics.median([a for l in nhom.values() for a in l])
    a_video = statistics.median([a for g, l in nhom.items() if VIDEO.search(g) for a in l])
    trung_vi = {}
    for g, l in nhom.items():
        lech = 1.0
        if len(l) >= 3:
            q = statistics.quantiles(l, n=4)
            lech = (q[2] - q[0]) / statistics.median(l)
        trung_vi[g] = (statistics.median(l), lech)

    def chon_ti_le(v):
        if VIDEO.search(v["nhom"]):
            return a_video
        g = trung_vi.get(v["nhom"])
        if g and g[1] < 0.15:  # nhóm có tỉ lệ đồng đều
            return g[0]
        return v["a"] or (g[0] if g else mac_dinh)

    # lượt 2: đổi lớp, ghi nhãn và ảnh đã trả về đúng tỉ lệ
    dem, bo, rows, dem_ti_le = Counter(), Counter(), [], Counter()
    for goc in sorted(anh):
        v = anh[goc]
        dong = []
        for ma, box in v["hop"]:
            if ma in ROBOFLOW_MAP:
                dong.append(ghi_dong(ROBOFLOW_MAP[ma], box))
                dem[NAMES[ROBOFLOW_MAP[ma]]] += 1
            else:
                bo[ma] += 1
        if not dong:
            continue
        ten = "rf_" + re.sub(r"[^0-9A-Za-z._-]+", "_", goc)[:80]
        a = lam_tron(chon_ti_le(v))
        dem_ti_le[f"{a:.3f}"] += 1
        img = Image.open(io.BytesIO(zf.read(f"{v['split']}/images/{v['stem']}.jpg"))).convert("RGB")
        size = co_moi(*img.size, a)
        if size != img.size:
            img = img.resize(size, Image.BICUBIC)
        img.save(out / "images" / f"{ten}.jpg", "JPEG", quality=92)
        (out / "labels" / f"{ten}.txt").write_text("\n".join(dong) + "\n", encoding="utf-8")
        lop = sorted({int(d.split()[0]) for d in dong})
        rows.append([ten, f"2.filtered/roboflow_qcvn/images/{ten}.jpg", v["split"], goc, len(dong), " ".join(map(str, lop))])
    print("  Tỉ lệ khung hình đã khôi phục (rộng/cao: số ảnh):", ", ".join(f"{k}: {n}" for k, n in dem_ti_le.most_common()))
    luu(out, rows, dict(source="roboflow_qcvn", images_seen=len(anh), images_kept=len(rows),
                        objects_kept=sum(r[4] for r in rows), per_class=dict(dem), dropped_source_classes=dict(bo),
                        restored_aspect_ratio=dict(dem_ti_le)))


print("== vnts_kaggle")
loc_kaggle()
print("== roboflow_qcvn")
loc_roboflow()
