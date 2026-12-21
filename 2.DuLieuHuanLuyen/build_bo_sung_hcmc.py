# Đợt 2: lấy ảnh từ bộ Traffic Sign at HCMC (Roboflow, CC BY 4.0) để thêm vào TẬP TRAIN của dataset_20_v3.
# Val và test của v3 giữ nguyên nên điểm đợt 2 so thẳng được với đợt 1.
# Chạy trong thư mục 2.DuLieuHuanLuyen:  python build_bo_sung_hcmc.py   (khoảng 10-20 phút)
# Kết quả: bo_sung_hcmc/train/images, labels, bao_cao_bo_sung.csv (giữ hay bỏ từng ảnh, lý do),
#          thong_ke_bo_sung.md và bo_sung_hcmc.zip để tải lên Kaggle
import csv, io, re, statistics, zipfile
from collections import Counter
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

HERE = Path(__file__).resolve().parent
HCMC = HERE.parent / "1.DuLieuGoc" / "1.raw" / "traffic_sign_hcmc" / "Traffic Sign at HCMC.v21i.yolo26.zip"
V3, OUT = HERE / "dataset_20_v3", HERE / "bo_sung_hcmc"

LOP_20 = ["P.102", "P.103a", "P.106a", "P.123a", "P.123b", "P.124a", "P.127", "P.130", "P.131a", "R.301e", "R.303",
          "R.415", "W.201a", "W.205a", "W.224", "R.302a", "W.245a", "W.207", "P.124c", "W.201b"]
# lớp HCMC -> lớp của bộ 20 lớp (đã đối chiếu bằng ảnh mẫu); lớp HCMC khác thì bỏ khung
DOI = {"P.102": "P.102", "P.103a": "P.103a", "P.106a": "P.106a", "123a": "P.123a", "123b": "P.123b",
       "124a1": "P.124a", "124c": "P.124c", "127-40": "P.127", "127-50": "P.127", "127-60": "P.127", "127-80": "P.127",
       "130": "P.130", "131a": "P.131a", "201a": "W.201a", "201b": "W.201b", "207": "W.207",
       "224": "W.224", "245a": "W.245a", "302a": "R.302a", "303": "R.303"}
# gặp 2 lớp này thì bỏ cả ảnh: '205' gộp giao nhau chữ thập (W.205a) với chữ T, '415a' chưa đối chiếu được với R.415
BO_ANH = {"415a", "205"}
# biển tròn (rộng = cao) và tam giác đều (rộng/cao = 1,1547) dùng để đoán tỉ lệ ảnh gốc
TRON = {"P.101", "P.102", "P.103a", "P.103b", "P.103c", "P.106a", "P.106b", "123a", "123b", "124a1", "124b1", "124c",
        "124e", "127-40", "127-50", "127-60", "127-80", "128", "130", "131a", "131b", "131c", "137", "107", "107a",
        "110a", "111a", "112", "117", "125", "301a", "301b", "301c", "302a", "302b", "303"}
TAM_GIAC = {"201a", "201b", "202a", "202b", "205", "207", "208", "221b", "224", "225", "227", "245a"}
TI_LE = {"16:9": 16 / 9, "4:3": 4 / 3, "1:1": 1.0, "3:4": 3 / 4, "9:16": 9 / 16}
CO = {"16:9": (1138, 640), "4:3": (853, 640), "1:1": (640, 640), "3:4": (640, 853), "9:16": (640, 1138)}
VIDEO = re.compile(r"(IMG_\d+-MOV)", re.I)
DCT = np.array([[np.cos(np.pi * (2 * x + 1) * u / 64) for x in range(32)] for u in range(32)])


def phash(im):
    # giống imagehash.phash: ảnh xám 32x32 -> DCT -> góc 8x8 -> so với trung vị
    d = (DCT @ np.asarray(im.convert("L").resize((32, 32), Image.LANCZOS), dtype=np.float64) @ DCT.T)[:8, :8].flatten()
    return int("".join("1" if b else "0" for b in d > np.median(d)), 2)


def gan_nhat(h, H):
    # khoảng cách Hamming nhỏ nhất từ mã h tới các mã trong H và vị trí của nó
    d = np.bitwise_count(H ^ np.uint64(h))
    return int(d.min()), int(d.argmin())


def doan_ti_le(hop):
    # hop: (lớp, rộng, cao) theo pixel trên ảnh 640x640 -> tên tỉ lệ khung hình hoặc None
    r = [h / w for c, w, h in hop if c in TRON and w > 12 and h > 12]
    r += [h / w * 1.1547 for c, w, h in hop if c in TAM_GIAC and w > 12 and h > 12]
    if not r:
        return None
    a = statistics.median(r)
    ten = min(TI_LE, key=lambda k: abs(np.log(TI_LE[k] / a)))
    return ten if abs(np.log(TI_LE[ten] / a)) < 0.12 else None


# 1. pHash ảnh v3: tách train và val+test, ghi lại mã video có trong val/test
ma, ten_v3, video_kiem = {"train": [], "kiem": []}, {"train": [], "kiem": []}, set()
for sp in ["train", "val", "test"]:
    nhom = "train" if sp == "train" else "kiem"
    for p in sorted((V3 / sp / "images").iterdir()):
        im = Image.open(p)
        im.draft("L", (64, 64))
        ma[nhom].append(phash(im))
        ten_v3[nhom].append(f"{sp}/{p.name}")
        if nhom == "kiem" and VIDEO.search(p.name):
            video_kiem.add(VIDEO.search(p.name).group(1).upper())
H = {k: np.array(v, dtype=np.uint64) for k, v in ma.items()}
print(f"v3: train {len(H['train'])}, val+test {len(H['kiem'])}, {len(video_kiem)} mã video ở val/test")

# 2. chọn ảnh HCMC: train mỗi ảnh gốc có 3 bản xoay ±5° nên chỉ lấy 1, valid và test lấy hết
z = zipfile.ZipFile(HCMC)
ten_hcmc = yaml.safe_load(z.read("data.yaml"))["names"]
chon, da_co = [], set()
for n in sorted(x for x in z.namelist() if "/labels/" in x and x.endswith(".txt")):
    goc = re.sub(r"\.rf\.[0-9a-f]+$", "", Path(n).stem)
    if n.startswith("train/"):
        if goc in da_co:
            continue
        da_co.add(goc)
    chon.append((n, goc))
print(f"{len(chon)} ảnh gốc khác nhau trong bộ HCMC")

# 3. xét từng ảnh: bỏ nếu có lớp chưa chắc, không có biển nào trong 20 lớp, hoặc trùng/gần giống ảnh v3
(OUT / "train" / "images").mkdir(parents=True, exist_ok=True)
(OUT / "train" / "labels").mkdir(parents=True, exist_ok=True)
bao_cao, ten_da_dung = [], set()
for n, goc in chon:
    sp = n.split("/")[0]
    rows = [l.split() for l in z.read(n).decode().splitlines() if len(l.split()) >= 5]
    lop = [ten_hcmc[int(r[0])] for r in rows]
    bc = dict(anh=n.replace("/labels/", "/images/")[:-4] + ".jpg", tap_hcmc=sp, ten_goc=goc, so_khung=len(rows),
              so_khung_giu=0, lop_giu="", ti_le="", ket_qua="bo", ly_do="", ten_moi="")
    bao_cao.append(bc)
    giu = [(LOP_20.index(DOI[c]), r) for c, r in zip(lop, rows) if c in DOI]
    m = VIDEO.search(goc)
    if set(lop) & BO_ANH:
        bc["ly_do"] = "co lop chua chac tuong ung: " + ",".join(sorted(set(lop) & BO_ANH))
        continue
    if not giu:
        bc["ly_do"] = "khong co bien thuoc 20 lop"
        continue
    if m and m.group(1).upper() in video_kiem:
        bc["ly_do"] = f"cung video {m.group(1)} voi val/test v3"
        continue
    im = Image.open(io.BytesIO(z.read(bc["anh"]))).convert("RGB")
    h = phash(im)
    d, i = gan_nhat(h, H["kiem"])
    if d <= 16:  # cỡ hai khung hình liền nhau: coi là rò rỉ sang val/test
        bc["ly_do"] = f"giong anh val/test v3 {ten_v3['kiem'][i]} ({d} bit)"
        continue
    d, i = gan_nhat(h, H["train"])
    if d <= 4:  # gần như trùng ảnh train sẵn có, thêm vào không có ích
        bc["ly_do"] = f"trung anh train v3 {ten_v3['train'][i]} ({d} bit)"
        continue
    # ảnh HCMC bị kéo về 640x640: đoán tỉ lệ gốc từ biển tròn/tam giác rồi kéo lại (nhãn YOLO không đổi)
    W, Hh = im.size
    tl = doan_ti_le([(c, float(r[3]) * W, float(r[4]) * Hh) for c, r in zip(lop, rows)])
    if tl and CO[tl] != im.size:
        im = im.resize(CO[tl], Image.BICUBIC)
    ten_moi = f"hcmc_{sp}_{goc}"
    while ten_moi.lower() in ten_da_dung:  # Windows không phân biệt hoa thường trong tên file
        ten_moi += "_b"
    ten_da_dung.add(ten_moi.lower())
    im.save(OUT / "train" / "images" / f"{ten_moi}.jpg", quality=92)
    (OUT / "train" / "labels" / f"{ten_moi}.txt").write_text("".join(f"{c} {' '.join(r[1:5])}\n" for c, r in giu))
    bc.update(ket_qua="giu", so_khung_giu=len(giu), lop_giu=",".join(LOP_20[c] for c, _ in giu),
              ti_le=tl or "khong doan duoc (giu 640x640)", ten_moi=ten_moi, phash=h)

# 4. báo cáo từng ảnh và thống kê
with open(OUT / "bao_cao_bo_sung.csv", "w", newline="", encoding="utf-8-sig") as f:
    w = csv.DictWriter(f, fieldnames=["anh", "tap_hcmc", "ten_goc", "so_khung", "so_khung_giu", "lop_giu", "ti_le",
                                      "ket_qua", "ly_do", "ten_moi"], extrasaction="ignore")
    w.writeheader()
    w.writerows(bao_cao)
giu = [b for b in bao_cao if b["ket_qua"] == "giu"]
# đếm gần đúng số tấm biển mới: gom ảnh giữ lại có pHash cách nhau <= 16 bit
M = np.array([b["phash"] for b in giu], dtype=np.uint64)
cha = list(range(len(M)))
def goc_cum(i):
    while cha[i] != i:
        i = cha[i]
    return i
for i in range(len(M)):
    for j in np.nonzero(np.bitwise_count(M[i + 1:] ^ M[i]) <= 16)[0]:
        cha[goc_cum(i)] = goc_cum(i + 1 + int(j))
so_cum = len({goc_cum(i) for i in range(len(M))})
ly_do = Counter(re.sub(r" (IMG_\d+-MOV|train/|val/|test/).*", "", b["ly_do"].split(" (")[0].split(":")[0]) if b["ket_qua"] == "bo"
                else "giu" for b in bao_cao)
them = Counter(c for b in giu for c in b["lop_giu"].split(","))
md = [f"# Bổ sung từ Traffic Sign at HCMC (Roboflow, CC BY 4.0)", "",
      f"Ảnh gốc khác nhau: {len(chon)}. Giữ: {len(giu)} ảnh, khoảng {so_cum} cụm (pHash ≤ 16 bit).", "",
      "## Lý do bỏ", ""] + [f"- {k}: {v}" for k, v in ly_do.most_common()]
md += ["", "## Tỉ lệ ảnh đoán được", ""] + [f"- {k}: {v}" for k, v in Counter(b["ti_le"] for b in giu).most_common()]
md += ["", "## Số khung thêm vào train theo lớp", "", "| Lớp | Thêm |", "|---|---|"] + [f"| {c} | {them[c]} |" for c in LOP_20]
(OUT / "thong_ke_bo_sung.md").write_text("\n".join(md) + "\n", encoding="utf-8")
print("\n".join(md))

# 5. nén thư mục train để tải lên Kaggle (ảnh JPEG không cần nén lại)
with zipfile.ZipFile(str(OUT) + ".zip", "w", zipfile.ZIP_STORED) as zf:
    for p in sorted((OUT / "train").rglob("*.*")):
        zf.write(p, p.relative_to(HERE))
    zf.write(OUT / "thong_ke_bo_sung.md", f"{OUT.name}/thong_ke_bo_sung.md")
print("Xong:", str(OUT) + ".zip")
