# Gộp 2 nguồn đã lọc, bỏ ảnh trùng, gom ảnh thành cụm rồi chia cụm vào train/val/test (70/15/15).
# Chạy trong thư mục 2.DuLieuHuanLuyen (sau filter_dataset_20.py):  python build_dataset_20.py
# Cách chia ban đầu (chưa sửa nhãn, chỉ cân theo lớp): đặt TEN = "dataset_20_v2", SUA_NHAN = None, THEO_NGUON = False.
# Nếu bị ngắt giữa lúc chép ảnh, xóa thư mục kết quả rồi chạy lại.
import csv, re, shutil, sys
from collections import Counter, defaultdict
from pathlib import Path

import imagehash
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
DATA1 = HERE.parent / "1.DuLieuGoc"
sys.path.insert(0, str(DATA1))
from class_map_20 import NAMES, NAMES_VI, NC

TEN = "dataset_20_v3"
SUA_NHAN = "sua_nhan.csv"  # file vá nhãn sau khi rà soát
THEO_NGUON = True          # chia cân theo cặp (lớp, nguồn) thay vì chỉ theo lớp
SEED = 42
NGUON = ["vnts_kaggle", "roboflow_qcvn"]
SPLITS, TI_LE = ("train", "val", "test"), (0.70, 0.15, 0.15)
VIDEO = re.compile(r"(mov|mp4|avi|_out|frame)", re.I)  # tên ảnh có mã video


def va_nhan(dong, cac_sua):
    # áp các thao tác vá (them / doi_lop / xoa); khung cần sửa tìm theo lớp cũ + tọa độ
    ma = {n: i for i, n in NAMES.items()}
    rows = [l.split() for l in dong]
    for s in cac_sua:
        box = [float(s[k]) for k in ("cx", "cy", "w", "h")]
        if s["hanh_dong"] == "them":
            rows.append([str(ma[s["lop"]])] + [f"{v:.6f}" for v in box])
            continue
        i = [i for i, r in enumerate(rows) if int(r[0]) == ma[s["lop_cu"]]
             and all(abs(float(a) - b) < 2e-3 for a, b in zip(r[1:5], box))][0]
        if s["hanh_dong"] == "doi_lop":
            rows[i][0] = str(ma[s["lop"]])
        else:
            rows.pop(i)
    return [" ".join(r) for r in rows]


def doc_du_lieu(sua_nhan=None):
    # đọc manifest + nhãn của từng nguồn, vá nhãn nếu có file vá
    sua, da_ap = defaultdict(list), 0
    if sua_nhan:
        for r in csv.DictReader(open(HERE / sua_nhan, encoding="utf-8")):
            sua[r["ten_anh"]].append(r)
    items = []
    for src in NGUON:
        d = DATA1 / "2.filtered" / src
        for r in csv.DictReader(open(d / "manifest.csv", encoding="utf-8")):
            lbl = d / "labels" / f"{r['name']}.txt"
            dong = [l for l in lbl.read_text(encoding="utf-8").splitlines() if l.strip()]
            da_va = None
            if r["name"] in sua:
                da_va = va_nhan(dong, sua[r["name"]])
                da_ap += len(sua[r["name"]])
            cls = Counter(int(l.split()[0]) for l in (dong if da_va is None else da_va))
            m = re.match(r"^(.*?)(\d+)$", r["orig_stem"])  # tên = chuỗi video + số thứ tự khung
            items.append(dict(key=f"{src}/{r['name']}", name=r["name"], source=src, image=DATA1 / r["image"],
                              label=lbl, cls=cls, patched=da_va, n_obj=sum(cls.values()),
                              seq=f"{src}:{m.group(1)}" if m else f"{src}:{r['orig_stem']}",
                              idx=int(m.group(2)) if m else 0,
                              strat=Counter({f"{k}|{src}": v for k, v in cls.items()})))
    if sua_nhan:
        print(f"Đã áp {da_ap}/{sum(map(len, sua.values()))} thao tác vá nhãn")
    return items


def tinh_phash(items):
    # pHash 64 bit của từng ảnh, lưu vào _cache/phash.csv để lần sau khỏi tính lại
    f = HERE / "_cache" / "phash.csv"
    f.parent.mkdir(exist_ok=True)
    cache = {k: int(h, 16) for k, h in csv.reader(open(f, encoding="utf-8"))} if f.exists() else {}
    with open(f, "a", newline="", encoding="utf-8") as fo:
        for it in items:
            if it["key"] not in cache:
                im = Image.open(it["image"])
                im.draft("L", (im.width // 4, im.height // 4))  # giải mã JPEG nhỏ cho nhanh
                cache[it["key"]] = int(str(imagehash.phash(im)), 16)
                csv.writer(fo).writerow([it["key"], f"{cache[it['key']]:016x}"])
    return np.array([cache[it["key"]] for it in items], dtype=np.uint64)


def goc(p, a):  # union-find: tìm gốc của nhóm
    while p[a] != a:
        p[a] = p[p[a]]
        a = p[a]
    return a


def noi(p, a, b):  # gộp hai nhóm, lấy gốc có số nhỏ hơn
    a, b = goc(p, a), goc(p, b)
    if a != b:
        p[max(a, b)] = min(a, b)


def gom_cum(items, H):
    # 1. cặp ảnh có pHash cách nhau <= 4 bit
    cap = []
    for i0 in range(0, len(H), 256):
        d = np.bitwise_count(H[i0:i0 + 256, None] ^ H[None, :])
        for a, b in zip(*np.where(d <= 4)):
            if b > i0 + a:
                cap.append((i0 + int(a), int(b), int(d[a, b])))
    # 2. ảnh cách nhau <= 2 bit coi là trùng: giữ ảnh nhiều biển nhất
    p = list(range(len(items)))
    for i, j, d in cap:
        if d <= 2:
            noi(p, i, j)
    cum_trung = defaultdict(list)
    for i in range(len(items)):
        cum_trung[goc(p, i)].append(i)
    giu, bo = [], []
    for ms in cum_trung.values():
        ms.sort(key=lambda i: (-items[i]["n_obj"], NGUON.index(items[i]["source"]), items[i]["name"]))
        giu.append(ms[0])
        bo += [[items[m]["key"], items[ms[0]]["key"]] for m in ms[1:]]
    giu.sort()
    print(f"Ảnh trùng bị bỏ: {len(bo)} -> còn {len(giu)} ảnh")
    # 3. gom cụm: khung liền nhau cùng video (<= 16 bit), cả video nếu tên có mã video, ảnh giống nhau (<= 4 bit)
    moi = {cu: k for k, cu in enumerate(giu)}
    kitems, KH = [items[i] for i in giu], H[giu]
    p = list(range(len(kitems)))
    theo_video = defaultdict(list)
    for k, it in enumerate(kitems):
        theo_video[it["seq"]].append(k)
    for seq, ks in theo_video.items():
        ks.sort(key=lambda k: kitems[k]["idx"])
        ca_video = bool(VIDEO.search(seq.split(":", 1)[1]))
        for x, y in zip(ks, ks[1:]):
            if ca_video or np.bitwise_count(KH[x] ^ KH[y]) <= 16:
                noi(p, x, y)
    for i, j, d in cap:
        if i in moi and j in moi:
            noi(p, moi[i], moi[j])
    nhom = defaultdict(list)
    for k in range(len(kitems)):
        nhom[goc(p, k)].append(k)
    print(f"Số cụm: {len(nhom)}")
    return kitems, nhom, bo


def chia_cum(nhom, kitems, seed, field):
    # cụm có lớp hiếm xếp trước, cụm lớn xếp trước; mỗi cụm vào tập đang thiếu lớp đó nhiều nhất
    tong = Counter()
    for it in kitems:
        tong.update(it[field])
    ds = []
    for g, ms in nhom.items():
        c = Counter()
        for m in ms:
            c.update(kitems[m][field])
        ds.append((min(tong[k] for k in c) if c else 10**9, -sum(c.values()), g, c, len(ms)))
    rng = np.random.default_rng(seed)
    hoa = {x[2]: rng.random() for x in ds}  # gỡ hòa ngẫu nhiên theo seed
    ds.sort(key=lambda x: (x[0], x[1], hoa[x[2]]))
    cur, cur_anh, chia = {s: Counter() for s in SPLITS}, Counter(), {}
    uu_tien = {"train": 0.002, "test": 0.001, "val": 0.0}
    for _, _, g, c, n in ds:
        tot, diem_tot = "train", None
        for s, r in zip(SPLITS, TI_LE):
            # val/test không nhận quá max(1,5 lần chỉ tiêu, 35%) số biển của một lớp; tỉ lệ 15% thì giới hạn thực là 35% (cụm quá lớn thì vào train)
            if s != "train" and any(cur[s][k] + v > max(1.5 * r * tong[k], 0.35 * tong[k]) for k, v in c.items()):
                continue
            diem = sum((v / tong[k]) * (r * tong[k] - cur[s][k]) / (r * tong[k]) for k, v in c.items())
            diem += 0.1 * (r * len(kitems) - cur_anh[s]) / (r * len(kitems)) + uu_tien[s]
            if field == "strat" and s == "test" and any(cur["test"][k] == 0 for k in c):
                diem += 0.05  # cặp (lớp, nguồn) chưa có ở test thì ưu tiên test
            if diem_tot is None or diem > diem_tot:
                tot, diem_tot = s, diem
        chia[g] = tot
        cur[tot].update(c)
        cur_anh[tot] += n
    return chia


if __name__ == "__main__":
    items = doc_du_lieu(SUA_NHAN)
    H = tinh_phash(items)
    kitems, nhom, bo = gom_cum(items, H)
    chia = chia_cum(nhom, kitems, SEED, "strat" if THEO_NGUON else "cls")
    tap = {k: chia[g] for g, ms in nhom.items() for k in ms}
    out = HERE / TEN
    out.mkdir(exist_ok=True)

    # ghi cách chia, ảnh trùng đã bỏ, data.yaml
    gom = {k: g for g, ms in nhom.items() for k in ms}
    with open(out / "splits.csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([["key", "split", "group"]] + sorted([it["key"], tap[k], gom[k]] for k, it in enumerate(kitems)))
    with open(out / "duplicates_removed.csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([["removed", "kept_instead"]] + bo)
    yaml = ["# Bộ dữ liệu 20 lớp biển báo giao thông Việt Nam (QCVN 41:2024/BGTVT)",
            "# Không ghi 'path': Ultralytics tự lấy thư mục chứa file này làm gốc.",
            "# Khi train: model.train(data='<đường dẫn tuyệt đối>/data.yaml', fliplr=0.0, ...)",
            "train: train/images", "val: val/images", "test: test/images", "", f"nc: {NC}", "names:"]
    (out / "data.yaml").write_text("\n".join(yaml + [f"  {c}: {NAMES[c]}" for c in range(NC)]) + "\n", encoding="utf-8")

    # thống kê số ảnh, số biển theo tập, theo lớp và theo nguồn (K = Kaggle, R = Roboflow) -> stats.md
    so_anh, so_bien, theo_nguon = Counter(), {s: Counter() for s in SPLITS}, defaultdict(Counter)
    for k, it in enumerate(kitems):
        so_anh[tap[k], it["source"]] += 1
        so_bien[tap[k]].update(it["cls"])
        for c, v in it["cls"].items():
            theo_nguon[tap[k]][c, it["source"]] += v
    md = [f"# Thống kê {TEN}", "", f"Tỉ lệ chia: {list(TI_LE)} · ngưỡng trùng 2 · ngưỡng cụm 16/4 · seed {SEED}", "",
          "| Tập | Số ảnh | Số đối tượng |", "| --- | --- | --- |"]
    md += [f"| {s} | {so_anh[s, NGUON[0]] + so_anh[s, NGUON[1]]} | {sum(so_bien[s].values())} |" for s in SPLITS]
    md += ["", "| Nguồn | train | val | test |", "| --- | --- | --- | --- |"]
    md += [f"| {n} | " + " | ".join(str(so_anh[s, n]) for s in SPLITS) + " |" for n in NGUON]
    md += ["", "| ID | Mã | Tên biển | train | val | test | Tổng |", "| --- | --- | --- | --- | --- | --- | --- |"]
    md += [f"| {c} | {NAMES[c]} | {NAMES_VI[c]} | " + " | ".join(str(so_bien[s][c]) for s in SPLITS)
           + f" | {sum(so_bien[s][c] for s in SPLITS)} |" for c in range(NC)]
    thieu = [f"{NAMES[c]} chỉ có {so_bien['test'][c]} mẫu test" for c in range(NC) if so_bien["test"][c] < 20]
    if thieu:
        md += ["", "Lớp còn thiếu mẫu kiểm thử (cần bổ sung dữ liệu): " + "; ".join(thieu)]
    md += ["", "Số đối tượng theo nguồn (K = vnts_kaggle, R = roboflow_qcvn):", "",
           "| Mã | train K/R | val K/R | test K/R |", "| --- | --- | --- | --- |"]
    md += [f"| {NAMES[c]} | " + " | ".join(f"{theo_nguon[s][c, NGUON[0]]}/{theo_nguon[s][c, NGUON[1]]}" for s in SPLITS)
           + " |" for c in range(NC)]
    if SUA_NHAN:
        md += ["", f"Nhãn đã vá theo {SUA_NHAN} trước khi chia."]
    if THEO_NGUON:
        md += ["", "Chỉ tiêu chia tính theo cặp (lớp, nguồn) (--theo-nguon)."]
    (out / "stats.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md[4:9]))

    # chép ảnh và nhãn (nhãn đã vá thì ghi nội dung mới)
    for s in SPLITS:
        (out / s / "images").mkdir(parents=True, exist_ok=True)
        (out / s / "labels").mkdir(parents=True, exist_ok=True)
    for k, it in enumerate(kitems):
        s = tap[k]
        shutil.copyfile(it["image"], out / s / "images" / (it["name"] + it["image"].suffix.lower()))
        if it["patched"] is not None:
            (out / s / "labels" / f"{it['name']}.txt").write_text("\n".join(it["patched"]) + "\n", encoding="utf-8")
        else:
            shutil.copyfile(it["label"], out / s / "labels" / f"{it['name']}.txt")
    print("Xong:", out)
