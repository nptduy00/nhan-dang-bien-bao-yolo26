# Đo rò rỉ: bao nhiêu % ảnh test có một ảnh gần như y hệt (pHash cách <= 8 bit) nằm trong train.
# So cách chia theo cụm của build_dataset_20.py với cách chia ngẫu nhiên 80/10/10 trên phần Kaggle (5 lần).
# Chạy trong thư mục 2.DuLieuHuanLuyen:  python check_leak_20.py
import csv
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TEN, NGUONG = "dataset_20_v3", 8

H = {k: int(h, 16) for k, h in csv.reader(open(HERE / "_cache" / "phash.csv", encoding="utf-8"))}
rows = list(csv.DictReader(open(HERE / TEN / "splits.csv", encoding="utf-8")))


def ro_ri(ten, test, train):
    # với mỗi ảnh test lấy khoảng cách tới ảnh train giống nó nhất
    test = np.array([H[k] for k in test], dtype=np.uint64)
    train = np.array([H[k] for k in train], dtype=np.uint64)
    md = np.concatenate([np.bitwise_count(test[i:i + 128, None] ^ train[None, :]).min(1) for i in range(0, len(test), 128)])
    print(f"{ten:38s} {len(md):5d} ảnh test | gần như y hệt (<= {NGUONG} bit): {np.mean(md <= NGUONG) * 100:5.1f}%"
          f" | khoảng cách gần nhất, trung vị: {np.median(md):.0f} bit")
    return np.mean(md <= NGUONG)


kaggle = [r for r in rows if r["key"].startswith("vnts_kaggle/")]
for ten, rs in (("Chia theo cụm, phần vnts_kaggle", kaggle), ("Chia theo cụm, toàn bộ", rows)):
    ro_ri(ten, [r["key"] for r in rs if r["split"] == "test"], [r["key"] for r in rs if r["split"] == "train"])

keys = [r["key"] for r in kaggle]
ti_le = []
for seed in range(5):
    idx = np.random.default_rng(seed).permutation(len(keys))
    n_tr, n_va = int(0.8 * len(keys)), int(0.1 * len(keys))
    ti_le.append(ro_ri(f"Ngẫu nhiên 80/10/10, seed {seed}", [keys[i] for i in idx[n_tr + n_va:]], [keys[i] for i in idx[:n_tr]]))
print(f"=> Chia ngẫu nhiên: trung bình {np.mean(ti_le) * 100:.1f}% ảnh test có ảnh gần như y hệt trong train")
