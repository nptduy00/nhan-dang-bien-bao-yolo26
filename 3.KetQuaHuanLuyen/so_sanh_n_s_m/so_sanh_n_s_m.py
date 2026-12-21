# So sánh YOLO26 n, s, m (đợt 1, cùng dataset_20_v3): bảng tổng, bảng từng lớp và hai hình cho báo cáo.
# Chạy trong thư mục so_sanh_n_s_m:  python so_sanh_n_s_m.py
# Đọc ở thư mục cha: yolo26<cỡ>/yolo26<cỡ>/results.csv và yolo26<cỡ>/yolo26<cỡ>_test/tung_lop.csv
import csv
import statistics as st
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parent
KQ = OUT.parent
plt.rcParams.update({"font.family": ["Times New Roman", "Liberation Serif", "DejaVu Serif"], "font.size": 12,
                     "axes.spines.top": False, "axes.spines.right": False})
MAU = {"n": "#2a78d6", "s": "#eb6834", "m": "#1baf7a"}  # 3 màu vẫn phân biệt được với người mù màu
# tham số, GFLOPs (model.info() sau khi fuse, 20 lớp, ảnh 640) và nơi huấn luyện
THONG_TIN = {"n": ("2,39 triệu", "5,4", "Colab, 1×T4"), "s": ("9,47 triệu", "20,8", "Colab, 1×T4"),
             "m": ("20,36 triệu", "68,2", "Kaggle, 2×T4")}

tl = {k: {r["Class"]: r for r in csv.DictReader(open(KQ / f"yolo26{k}" / f"yolo26{k}_test" / "tung_lop.csv", encoding="utf-8"))} for k in "nsm"}
rs = {k: list(csv.DictReader(open(KQ / f"yolo26{k}" / f"yolo26{k}" / "results.csv", encoding="utf-8"))) for k in "nsm"}
lops = list(tl["n"])
tb = lambda k, cot: 100 * st.mean(float(r[cot]) for r in tl[k].values())  # trung bình 20 lớp (cách Ultralytics tính)
vn = lambda x, d=1: f"{x:.{d}f}".replace(".", ",")
tot_nhat = lambda r: max(r, key=lambda x: float(x["metrics/mAP50-95(B)"]))  # epoch của best.pt: Ultralytics 8.4.196 chọn theo mAP@0.5:0.95 trên val

# bảng tổng
tong = []
for k in "nsm":
    r, fit = rs[k], tot_nhat(rs[k])
    tong.append({"mo_hinh": f"YOLO26{k}", "tham_so": THONG_TIN[k][0], "GFLOPs": THONG_TIN[k][1], "noi_huan_luyen": THONG_TIN[k][2],
                 "thoi_gian_150_epoch_gio": vn(float(r[-1]["time"]) / 3600), "giay_moi_epoch": vn(float(r[-1]["time"]) / 150, 0),
                 "epoch_tot_nhat": fit["epoch"], "val_mAP50_tot_nhat": vn(100 * float(fit["metrics/mAP50(B)"])),
                 "val_mAP50_epoch_150": vn(100 * float(r[-1]["metrics/mAP50(B)"])), "test_P": vn(tb(k, "Box-P")),
                 "test_R": vn(tb(k, "Box-R")), "test_mAP50": vn(tb(k, "mAP50")), "test_mAP50_95": vn(tb(k, "mAP50-95"))})
with open(OUT / "bang_tong_n_s_m.csv", "w", newline="", encoding="utf-8-sig") as f:
    w = csv.DictWriter(f, fieldnames=list(tong[0]))
    w.writeheader()
    w.writerows(tong)

# bảng từng lớp, xếp theo bản m từ yếu đến mạnh
thu_tu = sorted(lops, key=lambda c: float(tl["m"][c]["mAP50"]))
with open(OUT / "bang_tung_lop_n_s_m.csv", "w", newline="", encoding="utf-8-sig") as f:
    w = csv.writer(f)
    w.writerow(["lop", "so_doi_tuong_test", "mAP50_n", "mAP50_s", "mAP50_m", "m_tru_s", "mAP50_95_n", "mAP50_95_s", "mAP50_95_m"])
    for c in thu_tu:
        v = [100 * float(tl[k][c]["mAP50"]) for k in "nsm"]
        w.writerow([c, tl["m"][c]["Instances"]] + [vn(x) for x in v] + [vn(v[2] - v[1])] + [vn(100 * float(tl[k][c]["mAP50-95"])) for k in "nsm"])

# hình 1: mAP@0.5 từng lớp, mỗi hàng một lớp, ba chấm là n, s, m
hang = thu_tu + ["Trung bình"]
fig, ax = plt.subplots(figsize=(8.2, 8.6))
for i, c in enumerate(hang):
    v = [tb(k, "mAP50") if c == "Trung bình" else 100 * float(tl[k][c]["mAP50"]) for k in "nsm"]
    y = i + (0.6 if c == "Trung bình" else 0)
    ax.plot([min(v), max(v)], [y, y], color="#c9c8c3", lw=2, zorder=1)
    for k, x in zip("nsm", v):
        ax.scatter(x, y, s=64, color=MAU[k], edgecolor="white", zorder=3, label=f"YOLO26{k}" if i == 0 else None)
ax.set_yticks([i + (0.6 if c == "Trung bình" else 0) for i, c in enumerate(hang)])
ax.set_yticklabels([f"{c} ({tl['m'][c]['Instances']})" for c in thu_tu] + ["Trung bình 20 lớp"])
ax.axvline(90, color="gray", ls="--")
ax.text(89, len(hang) + 0.2, "chỉ tiêu 90%", ha="right", color="gray", fontsize=11)
ax.set_xlim(0, 102)
ax.set_xlabel("mAP@0.5 trên tập kiểm thử (%)")
ax.grid(axis="x", color="#e4e3df")
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False)
fig.text(0.01, 0.005, "Số trong ngoặc: số biển của lớp đó trong tập kiểm thử. Xếp theo kết quả của YOLO26m.", color="gray", fontsize=10)
fig.tight_layout(rect=(0, 0.02, 1, 1))
fig.savefig(OUT / "hinh_map_tung_lop_n_s_m.png", dpi=200)

# hình 2: mAP@0.5 trên tập val theo epoch, chấm tròn là epoch của best.pt
fig, ax = plt.subplots(figsize=(8.2, 4.6))
for k in "nsm":
    fit = tot_nhat(rs[k])
    ax.plot([int(r["epoch"]) for r in rs[k]], [100 * float(r["metrics/mAP50(B)"]) for r in rs[k]], color=MAU[k], lw=2,
            label=f"YOLO26{k} (tốt nhất ở epoch {fit['epoch']})")
    ax.scatter(int(fit["epoch"]), 100 * float(fit["metrics/mAP50(B)"]), s=64, color=MAU[k], edgecolor="white", zorder=4)
ax.set_xlim(0, 165)
ax.set_ylim(30, 90)
ax.set_xlabel("Epoch")
ax.set_ylabel("mAP@0.5 trên tập val (%)")
ax.grid(axis="y", color="#e4e3df")
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False, fontsize=11)
fig.text(0.01, 0.005, "Chấm tròn: epoch tốt nhất (best.pt). Cả ba cỡ cùng tham số: 150 epoch, batch 16, ảnh 640, seed 0.", color="gray", fontsize=10)
fig.tight_layout(rect=(0, 0.03, 1, 1))
fig.savefig(OUT / "hinh_map_theo_epoch_n_s_m.png", dpi=200)
for t in tong:
    print(t)
