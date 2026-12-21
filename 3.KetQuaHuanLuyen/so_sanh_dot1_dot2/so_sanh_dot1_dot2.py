# So sánh đợt 1 (dataset_20_v3) và đợt 2 (thêm ảnh Traffic Sign at HCMC vào train), cùng tập test 743 ảnh.
# Chạy trong thư mục so_sanh_dot1_dot2:  python so_sanh_dot1_dot2.py
# Đọc ở thư mục cha: results.csv, tung_lop.csv của 5 mô hình và phan_tich_loi/<tên>_best_doi_tuong.csv (nếu có)
# Kết quả: 4 bảng CSV (tổng, từng lớp, đúng/nhầm/sót, theo kích thước biển) và 2 hình
import csv
import statistics as st
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parent
KQ = OUT.parent
plt.rcParams.update({"font.family": ["Times New Roman", "Liberation Serif", "DejaVu Serif"], "font.size": 12,
                     "axes.spines.top": False, "axes.spines.right": False})
MAU = {"n": "#2a78d6", "s": "#eb6834", "m": "#1baf7a"}
# (cỡ, đợt) -> (thư mục, nơi huấn luyện)
MO_HINH = {("n", 1): ("yolo26n", "Colab, 1×T4"), ("s", 1): ("yolo26s", "Colab, 1×T4"), ("m", 1): ("yolo26m", "Kaggle, 2×T4"),
           ("n", 2): ("yolo26n_bosung", "Kaggle, 2×T4"), ("s", 2): ("yolo26s_bosung", "Kaggle, 2×T4")}
TEN = {k: f"YOLO26{k[0]} đợt {k[1]}" for k in MO_HINH}

tl = {k: {r["Class"]: r for r in csv.DictReader(open(KQ / d / f"{d}_test" / "tung_lop.csv", encoding="utf-8"))} for k, (d, _) in MO_HINH.items()}
rs = {k: list(csv.DictReader(open(KQ / d / d / "results.csv", encoding="utf-8"))) for k, (d, _) in MO_HINH.items()}
lops = list(tl["n", 1])
tb = lambda k, cot: 100 * st.mean(float(r[cot]) for r in tl[k].values())
lop = lambda k, c, cot="mAP50": 100 * float(tl[k][c][cot])
vn = lambda x, d=1: f"{x:.{d}f}".replace(".", ",")
tot_nhat = lambda r: max(r, key=lambda x: float(x["metrics/mAP50-95(B)"]))  # epoch của best.pt: Ultralytics 8.4.196 chọn theo mAP@0.5:0.95 trên val

# bảng tổng
tong = []
for k, (d, may) in MO_HINH.items():
    r, fit = rs[k], tot_nhat(rs[k])
    tong.append({"mo_hinh": TEN[k], "anh_train": 3478 if k[1] == 1 else 5838, "noi_huan_luyen": may,
                 "thoi_gian_150_epoch_gio": vn(float(r[-1]["time"]) / 3600), "giay_moi_epoch": vn(float(r[-1]["time"]) / 150, 0),
                 "epoch_tot_nhat": fit["epoch"], "val_mAP50_tot_nhat": vn(100 * float(fit["metrics/mAP50(B)"])),
                 "val_mAP50_epoch_150": vn(100 * float(r[-1]["metrics/mAP50(B)"])), "test_P": vn(tb(k, "Box-P")),
                 "test_R": vn(tb(k, "Box-R")), "test_mAP50": vn(tb(k, "mAP50")), "test_mAP50_95": vn(tb(k, "mAP50-95")),
                 "so_lop_dat_80": sum(lop(k, c) >= 80 for c in lops), "so_lop_dat_90": sum(lop(k, c) >= 90 for c in lops)})
with open(OUT / "bang_tong_dot1_dot2.csv", "w", newline="", encoding="utf-8-sig") as f:
    w = csv.DictWriter(f, fieldnames=list(tong[0]))
    w.writeheader()
    w.writerows(tong)

# bảng từng lớp, xếp theo s đợt 2 từ yếu đến mạnh
thu_tu = sorted(lops, key=lambda c: lop(("s", 2), c))
with open(OUT / "bang_tung_lop_dot1_dot2.csv", "w", newline="", encoding="utf-8-sig") as f:
    w = csv.writer(f)
    w.writerow(["lop", "so_doi_tuong_test", "mAP50_n1", "mAP50_n2", "n2_tru_n1", "mAP50_s1", "mAP50_s2", "s2_tru_s1",
                "mAP50_m1", "R_s1", "R_s2", "mAP50_95_n2", "mAP50_95_s2"])
    for c in thu_tu:
        n1, n2, s1, s2, m1 = (lop(k, c) for k in [("n", 1), ("n", 2), ("s", 1), ("s", 2), ("m", 1)])
        w.writerow([c, tl["s", 2][c]["Instances"], vn(n1), vn(n2), vn(n2 - n1), vn(s1), vn(s2), vn(s2 - s1), vn(m1),
                    vn(lop(("s", 1), c, "Box-R")), vn(lop(("s", 2), c, "Box-R")), vn(lop(("n", 2), c, "mAP50-95")), vn(lop(("s", 2), c, "mAP50-95"))])

# đúng / nhầm / sót từng lớp và tỉ lệ đúng theo kích thước biển (từ phan_tich_lop_yeu.py, ngưỡng 0,25)
dt = {k: list(csv.DictReader(open(KQ / d / "phan_tich_loi" / f"{d}_best_doi_tuong.csv", encoding="utf-8-sig")))
      for k, (d, _) in MO_HINH.items() if (KQ / d / "phan_tich_loi" / f"{d}_best_doi_tuong.csv").exists()}
with open(OUT / "bang_dung_nham_sot_dot1_dot2.csv", "w", newline="", encoding="utf-8-sig") as f:
    w = csv.writer(f)
    w.writerow(["lop"] + [f"{TEN[k]} (đúng/nhầm/sót; nhầm sang)" for k in dt])
    for c in thu_tu:
        o = [c]
        for k in dt:
            rr = [r for r in dt[k] if r["lop"] == c]
            dem = Counter(r["ket_qua"] for r in rr)
            nham = Counter(r["du_doan"] for r in rr if r["ket_qua"] == "nham_lop")
            o.append(f"{dem['dung']}/{dem['nham_lop']}/{dem['bo_sot']}" + (f"; {', '.join(f'{a} {b}' for a, b in nham.most_common(2))}" if nham else ""))
        w.writerow(o)
with open(OUT / "bang_theo_kich_thuoc_dot1_dot2.csv", "w", newline="", encoding="utf-8-sig") as f:
    w = csv.writer(f)
    w.writerow(["kich_thuoc_canh_dai_px", "so_bien"] + [f"ti_le_dung_{TEN[k]}" for k in dt])
    for a, b in [(0, 15), (15, 25), (25, 40), (40, 80), (80, 100000)]:
        g = {k: [r for r in dt[k] if a <= float(r["kich_thuoc"]) < b] for k in dt}
        w.writerow([f"{a}–{b}" if b < 100000 else f"≥{a}", len(next(iter(g.values())))]
                   + [vn(100 * sum(r["ket_qua"] == "dung" for r in g[k]) / len(g[k]), 0) for k in dt])

# hình 1: mAP@0.5 từng lớp, vòng rỗng là đợt 1, chấm đặc là đợt 2, vạch xám là m đợt 1
hang = thu_tu + ["Trung bình"]
fig, axes = plt.subplots(1, 2, figsize=(10.4, 8.8), sharey=True)
for ax, co in zip(axes, "ns"):
    for i, c in enumerate(hang):
        y = i + (0.6 if c == "Trung bình" else 0)
        v1, v2, vm = ((tb(k, "mAP50") if c == "Trung bình" else lop(k, c)) for k in [(co, 1), (co, 2), ("m", 1)])
        ax.plot([v1, v2], [y, y], color="#c9c8c3", lw=2, zorder=1)
        ax.scatter(vm, y, marker="|", s=90, color="gray", zorder=2)
        ax.scatter(v1, y, s=60, facecolor="white", edgecolor=MAU[co], linewidth=2, zorder=3)
        ax.scatter(v2, y, s=64, color=MAU[co], zorder=4)
    ax.axvline(90, color="gray", ls="--")
    ax.text(89, len(hang) + 0.25, "mục tiêu 90%", ha="right", color="gray", fontsize=11)
    ax.set_xlim(0, 102)
    ax.set_xlabel("mAP@0.5 trên tập kiểm thử (%)")
    ax.set_title(f"YOLO26{co}", pad=26)
    ax.grid(axis="x", color="#e4e3df")
axes[0].set_yticks([i + (0.6 if c == "Trung bình" else 0) for i, c in enumerate(hang)])
axes[0].set_yticklabels([f"{c} ({tl['s', 2][c]['Instances']})" for c in thu_tu] + ["Trung bình 20 lớp"])
fig.legend(handles=[plt.Line2D([], [], marker="o", ls="", markerfacecolor="white", markeredgecolor="gray", markeredgewidth=2, label="Đợt 1 (dataset_20_v3)"),
                    plt.Line2D([], [], marker="o", ls="", color="gray", label="Đợt 2 (bổ sung ảnh HCMC)"),
                    plt.Line2D([], [], marker="|", ls="", color="gray", markersize=10, label="YOLO26m đợt 1 (mốc)")],
           loc="upper center", ncol=3, frameon=False)
fig.text(0.01, 0.005, "Cùng tập kiểm thử 743 ảnh. Số trong ngoặc: số biển của lớp trong tập kiểm thử. Xếp theo kết quả YOLO26s đợt 2.",
         color="gray", fontsize=10)
fig.tight_layout(rect=(0, 0.02, 1, 0.96))
fig.savefig(OUT / "hinh_map_tung_lop_dot1_dot2.png", dpi=200)

# hình 2: mAP@0.5 trên tập val theo epoch, đợt 1 nét đứt, đợt 2 nét liền
fig, ax = plt.subplots(figsize=(8.6, 4.8))
for k in [("n", 1), ("s", 1), ("m", 1), ("n", 2), ("s", 2)]:
    fit = tot_nhat(rs[k])
    ax.plot([int(r["epoch"]) for r in rs[k]], [100 * float(r["metrics/mAP50(B)"]) for r in rs[k]], color=MAU[k[0]],
            lw=2 if k[1] == 2 else 1.4, ls="-" if k[1] == 2 else "--", label=f"{TEN[k]} (tốt nhất: epoch {fit['epoch']})")
    ax.scatter(int(fit["epoch"]), 100 * float(fit["metrics/mAP50(B)"]), s=60, color=MAU[k[0]] if k[1] == 2 else "white",
               edgecolor=MAU[k[0]], linewidth=2, zorder=4)
ax.set_xlim(0, 152)
ax.set_ylim(30, 90)
ax.set_xlabel("Epoch")
ax.set_ylabel("mAP@0.5 trên tập kiểm định (%)")
ax.grid(axis="y", color="#e4e3df")
ax.legend(loc="lower right", frameon=False, fontsize=10.5)
fig.text(0.01, 0.005, "Nét đứt: đợt 1. Nét liền: đợt 2. Chấm tròn: epoch được giữ làm best.pt (cao nhất theo mAP@0.5:0.95 trên tập kiểm định).\n"
         "Cùng 150 epoch, batch 16, ảnh 640, seed 0, AdamW lr0 0,000417.", color="gray", fontsize=9.5)
fig.tight_layout(rect=(0, 0.07, 1, 1))
fig.savefig(OUT / "hinh_map_theo_epoch_dot1_dot2.png", dpi=200)
for t in tong:
    print(t)
