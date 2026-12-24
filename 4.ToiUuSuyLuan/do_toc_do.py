# Đo tốc độ các mô hình YOLO (OpenVINO, ONNX Runtime) và chấm mAP trên tập kiểm thử.
# Lần 1–4 và 7 đo trên laptop i5-7300U (máy đích), lần 5 và 6 trên máy đối chứng Ryzen 5 5500 + Intel Arc A380.
# Lần 6 đo YOLO26m (cỡ m chỉ huấn luyện ở đợt 1), để xem máy đối chứng chạy được cỡ lớn hơn đến đâu.
# Lần 7 so YOLOv8, YOLO11 và YOLO26 cùng cỡ, cùng dữ liệu đợt 2. Thời gian đã tính cả bước lọc trùng NMS
# (cột hau_xu_ly_ms).
# Cài một lần: pip install ultralytics==8.4.196 openvino onnxruntime psutil nncf
# Chạy: nhấp đúp file .bat trong thư mục của lần đo, hoặc mở cmd ở thư mục này rồi gõ  python do_toc_do.py 5
# Kết quả: file CSV trong thư mục của lần đo. Mô hình đã xuất nằm trong mo_hinh\ (các lần đo dùng chung).
import csv
import statistics
import string
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
import openvino as ov
import psutil
from ultralytics import YOLO

GOC = Path(__file__).resolve().parent
# Tìm dataset_20_v3 trong thư mục DoAnTotNghiepYOLO26 trên các ổ từ D: đến Z:; để chỗ khác thì sửa DATA
DATA = next((Path(f"{o}:/DoAnTotNghiepYOLO26/2.DuLieuHuanLuyen/dataset_20_v3") for o in string.ascii_uppercase[3:]
             if Path(f"{o}:/DoAnTotNghiepYOLO26/2.DuLieuHuanLuyen/dataset_20_v3/data.yaml").exists()), None)
if DATA is None:
    sys.exit("Không thấy ổ rời: cắm ổ có thư mục DoAnTotNghiepYOLO26\\2.DuLieuHuanLuyen\\dataset_20_v3 rồi chạy lại.")
print("Dữ liệu kiểm thử:", DATA)

# Mỗi lần đo một mục. kieu: fp16, int8 (OpenVINO) hoặc onnx (ONNX Runtime, FP32, chỉ chạy CPU).
LAN_DO = {
    1: dict(mo_hinh=["yolo26n", "yolo26s"], co_anh=[640, 416], kieu=["fp16"],
            thiet_bi=["intel:cpu", "intel:gpu"], thu_muc="1.do_cpu_va_igpu", file="ket_qua_toc_do.csv"),
    2: dict(mo_hinh=["yolo26n", "yolo26s"], co_anh=[640, 512], kieu=["fp16", "int8"],
            thiet_bi=["intel:cpu", "intel:gpu"], thu_muc="2.do_fp16_va_int8", file="ket_qua_toc_do_fp16_int8.csv"),
    3: dict(mo_hinh=["yolo26n_bosung", "yolo26s_bosung"], co_anh=[640, 512], kieu=["fp16"],
            thiet_bi=["intel:gpu"], thu_muc="3.do_mo_hinh_dot2", file="ket_qua_toc_do_dot2.csv"),
    4: dict(mo_hinh=["yolo26n_bosung"], co_anh=[640, 512], kieu=["onnx", "fp16"],
            thiet_bi=["intel:cpu", "intel:gpu"], thu_muc="4.do_onnx_va_openvino", file="ket_qua_toc_do_onnx.csv"),
    5: dict(mo_hinh=["yolo26n_bosung", "yolo26s_bosung"], co_anh=[640, 512], kieu=["onnx", "fp16"],
            thiet_bi=["intel:cpu", "intel:gpu"], thu_muc="5.do_may_doi_chung", file="ket_qua_toc_do_may_doi_chung.csv"),
    6: dict(mo_hinh=["yolo26m"], co_anh=[640, 512], kieu=["onnx", "fp16"],
            thiet_bi=["intel:cpu", "intel:gpu"], thu_muc="5.do_may_doi_chung", file="ket_qua_toc_do_may_doi_chung_m.csv"),
    7: dict(mo_hinh=["yolov8n_bosung", "yolo11n_bosung", "yolo26n_bosung", "yolov8s_bosung", "yolo11s_bosung", "yolo26s_bosung"],
            co_anh=[512], kieu=["fp16"], thiet_bi=["intel:cpu", "intel:gpu"],
            thu_muc="6.do_so_voi_yolov8_yolo11", file="ket_qua_toc_do_so_voi_yolov8_yolo11.csv"),
}
lan = LAN_DO[int(sys.argv[1])]


def lay_mo_hinh(ten, co, kieu):
    # mô hình đã xuất thì dùng lại; chưa có thì xuất từ mo_hinh\<ten>.pt (bản chép best.pt)
    if kieu == "onnx":
        dich = GOC / "mo_hinh" / f"{ten}_{co}_fp32.onnx"
    else:
        dich = GOC / "mo_hinh" / f"{ten}_{co}_{kieu}_openvino_model"
    if not dich.exists():
        pt = YOLO(GOC / "mo_hinh" / f"{ten}.pt")
        if kieu == "onnx":
            out = pt.export(format="onnx", imgsz=co)
        elif kieu == "int8":  # INT8: NNCF hiệu chỉnh bằng ảnh tập val
            out = pt.export(format="openvino", imgsz=co, quantize=8, data=str(DATA / "data.yaml"))
        else:  # FP16: lưu trọng số nửa độ chính xác
            out = pt.export(format="openvino", imgsz=co, quantize=16)
        Path(out).rename(dich)
    return dich


# nạp sẵn 200 ảnh kiểm thử vào RAM để không tính thời gian đọc đĩa
anh = [cv2.imread(str(p)) for p in sorted((DATA / "test" / "images").glob("*.jpg"))[:200]]

f = open(GOC / lan["thu_muc"] / lan["file"], "w", newline="", encoding="utf-8-sig")
w = csv.writer(f)
w.writerow(["mo_hinh", "co_anh", "kieu", "thiet_bi", "chay_tren", "ten_phan_cung", "tien_xu_ly_ms", "suy_luan_ms",
            "hau_xu_ly_ms", "tong_ms", "tong_p95_ms", "fps", "tai_cpu_pct", "map50", "map50_95"])
core = ov.Core()  # chỉ để đọc tên CPU, GPU thật của máy

for ten in lan["mo_hinh"]:
    for co in lan["co_anh"]:
        for kieu in lan["kieu"]:
            tm = lay_mo_hinh(ten, co, kieu)
            for tb in lan["thiet_bi"]:
                if kieu == "onnx" and tb != "intel:cpu":  # ONNX Runtime bản thường chỉ chạy CPU
                    continue
                model = YOLO(tm, task="detect")
                for im in anh[:20]:  # chạy khởi động 20 ảnh
                    model.predict(im, imgsz=co, device=tb, verbose=False)
                # thiết bị chạy thật (máy thiếu driver iGPU thì OpenVINO tự về CPU)
                be = model.predictor.model.backend
                if kieu == "onnx":
                    chay_tren = be.session.get_providers()[0]
                else:
                    chay_tren = ",".join(be.ov_compiled_model.get_property("EXECUTION_DEVICES"))
                ten_phan_cung = core.get_property("CPU" if kieu == "onnx" else chay_tren.split(",")[0], "FULL_DEVICE_NAME")

                psutil.cpu_percent(None)
                tong, sp = [], []
                for im in anh:  # đo từng ảnh
                    t0 = time.perf_counter()
                    r = model.predict(im, imgsz=co, device=tb, verbose=False)[0]
                    tong.append((time.perf_counter() - t0) * 1000)
                    sp.append(r.speed)
                cpu = psutil.cpu_percent(None)

                # chấm mAP trên cả 743 ảnh kiểm thử bằng chính file đã xuất
                m = YOLO(tm, task="detect").val(data=str(DATA / "data.yaml"), split="test", imgsz=co, batch=1,
                                                device=tb, plots=False, verbose=False,
                                                project=str(Path(tempfile.gettempdir()) / "yolo_val"),
                                                name=f"{tm.stem}_val", exist_ok=True)

                tb_ms = statistics.mean(tong)
                hang = [ten, co, kieu, tb, chay_tren, ten_phan_cung,
                        round(statistics.mean(s["preprocess"] for s in sp), 2),
                        round(statistics.mean(s["inference"] for s in sp), 2),
                        round(statistics.mean(s["postprocess"] for s in sp), 2),
                        round(tb_ms, 2), round(float(np.percentile(tong, 95, method="nearest")), 2),
                        round(1000 / tb_ms, 1), round(cpu, 1),
                        round(float(m.box.map50) * 100, 1), round(float(m.box.map) * 100, 1)]
                w.writerow(hang)
                f.flush()  # ghi ngay từng dòng
                print(hang)

f.close()
