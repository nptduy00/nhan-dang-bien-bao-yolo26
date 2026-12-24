"""Ứng dụng giám sát biển báo: YOLO26 đợt 2 (OpenVINO FP16, ảnh 512, iGPU) có ByteTrack.

ByteTrack gán cho mỗi biển một ID. Mỗi ID chỉ ghi nhật ký và cảnh báo một lần, khi ID đó đã
xuất hiện đủ SO_KHUNG_XAC_NHAN khung; lớp báo ra là lớp gặp nhiều nhất trong các khung đó.
Mỗi lần chạy (hết video hoặc bấm Tắt Hệ Thống) ghi một dòng vào ket_qua_chay_app_bytetrack.csv.
Chạy: python app_bytetrack.py      bản n, bản chạy chính thức (chay_app_bytetrack_final.bat)
      python app_bytetrack.py s    bản s, chỉ để đo trên máy đối chứng (chay_do_app_bytetrack_s.bat)
      python app_bytetrack.py m    YOLO26m đợt 1, chỉ để đo trên máy đối chứng (chay_do_app_bytetrack_m.bat),
                                   chạy lần đo 6 trước để có file OpenVINO
      python app_bytetrack.py n cpu   bản n chạy trên CPU, chỉ để đo (chay_do_app_bytetrack_cpu.bat)
"""
import csv
import sys
import time
import wave
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import openvino
import psutil
import ultralytics
from PyQt5.QtCore import Qt, QThread, QUrl, pyqtSignal
from PyQt5.QtGui import QImage, QPixmap
from PyQt5.QtMultimedia import QSoundEffect
from PyQt5.QtWidgets import (QApplication, QFileDialog, QHBoxLayout, QLabel, QMainWindow,
                             QPushButton, QTextEdit, QVBoxLayout, QWidget)
from ultralytics import YOLO

THU_MUC = Path(__file__).resolve().parent
BAN = sys.argv[1] if len(sys.argv) > 1 else "n"  # bản mô hình: n, s hoặc m
THIET_BI = "intel:cpu" if "cpu" in sys.argv[2:] else "intel:gpu"  # ứng dụng chính thức chạy iGPU
# n, s là đợt 2 (_bosung), nằm trong gói mô hình của ứng dụng. m chỉ có bản đợt 1, không thuộc ứng dụng,
# nên lấy file OpenVINO do lần đo 6 xuất ra trong 4.ToiUuSuyLuan\mo_hinh.
TEN_MO_HINH = "yolo26m" if BAN == "m" else f"yolo26{BAN}_bosung"
GOI_MO_HINH = THU_MUC.parent / "4.ToiUuSuyLuan" / "mo_hinh" if BAN == "m" else THU_MUC / "ai_model_package_512"
MO_HINH = GOI_MO_HINH / f"{TEN_MO_HINH}_512_fp16_openvino_model"
CO_ANH = 512
FILE_BIP = THU_MUC / "bip.wav"  # tiếng bíp 1000 Hz, dài 200 ms
FILE_KET_QUA = THU_MUC / "ket_qua_chay_app_bytetrack.csv"
BO_QUA = 20  # bỏ 20 khung đầu lúc mô hình khởi động, như app_do_chua_bam.py và do_toc_do.py
SO_KHUNG_XAC_NHAN = 5  # ID phải xuất hiện đủ 5 khung mới cảnh báo

# Tên tiếng Việt của 20 lớp, lấy theo Bảng 3.1 của báo cáo (QCVN 41:2024/BGTVT)
TEN_BIEN = {
    "P.102": "Cấm đi ngược chiều", "P.103a": "Cấm xe ô tô", "P.106a": "Cấm xe ô tô tải",
    "P.123a": "Cấm rẽ trái", "P.123b": "Cấm rẽ phải", "P.124a": "Cấm quay đầu xe",
    "P.124c": "Cấm rẽ trái và quay đầu xe", "P.127": "Tốc độ tối đa cho phép",
    "P.130": "Cấm dừng xe và đỗ xe", "P.131a": "Cấm đỗ xe",
    "R.301e": "Các xe chỉ được rẽ trái", "R.302a": "Hướng phải đi vòng chướng ngại vật sang phải",
    "R.303": "Nơi giao nhau chạy theo vòng xuyến", "R.415": "Biển gộp làn đường theo phương tiện",
    "W.201a": "Chỗ ngoặt nguy hiểm vòng bên trái", "W.201b": "Chỗ ngoặt nguy hiểm vòng bên phải",
    "W.205a": "Đường giao nhau cùng cấp", "W.207": "Giao nhau với đường không ưu tiên",
    "W.224": "Đường người đi bộ cắt ngang", "W.245a": "Đi chậm",
}


def tao_tieng_bip():
    # Ghi bip.wav: sóng sin 1000 Hz, dài 200 ms, 44.100 mẫu mỗi giây
    song = 0.6 * np.sin(2 * np.pi * 1000 * np.arange(8820) / 44100)
    with wave.open(str(FILE_BIP), "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(44100)
        f.writeframes((song * 32767).astype("<i2").tobytes())


class LuongVideo(QThread):
    khung_moi = pyqtSignal(np.ndarray)
    nhat_ky = pyqtSignal(str)
    canh_bao = pyqtSignal()  # có biển nhóm W, luồng giao diện phát tiếng bíp

    def __init__(self, nguon):
        super().__init__()
        self.nguon = nguon
        self.dang_chay = True
        self.model = YOLO(str(MO_HINH), task="detect")

    def run(self):
        cap = cv2.VideoCapture(self.nguon)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        da_bao = set()  # các ID đã cảnh báo
        phieu = {}  # ID chưa cảnh báo -> đếm số khung theo từng lớp
        ds_ai_ms = []
        so_khung, t_bat_dau, t_truoc = 0, 0.0, time.perf_counter()
        ket_thuc = "bam tat"

        while self.dang_chay:
            ok, khung = cap.read()
            if not ok:
                ket_thuc = "het video"
                self.nhat_ky.emit("-> Đã kết thúc luồng video.")
                break

            t0 = time.perf_counter()
            kq = self.model.track(khung, imgsz=CO_ANH, device=THIET_BI,
                                  tracker="bytetrack.yaml", persist=True, verbose=False)[0]
            ai_ms = (time.perf_counter() - t0) * 1000

            so_khung += 1
            if so_khung == BO_QUA:
                t_bat_dau = time.perf_counter()
                psutil.cpu_percent(None)  # mốc tính tải CPU trung bình đến hết lần chạy
            if so_khung > BO_QUA:
                ds_ai_ms.append(ai_ms)

            # ID đủ SO_KHUNG_XAC_NHAN khung thì ghi nhật ký; biển cảnh báo (mã W) thì kêu bíp
            if kq.boxes.id is not None:
                for id_bien, lop in zip(kq.boxes.id.int().tolist(), kq.boxes.cls.int().tolist()):
                    if id_bien in da_bao:
                        continue
                    dem = phieu.setdefault(id_bien, Counter())
                    dem[kq.names[lop]] += 1
                    if dem.total() < SO_KHUNG_XAC_NHAN:
                        continue
                    da_bao.add(id_bien)
                    ten = dem.most_common(1)[0][0]
                    if ten.startswith("W"):
                        self.nhat_ky.emit(f"NGUY HIỂM: {TEN_BIEN[ten]} ({ten}, ID {id_bien})")
                        self.canh_bao.emit()
                    else:
                        self.nhat_ky.emit(f"Phát hiện: {TEN_BIEN[ten]} ({ten}, ID {id_bien})")

            bay_gio = time.perf_counter()
            system_fps = 1 / (bay_gio - t_truoc)
            t_truoc = bay_gio
            anh = kq.plot()
            cv2.putText(anh, f"System FPS: {system_fps:.1f}", (40, 110),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 3)
            cv2.putText(anh, f"AI: {ai_ms:.1f} ms - YOLO26{BAN} {CO_ANH} + ByteTrack", (40, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 0, 255), 3)
            self.khung_moi.emit(anh)

        cap.release()
        self.ghi_ket_qua(ds_ai_ms, time.perf_counter() - t_bat_dau, ket_thuc, len(da_bao))

    def ghi_ket_qua(self, ds_ai_ms, tong_giay, ket_thuc, so_id):
        n = len(ds_ai_ms)
        if n == 0:
            self.nhat_ky.emit(f"-> Chạy chưa quá {BO_QUA} khung nên không ghi kết quả.")
            return
        lan = len(FILE_KET_QUA.read_text(encoding="utf-8-sig").splitlines()) if FILE_KET_QUA.exists() else 1
        dong = {
            "lan": lan, "mo_hinh": TEN_MO_HINH, "co_anh": CO_ANH, "thiet_bi": THIET_BI,
            "nguon": "webcam" if self.nguon == 0 else Path(self.nguon).name, "ket_thuc": ket_thuc,
            "so_khung_do": n, "ai_ms_tb": round(sum(ds_ai_ms) / n, 2),
            "ai_ms_p95": round(float(np.percentile(ds_ai_ms, 95)), 2),
            "ai_fps": round(n / (sum(ds_ai_ms) / 1000), 1), "system_fps": round(n / tong_giay, 1),
            "so_id": so_id, "tai_cpu_pct": psutil.cpu_percent(None),
            "ram_ung_dung_mb": round(psutil.Process().memory_info().rss / 2**20),
            "ram_may_pct": psutil.virtual_memory().percent,
            "ten_gpu": openvino.Core().get_property("GPU", "FULL_DEVICE_NAME") if THIET_BI == "intel:gpu" else "",
            "python": sys.version.split()[0],
            "ultralytics": ultralytics.__version__, "openvino": openvino.__version__,
        }
        try:
            co_file = FILE_KET_QUA.exists()
            with open(FILE_KET_QUA, "a", newline="", encoding="utf-8-sig") as f:
                w = csv.DictWriter(f, fieldnames=dong)
                if not co_file:
                    w.writeheader()
                w.writerow(dong)
            self.nhat_ky.emit(f"-> Lần {lan}: {n} khung, AI {dong['ai_fps']} FPS, System {dong['system_fps']} FPS, "
                              f"{so_id} ID, CPU {dong['tai_cpu_pct']}%, RAM {dong['ram_ung_dung_mb']} MB, đã ghi vào {FILE_KET_QUA.name}")
        except PermissionError:
            self.nhat_ky.emit(f"-> Không ghi được {FILE_KET_QUA.name}, có thể file đang mở bằng Excel.")

    def stop(self):
        self.dang_chay = False
        self.wait()


class App(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Ứng dụng Giám sát & Nhận dạng Biển báo Giao thông - UIT")
        self.resize(1000, 700)
        self.luong = None
        # QSoundEffect của Qt chạy được trên Windows, Linux và macOS, phát không chặn chương trình
        tao_tieng_bip()
        self.tieng_bip = QSoundEffect(self)
        self.tieng_bip.setSource(QUrl.fromLocalFile(str(FILE_BIP)))

        self.man_hinh = QLabel("Chưa bật Camera/Video")
        self.man_hinh.setAlignment(Qt.AlignCenter)
        self.man_hinh.setStyleSheet("background-color: #1e1e1e; color: white; font-size: 16px;")
        self.man_hinh.setScaledContents(True)
        self.o_nhat_ky = QTextEdit()
        self.o_nhat_ky.setReadOnly(True)

        nut = QHBoxLayout()
        for chu, ham in [("Bật Webcam", lambda: self.bat_dau(0)),
                         ("Chọn Video MP4", self.chon_video),
                         ("Tắt Hệ Thống", self.dung)]:
            b = QPushButton(chu)
            b.clicked.connect(ham)
            nut.addWidget(b)

        bo_cuc = QVBoxLayout()
        bo_cuc.addWidget(self.man_hinh, stretch=4)
        bo_cuc.addLayout(nut)
        bo_cuc.addWidget(self.o_nhat_ky, stretch=1)
        khung = QWidget()
        khung.setLayout(bo_cuc)
        self.setCentralWidget(khung)

    def chon_video(self):
        duong_dan, _ = QFileDialog.getOpenFileName(self, "Chọn video", "", "Video (*.mp4 *.avi *.mkv)")
        if duong_dan:
            self.bat_dau(duong_dan)

    def bat_dau(self, nguon):
        self.dung()
        self.o_nhat_ky.append(f"-> Đang nạp YOLO26{BAN} {CO_ANH} + ByteTrack, nguồn: {nguon}")
        self.luong = LuongVideo(nguon)
        self.luong.khung_moi.connect(self.hien_khung)
        self.luong.nhat_ky.connect(self.o_nhat_ky.append)
        self.luong.canh_bao.connect(self.tieng_bip.play)
        self.luong.start()

    def dung(self):
        if self.luong:
            self.luong.stop()
            self.luong = None
            self.man_hinh.setText("Đã tắt luồng hình ảnh")

    def hien_khung(self, anh):
        # Thu nhỏ khung về cỡ ô hiển thị rồi mới đổi sang QImage, giống app_do_chua_bam.py
        h, w = anh.shape[:2]
        ti_le = min(self.man_hinh.width() / w, self.man_hinh.height() / h)
        anh = cv2.resize(anh, (int(w * ti_le), int(h * ti_le)), interpolation=cv2.INTER_NEAREST)
        anh = cv2.cvtColor(anh, cv2.COLOR_BGR2RGB)
        h, w = anh.shape[:2]
        self.man_hinh.setPixmap(QPixmap.fromImage(QImage(anh.data, w, h, 3 * w, QImage.Format_RGB888)))


if __name__ == "__main__":
    app = QApplication(sys.argv)
    cua_so = App()
    cua_so.show()
    sys.exit(app.exec_())
