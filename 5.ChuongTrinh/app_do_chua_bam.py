"""Bản ứng dụng chưa có bám đối tượng, chỉ để đo.

Bản chạy chính thức của ứng dụng là app_bytetrack.py (chay_app_bytetrack_final.bat).
Bản này đo tốc độ khi chưa có ByteTrack trên cùng clip thử, làm dòng "Chưa có bám" ở Bảng 5.9 của báo cáo.
Mỗi lần chạy ghi một dòng vào ket_qua_chay_app_chua_bam.csv. Chạy bằng chay_do_app_chua_bam.bat.
"""
from ultralytics import YOLO
import sys
import csv  # ghi kết quả mỗi lần chạy
from pathlib import Path
import threading
import time
import winsound
import cv2
import numpy as np
from PyQt5.QtCore import Qt, QThread, pyqtSignal
from PyQt5.QtGui import QImage, QPixmap
from PyQt5.QtWidgets import (
    QApplication,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QTextEdit,
    QVBoxLayout,
    QWidget,
    QComboBox,
)

# Danh sách tên 20 lớp biển báo, nằm cùng gói mô hình ảnh 512
from ai_model_package_512.labels import CLASS_NAMES

# Mỗi lần chạy (hết video hoặc bấm Tắt Hệ Thống) ghi một dòng vào file này
FILE_KET_QUA = Path(__file__).resolve().parent / "ket_qua_chay_app_chua_bam.csv"
BO_QUA = 20  # bỏ 20 khung đầu lúc mô hình khởi động, giống do_toc_do.py bỏ 20 ảnh đầu


def play_beep_async(freq=1000, duration=200):
    threading.Thread(
        target=winsound.Beep, args=(freq, duration), daemon=True
    ).start()


class VideoThread(QThread):
    change_pixmap_signal = pyqtSignal(np.ndarray)
    detection_signal = pyqtSignal(str)

    # imgsz: cỡ ảnh đầu vào; ten_mo_hinh: yolo26n_bosung hoặc yolo26s_bosung
    def __init__(self, video_source=0, imgsz=320, ten_mo_hinh="yolo26n_bosung"):
        super().__init__()
        self._run_flag = True
        self.video_source = video_source
        self.imgsz = imgsz
        self.last_beep_time = 0.0
        self.ten_mo_hinh = ten_mo_hinh

        # Thư mục mô hình OpenVINO theo tên mô hình và cỡ ảnh, cùng tên với bản xuất trong 4.ToiUuSuyLuan\mo_hinh
        model_path = f"ai_model_package_{self.imgsz}/{self.ten_mo_hinh}_{self.imgsz}_fp16_openvino_model"
        self.model = YOLO(model_path, task="detect")

    def run(self):
        cap = cv2.VideoCapture(self.video_source)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        prev_time = time.time()
        # Lưu thời gian từng khung để tính trung bình cả lần chạy
        so_khung, ds_ai_ms, ds_vong_s = 0, [], []
        ket_thuc = "bam tat"

        while self._run_flag:
            ret, cv_img = cap.read()
            if not ret:
                self.detection_signal.emit("-> Đã kết thúc luồng video.")
                ket_thuc = "het video"
                break

            start_inference = time.time()
            # Chạy trên iGPU giống lúc đo tốc độ (không ghi device thì OpenVINO tự chọn AUTO)
            results = self.model.predict(cv_img, imgsz=self.imgsz, device="intel:gpu", verbose=False)
            end_inference = time.time()
            
            inference_time_ms = (end_inference - start_inference) * 1000
            ai_fps = 1000.0 / inference_time_ms if inference_time_ms > 0 else 0

            annotated_frame = results[0].plot()

            curr_time = time.time()
            system_fps = (
                1.0 / (curr_time - prev_time) if (curr_time - prev_time) > 0 else 0
            )
            # Bỏ các khung khởi động rồi mới cộng dồn
            so_khung += 1
            if so_khung > BO_QUA:
                ds_ai_ms.append(inference_time_ms)
                ds_vong_s.append(curr_time - prev_time)
            prev_time = curr_time

            cv2.putText(
                annotated_frame,
                f"System FPS: {system_fps:.1f}",
                (40, 110),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (0, 255, 0), 
                3,
            )
            cv2.putText(
                annotated_frame,
                f"AI Latency: {inference_time_ms:.1f} ms ({ai_fps:.1f} FPS) - {self.ten_mo_hinh} {self.imgsz}",
                (40, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (255, 0, 255), 
                3,
            )

            if results[0].boxes is not None and len(results[0].boxes) > 0:
                for box in results[0].boxes:
                    cls_id = int(box.cls[0])
                    class_name = (
                        CLASS_NAMES[cls_id]
                        if cls_id < len(CLASS_NAMES)
                        else "Unknown"
                    )

                    if class_name.startswith("W"):
                        self.detection_signal.emit(f"NGUY HIỂM: Phát hiện biển {class_name}!")
                        current_time_beep = time.time()
                        if current_time_beep - self.last_beep_time > 2.0:
                            play_beep_async(1000, 200)
                            self.last_beep_time = current_time_beep
                    else:
                        self.detection_signal.emit(f"Phát hiện biển: {class_name}")

            self.change_pixmap_signal.emit(annotated_frame)

        cap.release()
        self.ghi_ket_qua(ds_ai_ms, ds_vong_s, ket_thuc)

    # Tính trung bình cả lần chạy và ghi thêm một dòng vào ket_qua_chay_app_chua_bam.csv
    def ghi_ket_qua(self, ds_ai_ms, ds_vong_s, ket_thuc):
        n = len(ds_ai_ms)
        if n == 0:
            self.detection_signal.emit(f"-> Chạy chưa quá {BO_QUA} khung nên không ghi kết quả.")
            return
        import ultralytics
        try:
            import openvino
            ban_ov = getattr(openvino, "__version__", "")
        except Exception:
            ban_ov = ""
        nguon = "webcam" if isinstance(self.video_source, int) else Path(self.video_source).name
        dong = {
            "mo_hinh": self.ten_mo_hinh,
            "co_anh": self.imgsz,
            "thiet_bi": "intel:gpu",
            "nguon": nguon,
            "ket_thuc": ket_thuc,
            "so_khung_do": n,
            "ai_ms_tb": round(sum(ds_ai_ms) / n, 2),
            "ai_ms_p95": round(float(np.percentile(ds_ai_ms, 95)), 2),
            "ai_fps": round(n / (sum(ds_ai_ms) / 1000), 1),
            "system_fps": round(n / sum(ds_vong_s), 1),
            "python": sys.version.split()[0],
            "ultralytics": ultralytics.__version__,
            "openvino": ban_ov,
        }
        try:
            co_file = FILE_KET_QUA.exists()
            lan = 1
            if co_file:
                with open(FILE_KET_QUA, encoding="utf-8-sig") as f:
                    lan = sum(1 for _ in csv.reader(f))  # dòng tiêu đề + các lần trước
            with open(FILE_KET_QUA, "a", newline="", encoding="utf-8-sig" if not co_file else "utf-8") as f:
                w = csv.DictWriter(f, fieldnames=["lan", *dong])
                if not co_file:
                    w.writeheader()
                w.writerow({"lan": lan, **dong})
            tom_tat = (f"-> Lần {lan}: {self.ten_mo_hinh} {self.imgsz}, {n} khung, "
                       f"AI {dong['ai_fps']} FPS, System {dong['system_fps']} FPS, đã ghi vào {FILE_KET_QUA.name}")
        except PermissionError:
            tom_tat = f"-> Không ghi được {FILE_KET_QUA.name}, có thể file đang mở bằng Excel."
        print(tom_tat)
        self.detection_signal.emit(tom_tat)

    def stop(self):
        self._run_flag = False
        self.wait()


class App(QMainWindow):

    def __init__(self):
        super().__init__()
        self.setWindowTitle("Ứng dụng Giám sát & Nhận dạng Biển báo Giao thông - UIT")
        self.resize(1000, 700)

        self.image_label = QLabel("Chưa bật Camera/Video", self)
        self.image_label.setAlignment(Qt.AlignCenter)
        self.image_label.setStyleSheet("background-color: #1e1e1e; color: white; font-size: 16px;")
        self.image_label.setScaledContents(True)

        self.log_text = QTextEdit(self)
        self.log_text.setReadOnly(True)
        self.log_text.setPlaceholderText("Lịch sử nhận dạng biển báo sẽ hiển thị ở đây...")

        # Ô chọn mô hình
        self.combo_resolution = QComboBox(self)
        # YOLO26n hoặc YOLO26s đợt 2, cùng cỡ ảnh 512
        self.combo_resolution.addItem("YOLO26n - 512x512", ("yolo26n_bosung", 512))
        self.combo_resolution.addItem("YOLO26s - 512x512", ("yolo26s_bosung", 512))  # bản s để so tốc độ
        self.combo_resolution.setStyleSheet("padding: 5px; font-size: 14px;")

        self.btn_camera = QPushButton("Bật Webcam", self)
        self.btn_video = QPushButton("Chọn Video MP4", self)
        self.btn_stop = QPushButton("Tắt Hệ Thống", self)

        self.btn_camera.clicked.connect(self.start_camera)
        self.btn_video.clicked.connect(self.start_video_file)
        self.btn_stop.clicked.connect(self.stop_video)

        btn_layout = QHBoxLayout()
        btn_layout.addWidget(self.combo_resolution)
        btn_layout.addWidget(self.btn_camera)
        btn_layout.addWidget(self.btn_video)
        btn_layout.addWidget(self.btn_stop)

        main_layout = QVBoxLayout()
        main_layout.addWidget(self.image_label, stretch=4)
        main_layout.addLayout(btn_layout)
        main_layout.addWidget(self.log_text, stretch=1)

        container = QWidget()
        container.setLayout(main_layout)
        self.setCentralWidget(container)

        self.thread = None

    def start_camera(self):
        self.run_system(0)
        self.log_text.append("-> Đã khởi chạy Camera thực tế.")

    def start_video_file(self):
        options = QFileDialog.Options()
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Chọn file Video thử nghiệm",
            "",
            "Video Files (*.mp4 *.avi *.mkv);;All Files (*)",
            options=options,
        )
        if file_path:
            self.run_system(file_path)
            self.log_text.append(f"-> Đã tải luồng video: {file_path}")

    def run_system(self, source):
        self.stop_video()
        
        # Lấy tên mô hình và cỡ ảnh đang chọn trên giao diện
        ten_mo_hinh, selected_imgsz = self.combo_resolution.currentData()
        
        # Truyền vào VideoThread
        self.thread = VideoThread(video_source=source, imgsz=selected_imgsz, ten_mo_hinh=ten_mo_hinh)
        self.thread.change_pixmap_signal.connect(self.update_image)
        self.thread.detection_signal.connect(self.update_log)
        self.thread.start()
        self.log_text.append(f"-> Đang nạp mô hình OpenVINO {ten_mo_hinh} (Size: {selected_imgsz}) lên hệ thống...")

    def stop_video(self):
        if self.thread:
            self.thread.stop()
            self.thread = None
            self.image_label.setText("Đã tắt luồng hình ảnh")
            self.log_text.append("-> Đã dừng hệ thống.")

    def update_image(self, cv_img):
        qt_img = self.convert_cv_qt(cv_img)
        self.image_label.setPixmap(qt_img)

    def update_log(self, text):
        self.log_text.append(text)

    def convert_cv_qt(self, cv_img):
        h, w = cv_img.shape[:2]
        target_w = self.image_label.width()
        target_h = self.image_label.height()

        scale = min(target_w / w, target_h / h)
        new_w, new_h = int(w * scale), int(h * scale)

        resized_img = cv2.resize(cv_img, (new_w, new_h), interpolation=cv2.INTER_NEAREST)
        rgb_image = cv2.cvtColor(resized_img, cv2.COLOR_BGR2RGB)

        bytes_per_line = 3 * new_w
        qt_image = QImage(rgb_image.data, new_w, new_h, bytes_per_line, QImage.Format_RGB888)

        return QPixmap.fromImage(qt_image)


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = App()
    window.show()
    sys.exit(app.exec_())
