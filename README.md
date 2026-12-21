# Nhận dạng biển báo giao thông Việt Nam thời gian thực bằng YOLO26

Mã nguồn đồ án tốt nghiệp “Xây dựng ứng dụng giám sát và nhận dạng biển báo giao thông Việt Nam thời gian thực trên máy tính phổ thông sử dụng mô hình YOLO26”.

- Sinh viên thực hiện: Nguyễn Phùng Tấn Duy, Nguyễn Thị Yến Nhi
- Giảng viên hướng dẫn: ThS. Phan Đình Duy

Ứng dụng lấy hình từ video hoặc webcam, phát hiện 20 loại biển báo theo QCVN 41:2024/BGTVT và cảnh báo trên màn hình. Mỗi biển chỉ báo một lần, biển nguy hiểm có thêm tiếng bíp. Nhóm chạy thử trên laptop Core i5-7300U, ứng dụng đạt khoảng 28 FPS.

## Các thư mục

- `1.DuLieuGoc`, `2.DuLieuHuanLuyen`: script lọc và tạo bộ dữ liệu 20 lớp.
- `3.KetQuaHuanLuyen`: notebook huấn luyện và kết quả của từng mô hình.
- `4.ToiUuSuyLuan`: script đo tốc độ và kết quả các lần đo.
- `5.ChuongTrinh`: ứng dụng và mô hình đã chuyển sang OpenVINO.

## Cài đặt và chạy ứng dụng

Ứng dụng chạy trên Windows, cần cài Python (nhóm dùng Python 3.14.5). Cài thư viện:

```
pip install -r requirements.txt
```

Vào thư mục `5.ChuongTrinh`, nhấp đúp `chay_app_bytetrack_final.bat` (hoặc gõ `python app_bytetrack.py`). Bấm “Chọn Video MP4” để mở video hoặc “Bật Webcam”, bấm “Tắt Hệ Thống” để dừng.

Mô hình mặc định chạy trên GPU tích hợp của Intel. Máy không có GPU Intel thì mở `app_bytetrack.py`, sửa `device="intel:gpu"` thành `device="intel:cpu"`, ứng dụng vẫn chạy nhưng chậm hơn.

## Dữ liệu và huấn luyện

Kho không có ảnh. Muốn tạo lại bộ dữ liệu thì tải ba bộ dưới đây và đặt vào `1.DuLieuGoc/1.raw/`:

- [Vietnam Traffic Signs](https://www.kaggle.com/datasets/maitam/vietnamese-traffic-signs) (Kaggle, phiên bản 8, CC BY-SA 4.0): giải nén sao cho trong `vnts_kaggle/` có `images`, `labels` và `classes_vie.txt`.
- [Vietnam-Traffic-Sign-Detection](https://universe.roboflow.com/vietnam-traffic-sign-detection/vietnam-traffic-sign-detection-2i2j8/dataset/6) (Roboflow, phiên bản 6, Public Domain): để nguyên file zip trong `roboflow_qcvn/`.
- [Traffic Sign at HCMC](https://universe.roboflow.com/bao-dphco/traffic-sign-at-hcmc) (Roboflow, phiên bản 21, CC BY 4.0, chỉ dùng cho đợt 2): để nguyên file zip `Traffic Sign at HCMC.v21i.yolo26.zip` trong `traffic_sign_hcmc/`.

Sau đó chạy lần lượt `filter_dataset_20.py` trong `1.DuLieuGoc`, rồi `build_dataset_20.py` và `build_bo_sung_hcmc.py` trong `2.DuLieuHuanLuyen`.

Notebook huấn luyện nằm trong `3.KetQuaHuanLuyen`, nhóm chạy trên Google Colab và Kaggle (GPU T4). Đo tốc độ dùng `4.ToiUuSuyLuan/do_toc_do.py`; kho không kèm file `best.pt` nên muốn đo lại phải huấn luyện trước.

## Giấy phép

Mã nguồn theo giấy phép AGPL-3.0, giống thư viện Ultralytics mà nhóm dùng. Khi dùng lại dữ liệu, ghi nguồn theo giấy phép của từng bộ.
