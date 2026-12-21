# Nhận dạng biển báo giao thông Việt Nam thời gian thực bằng YOLO26

Mã nguồn đồ án tốt nghiệp “Xây dựng ứng dụng giám sát và nhận dạng biển báo giao thông Việt Nam thời gian thực trên máy tính phổ thông sử dụng mô hình YOLO26”.

- Sinh viên thực hiện: Nguyễn Phùng Tấn Duy, Nguyễn Thị Yến Nhi
- Giảng viên hướng dẫn: ThS. Phan Đình Duy

Ứng dụng đọc video hoặc webcam, nhận dạng 20 loại biển báo theo QCVN 41:2024/BGTVT bằng YOLO26n chạy OpenVINO FP16 trên GPU tích hợp của Intel. Mỗi biển được ByteTrack gán một ID và chỉ được cảnh báo một lần, sau khi xuất hiện đủ 5 khung hình. Biển báo nguy hiểm (nhóm W) có thêm tiếng bíp.

## Kết quả chính

| Hạng mục | Kết quả |
|---|---|
| mAP@0.5 trên tập kiểm thử (743 ảnh, 1.618 biển), đợt 2 | YOLO26n 79,8%, YOLO26s 83,4% |
| Mô hình trong ứng dụng: YOLO26n đợt 2, OpenVINO FP16, ảnh 512 | mAP@0.5 74,0% |
| Ứng dụng trên Intel Core i5-7300U + HD Graphics 620 | 27,8 FPS cả hệ thống, CPU 48,9%, RAM khoảng 620 MB |
| Ứng dụng trên máy đối chứng Ryzen 5 5500 + Intel Arc A380 | 58,6 FPS với YOLO26n |
| Clip thử 163 giây có 29 biển thật thuộc 20 lớp | ứng dụng báo được 26 biển |

Mục tiêu của đồ án là mAP@0.5 từ 90% và từ 25 FPS trên i5-7300U. Tốc độ đạt, độ chính xác chưa đạt.

## Cấu trúc kho

Các thư mục đánh số theo thứ tự làm.

| Thư mục | Nội dung |
|---|---|
| `1.DuLieuGoc` | Bảng 20 lớp (`class_map_20.py`), lọc hai bộ dữ liệu gốc về 20 lớp (`filter_dataset_20.py`) |
| `2.DuLieuHuanLuyen` | Gộp hai nguồn, bỏ ảnh trùng, chia tập theo cụm ảnh (`build_dataset_20.py`), đo rò rỉ giữa các tập (`check_leak_20.py`), lọc ảnh bổ sung cho đợt 2 (`build_bo_sung_hcmc.py`). `sua_nhan.csv` là danh sách nhãn đã sửa, `splits.csv` là cách chia của bộ `dataset_20_v3` |
| `3.KetQuaHuanLuyen` | Notebook huấn luyện từng mô hình, `args.yaml`, `results.csv`, kết quả từng lớp trên tập kiểm thử, phân tích lỗi, so sánh ba cỡ mô hình và hai đợt huấn luyện |
| `4.ToiUuSuyLuan` | `do_toc_do.py` xuất mô hình sang OpenVINO hoặc ONNX, đo FPS và chấm lại mAP; mỗi thư mục con là một lần đo kèm kết quả |
| `5.ChuongTrinh` | Ứng dụng (`app_bytetrack.py`), bản chưa có bám dùng để so tốc độ (`app_do_chua_bam.py`), hai mô hình OpenVINO ảnh 512, script kiểm tra ByteTrack trên clip thử |

## Chạy ứng dụng

Ứng dụng viết cho Windows: tiếng bíp dùng mô-đun `winsound` của Python, mô hình chạy trên GPU tích hợp Intel (`device="intel:gpu"`). Nhóm chạy bằng Python 3.14.5, Ultralytics 8.4.196 và OpenVINO 2026.3.0.

```
pip install -r requirements.txt
cd 5.ChuongTrinh
python app_bytetrack.py
```

Hoặc nhấp đúp `chay_app_bytetrack_final.bat`. Bấm “Chọn Video MP4” hoặc “Bật Webcam”; mô hình được nạp khi bắt đầu một nguồn hình. Bấm “Tắt Hệ Thống” để dừng. Mỗi lần chạy, ứng dụng ghi FPS, độ trễ, tải CPU và RAM thêm một dòng vào `ket_qua_chay_app_bytetrack.csv`.

Máy không có GPU Intel thì đổi `device="intel:gpu"` trong `app_bytetrack.py` thành `device="intel:cpu"`, ứng dụng sẽ chạy chậm hơn. Clip thử của nhóm (188 MB) không có trong kho.

## Tạo lại bộ dữ liệu

Kho không kèm ảnh. Tải các bộ dữ liệu gốc rồi đặt vào `1.DuLieuGoc/1.raw/`:

| Bộ dữ liệu | Giấy phép | Đặt vào |
|---|---|---|
| [Vietnam Traffic Signs](https://www.kaggle.com/datasets/maitam/vietnamese-traffic-signs) (Kaggle, phiên bản 8) | CC BY-SA 4.0 | `1.raw/vnts_kaggle/` gồm `images`, `labels`, `classes_vie.txt` |
| [Vietnam-Traffic-Sign-Detection](https://universe.roboflow.com/vietnam-traffic-sign-detection/vietnam-traffic-sign-detection-2i2j8/dataset/6) (Roboflow Universe, phiên bản 6, định dạng YOLO) | Public Domain | `1.raw/roboflow_qcvn/`, để nguyên file zip |
| [Traffic Sign at HCMC](https://universe.roboflow.com/bao-dphco/traffic-sign-at-hcmc) (Roboflow Universe, phiên bản 21), chỉ dùng cho đợt 2 | CC BY 4.0 | `1.raw/traffic_sign_hcmc/Traffic Sign at HCMC.v21i.yolo26.zip` |

Sau đó chạy lần lượt:

```
cd 1.DuLieuGoc
python filter_dataset_20.py      # lọc về 20 lớp, kết quả ở 2.filtered/
cd ../2.DuLieuHuanLuyen
python build_dataset_20.py       # gộp, bỏ trùng, sửa nhãn theo sua_nhan.csv, chia theo cụm -> dataset_20_v3
python check_leak_20.py          # tỉ lệ ảnh kiểm thử có ảnh gần trùng trong tập huấn luyện
python build_bo_sung_hcmc.py     # đợt 2: lọc ảnh bổ sung cho tập huấn luyện
```

Bộ `dataset_20_v3` đúng có 3.478 / 726 / 743 ảnh (huấn luyện / kiểm định / kiểm thử) với 10.113 biển. Chỉ 1,9% ảnh kiểm thử có ảnh gần như y hệt trong tập huấn luyện. Đợt 2 thêm 2.360 ảnh vào tập huấn luyện, giữ nguyên tập kiểm định và kiểm thử.

## Huấn luyện

Notebook trong `3.KetQuaHuanLuyen/<mô hình>/` chạy trên Google Colab hoặc Kaggle với GPU T4, Ultralytics 8.4.196: 150 epoch, ảnh 640, batch 16, tắt lật ngang vì lật một số biển sẽ ra biển khác (rẽ trái thành rẽ phải). Thông số đầy đủ của từng lần chạy nằm trong `args.yaml`, đường học trong `results.csv`, kết quả từng lớp trên tập kiểm thử trong `<mô hình>_test/tung_lop.csv`.

- Đợt 1 (`yolo26n`, `yolo26s`, `yolo26m`): huấn luyện trên `dataset_20_v3`.
- Đợt 2 (`yolo26n_bosung`, `yolo26s_bosung`): thêm ảnh Traffic Sign at HCMC vào tập huấn luyện.

## Đo tốc độ

`4.ToiUuSuyLuan/do_toc_do.py <số lần đo>` xuất mô hình, đo FPS trên 200 ảnh kiểm thử và chấm lại mAP trên 743 ảnh kiểm thử bằng chính file đã xuất. Lần 1–4 đo trên i5-7300U, lần 5 và 6 trên máy đối chứng; kết quả lần 1–5 nằm trong thư mục cùng số, lần 6 (YOLO26m) nằm chung thư mục `5.do_may_doi_chung`. Script tìm `dataset_20_v3` trong thư mục `DoAnTotNghiepYOLO26` trên các ổ từ D: đến Z:, để dữ liệu chỗ khác thì sửa biến `DATA` ở đầu file. Kho không kèm các file `best.pt`, nên muốn đo lại phải huấn luyện lại trước. Các file `.bat` trong thư mục này gọi môi trường Python trên máy của nhóm; máy khác chạy thẳng lệnh `python`.

## Giấy phép

Mã nguồn theo giấy phép GNU AGPL-3.0 (xem `LICENSE`), cùng giấy phép với thư viện Ultralytics mà kho sử dụng. Hai mô hình trong `5.ChuongTrinh/ai_model_package_512` được huấn luyện từ trọng số gốc của Ultralytics trên các bộ dữ liệu ở trên. Các file `sua_nhan.csv`, `splits.csv` và `bao_cao_bo_sung.csv` mô tả nhãn và cách chia của các bộ dữ liệu đó; khi dùng lại, ghi nguồn các bộ dữ liệu theo đúng giấy phép của từng bộ (bộ Kaggle theo CC BY-SA 4.0 yêu cầu chia sẻ lại cùng giấy phép).
