# Kiểm tra bám đối tượng (ByteTrack) trên clip thử

Mục đích: đếm xem ứng dụng `app_bytetrack.py` cảnh báo bao nhiêu lần so với số biển thật trong clip `output_xen_ke_25fps.mp4`, và các lần thừa do đâu (một biển bị cấp nhiều ID, báo sai lớp, báo nhầm vật không phải biển).

## Chạy

Nhấp đúp `chay_trich_bien.bat` (hoặc `python trich_bien_theo_id.py` trong thư mục này). Script dùng đúng mô hình và cách bám của ứng dụng: YOLO26n đợt 2, OpenVINO FP16, ảnh 512, iGPU, `tracker="bytetrack.yaml"`, xử lý đủ từng khung. Kết quả ghi vào thư mục này:

- `trang_01.jpg`, `trang_02.jpg`, ...: mỗi ô là một ID, xếp theo thứ tự ứng dụng cảnh báo. Bên trái là khung hình lúc ID hiện lần đầu (khung đỏ là biển), bên phải là ảnh cắt rõ nhất của ID đó. Dòng chữ dưới ô: số thứ tự, lớp lúc cảnh báo, giây xuất hiện đến giây mất, số ID.
- `danh_sach_id.csv`: mỗi dòng một ID, cùng số thứ tự với ô trong trang ảnh. `lop_luc_bao` là lớp ở khung đầu tiên của ID; `lop_k3`, `lop_k5` là lớp gặp nhiều nhất trong 3, 5 khung đầu (trống nếu ID không đủ số khung đó), dùng để so cách cảnh báo ngay với cách chờ đủ khung như `SO_KHUNG_XAC_NHAN` trong `app_bytetrack.py`. Chạy lại script thì các cột đánh giá đã điền được giữ theo ID; đóng file CSV trong Excel trước khi chạy.

## Đánh giá

Mở trang ảnh, điền cột `danh_gia` trong `danh_sach_id.csv` cho từng dòng bằng một trong bốn giá trị:

| danh_gia | Khi nào |
|---|---|
| `dung` | Biển thật trong 20 lớp, lần đầu được cảnh báo, đúng lớp |
| `sai_lop` | Biển thật, lần đầu được cảnh báo, nhưng sai lớp (ghi lớp đúng vào `ghi_chu`) |
| `trung` | Cùng tấm biển với một ô trước đó; ghi số thứ tự ô đó vào `trung_voi_stt` |
| `khong_phai` | Không phải biển trong 20 lớp: mặt sau biển, biển ngoài 20 lớp, vật khác |

Hai biển gắn chung một cột là hai tấm biển khác nhau. Ô đầu tiên của một tấm biển là `dung` hoặc `sai_lop`; các ô sau của cùng tấm biển đó là `trung`.

Số biển thật được cảnh báo = số ô `dung` + `sai_lop`. Biển thật mà không có ô nào (bị sót) không nằm trong phiếu; cách đếm ở mục dưới.

## Đếm biển bị sót

Nhấp đúp `chay_dem_bien_sot.bat` (hoặc `python dem_bien_sot.py` trong thư mục này). Script chạy lại đúng cách bám trên cùng clip và ghi vào thư mục `khung_dem_sot` các trang `trang_01.jpg`, `trang_02.jpg`, ...: cứ 12 khung lấy một (khoảng 2 khung/giây), 6 khung hình mỗi trang, góc trên ghi giây và số khung. Khung xanh là ID đã đủ 5 khung (ứng dụng có cảnh báo), khung vàng là ID chưa đủ 5 khung (ứng dụng không cảnh báo); số `#N` là số thứ tự ô trong `danh_sach_id.csv`. Dòng cuối màn hình phải in `có trong danh_sach_id.csv: 109/109`; số khác thì lần bám này không trùng ID với phiếu và không dùng được.

Biển bị sót là biển thật thuộc 20 lớp, quay về phía xe, nhận ra được loại biển ở ít nhất một khung hình, mà không có khung xanh ở khung hình nào. Biển chỉ có khung vàng là sót do chưa đủ 5 khung.


Kết quả đếm (`phieu_dem_bien_sot.pdf`: ba biển bị sót, các ô sửa đánh giá và lý do, kèm ảnh phóng to; phụ lục là 57 trang khung hình, chính là các trang `khung_dem_sot\trang_01.jpg` đến `trang_57.jpg`). Thư mục `khung_dem_sot` không giữ lại ở đây; chạy lại `dem_bien_sot.py` thì sinh lại. Clip có 29 biển thật thuộc 20 lớp: 28 biển có ít nhất một ID trong phiếu và 1 biển không có ID nào (P.102 trên dải phân cách, 86,9–88,8 giây).

| Cách báo | Số cảnh báo | Biển thật được báo | Báo lặp | Báo nhầm (biển ngoài 20 lớp / vật khác) | Lần báo đầu đúng lớp |
|---|---|---|---|---|---|
| Ngay khung đầu (k = 1) | 109 | 28 / 29 | 20 | 61 (36 / 25) | 14 / 28 |
| Đủ 3 khung | 82 | 27 / 29 | 14 | 41 (27 / 14) | 15 / 27 |
| Đủ 5 khung (ứng dụng) | 68 | 26 / 29 | 10 | 32 (24 / 8) | 16 / 26 |

Ba biển sót ở mức ứng dụng: P.102 nói trên (mô hình không phát hiện), #48 W.207 (1 và 2 khung), #50 P.123b (4 khung).
