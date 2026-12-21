# Bảng 20 lớp biển báo (QCVN 41:2024/BGTVT) và bảng đổi nhãn của 2 nguồn dữ liệu.
# Các script khác import từ file này, muốn đổi lớp thì chỉ sửa ở đây.

# (ID, mã biển, tên biển)
CLASSES = [
    (0, "P.102", "Cấm đi ngược chiều"),
    (1, "P.103a", "Cấm xe ô tô"),
    (2, "P.106a", "Cấm xe ô tô tải"),
    (3, "P.123a", "Cấm rẽ trái"),
    (4, "P.123b", "Cấm rẽ phải"),
    (5, "P.124a", "Cấm quay đầu xe"),
    (6, "P.127", "Tốc độ tối đa cho phép (gộp các mức)"),
    (7, "P.130", "Cấm dừng xe và đỗ xe"),
    (8, "P.131a", "Cấm đỗ xe"),
    (9, "R.301e", "Các xe chỉ được rẽ trái"),
    (10, "R.303", "Nơi giao nhau chạy theo vòng xuyến"),
    (11, "R.415", "Biển gộp làn đường theo phương tiện"),
    (12, "W.201a", "Chỗ ngoặt nguy hiểm vòng bên trái"),
    (13, "W.205a", "Đường giao nhau cùng cấp"),
    (14, "W.224", "Đường người đi bộ cắt ngang"),
    (15, "R.302a", "Hướng phải đi vòng chướng ngại vật sang phải"),
    (16, "W.245a", "Đi chậm"),
    (17, "W.207", "Giao nhau với đường không ưu tiên (gộp a/b/c)"),
    (18, "P.124c", "Cấm rẽ trái và quay đầu xe"),
    (19, "W.201b", "Chỗ ngoặt nguy hiểm vòng bên phải"),
]
NC = len(CLASSES)
NAMES = {i: ma for i, ma, ten in CLASSES}      # dùng cho data.yaml
NAMES_VI = {i: ten for i, ma, ten in CLASSES}  # tên tiếng Việt để vẽ ảnh

# Kaggle "Vietnam Traffic Signs": số dòng trong classes_vie.txt -> ID mới
VNTS_MAP = {
    2: 0, 20: 1, 14: 2, 7: 3, 32: 4, 17: 5,
    38: 6, 39: 6, 40: 6, 41: 6,  # tốc độ 50/60/80/40 gộp về P.127
    10: 7, 46: 8, 42: 9, 9: 10, 12: 11, 6: 12, 4: 13, 0: 14, 3: 15, 13: 16, 5: 17, 49: 18, 50: 19,
}

# Roboflow "Vietnam-Traffic-Sign-Detection": tên lớp là mã biển -> ID mới (nguồn này không có R.415)
ROBOFLOW_MAP = {
    "P.102": 0, "P.103a": 1, "P.106a": 2, "P.123a": 3, "P.123b": 4, "P.124a": 5, "P.127": 6,
    "P.130": 7, "P.131a": 8, "R.301e": 9, "R.303": 10, "W.201a": 12, "W.205a": 13, "W.224": 14,
    "R.302a": 15, "W.245a": 16, "W.207a": 17, "W.207b": 17, "W.207c": 17, "P.124c": 18, "W.201b": 19,
}
