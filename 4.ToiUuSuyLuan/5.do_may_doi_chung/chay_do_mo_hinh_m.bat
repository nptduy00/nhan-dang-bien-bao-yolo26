@echo off
rem Lan do 6, may doi chung Ryzen 5 5500 + Intel Arc A380: YOLO26m dot 1 (chua co m dot 2), anh 640 va 512,
rem ONNX Runtime tren CPU, OpenVINO FP16 tren CPU va GPU Arc, co cham mAP.
rem Ket qua: ket_qua_toc_do_may_doi_chung_m.csv trong thu muc nay. Chay lai se GHI DE ket qua cu.
rem Lan dau chep best.pt cua yolo26m thanh mo_hinh\yolo26m.pt, cung cach dat ten voi yolo26n.pt, yolo26s.pt dot 1.
cd /d "%~dp0.."
if not exist "mo_hinh\yolo26m.pt" copy "..\3.KetQuaHuanLuyen\yolo26m\yolo26m\weights\best.pt" "mo_hinh\yolo26m.pt"
python do_toc_do.py 6
pause
