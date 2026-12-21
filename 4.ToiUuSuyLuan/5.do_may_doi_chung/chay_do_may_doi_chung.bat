@echo off
rem Lan do 5, may doi chung Ryzen 5 5500 + Intel Arc A380: yolo26n_bosung, yolo26s_bosung (dot 2), anh 640 va 512,
rem ONNX Runtime tren CPU, OpenVINO FP16 tren CPU va GPU Arc, co cham mAP.
rem Ket qua: ket_qua_toc_do_may_doi_chung.csv trong thu muc nay. Chay lai se GHI DE ket qua cu.
rem Lan dau tren may nay: pip install ultralytics==8.4.196 openvino onnxruntime psutil onnx onnxslim
rem Cam o cung roi, dong Chrome va ung dung nang truoc khi chay.
cd /d "%~dp0.."
python do_toc_do.py 5
pause
