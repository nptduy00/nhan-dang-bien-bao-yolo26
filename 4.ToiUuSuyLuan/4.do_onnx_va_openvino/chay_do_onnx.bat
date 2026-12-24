@echo off
rem Lan do 4: YOLO26n dot 2, anh 640 va 512, ONNX Runtime tren CPU, OpenVINO FP16 tren CPU va iGPU, co cham mAP.
rem Ket qua: ket_qua_toc_do_onnx.csv
cd /d "%~dp0.."
python do_toc_do.py 4
pause
