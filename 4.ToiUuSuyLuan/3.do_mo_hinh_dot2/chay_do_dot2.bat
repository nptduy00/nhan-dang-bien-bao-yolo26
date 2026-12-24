@echo off
rem Lan do 3: YOLO26n, YOLO26s dot 2, anh 640 va 512, FP16, tren iGPU, co cham mAP.
rem Ket qua: ket_qua_toc_do_dot2.csv
cd /d "%~dp0.."
python do_toc_do.py 3
pause
