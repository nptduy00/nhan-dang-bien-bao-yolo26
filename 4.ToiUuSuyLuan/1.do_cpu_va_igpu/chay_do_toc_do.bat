@echo off
rem Lan do 1: YOLO26n, YOLO26s dot 1, anh 640 va 416, FP16, tren CPU va iGPU, co cham mAP.
rem Ket qua: ket_qua_toc_do.csv
cd /d "%~dp0.."
python do_toc_do.py 1
pause
