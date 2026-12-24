@echo off
rem Lan do 2: YOLO26n, YOLO26s dot 1, anh 640 va 512, FP16 va INT8, tren CPU va iGPU, co cham mAP.
rem Ket qua: ket_qua_toc_do_fp16_int8.csv
cd /d "%~dp0.."
python do_toc_do.py 2
pause
