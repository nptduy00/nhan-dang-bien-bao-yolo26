@echo off
rem Lan do 1: yolo26n, yolo26s dot 1, anh 640 va 416, FP16, tren CPU va iGPU, co cham mAP.
rem Ket qua: ket_qua_toc_do.csv trong thu muc nay. Chay lai se GHI DE ket qua cu.
rem Cam sac, dong Chrome va ung dung nang truoc khi chay.
cd /d "%~dp0.."
python do_toc_do.py 1
pause
