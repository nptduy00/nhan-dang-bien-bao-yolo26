@echo off
rem Lan do 2: yolo26n, yolo26s dot 1, anh 640 va 512, FP16 va INT8, tren CPU va iGPU, co cham mAP.
rem Ket qua: ket_qua_toc_do_fp16_int8.csv va hinh_toc_do_map_fp16_int8.png trong thu muc nay. Chay lai se GHI DE ket qua cu.
rem Cam sac, dong Chrome va ung dung nang truoc khi chay.
cd /d "%~dp0.."
python do_toc_do.py 2
python ve_hinh_toc_do.py "%~dp0ket_qua_toc_do_fp16_int8.csv" "%~dp0hinh_toc_do_map_fp16_int8.png"
pause
