@echo off
rem Lan do 3: yolo26n_bosung, yolo26s_bosung (dot 2), anh 640 va 512, FP16, tren iGPU, co cham mAP.
rem Ket qua: ket_qua_toc_do_dot2.csv va hinh_toc_do_map_dot2.png trong thu muc nay. Chay lai se GHI DE ket qua cu.
rem Cam sac, dong Chrome va ung dung nang truoc khi chay.
cd /d "%~dp0.."
python do_toc_do.py 3
python ve_hinh_toc_do_dot2.py
pause
