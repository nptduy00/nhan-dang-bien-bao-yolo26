@echo off
rem Lan do 7: YOLOv8, YOLO11, YOLO26 co n va s (dot 2), anh 512, OpenVINO FP16 tren CPU va iGPU, co cham mAP.
rem Ket qua: ket_qua_toc_do_so_voi_yolov8_yolo11.csv trong thu muc nay. Chay lai se GHI DE ket qua cu.
rem Cam sac, cam o roi, dong Chrome va ung dung nang truoc khi chay.
cd /d "%~dp0.."
python do_toc_do.py 7
pause
