@echo off
rem Lan do 4: yolo26n_bosung (dot 2), anh 640 va 512: ONNX Runtime tren CPU, OpenVINO FP16 tren CPU va iGPU, co cham mAP.
rem Ket qua: ket_qua_toc_do_onnx.csv trong thu muc nay. Chay lai se GHI DE ket qua cu.
rem Lan dau phai cai ONNX Runtime: pip install onnxruntime
rem Cam sac, dong Chrome va ung dung nang truoc khi chay.
cd /d "%~dp0.."
python do_toc_do.py 4
pause
