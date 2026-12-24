@echo off
rem Lan do 6: may doi chung Ryzen 5 5500 + Intel Arc A380, YOLO26m dot 1, anh 640 va 512,
rem ONNX Runtime tren CPU, OpenVINO FP16 tren CPU va GPU Arc, co cham mAP.
rem Ket qua: ket_qua_toc_do_may_doi_chung_m.csv
cd /d "%~dp0.."
python do_toc_do.py 6
pause
