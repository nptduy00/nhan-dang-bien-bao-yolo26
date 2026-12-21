@echo off
rem Chi de do: ung dung chay ban YOLO26m dot 1 tren may doi chung (muc 5.4 cua bao cao).
rem Chay lan do 6 (4.ToiUuSuyLuan\5.do_may_doi_chung\chay_do_mo_hinh_m.bat) truoc de co file OpenVINO.
rem Ban chay chinh thuc la chay_app_bytetrack_final.bat.
cd /d "%~dp0"
python app_bytetrack.py m
