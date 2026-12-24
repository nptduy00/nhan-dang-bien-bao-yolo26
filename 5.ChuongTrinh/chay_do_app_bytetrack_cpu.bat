@echo off
rem Chi de do: ung dung chay ban YOLO26n dot 2 tren CPU, khong dung iGPU.
rem Ban chay chinh thuc la chay_app_bytetrack_final.bat.
cd /d "%~dp0"
python app_bytetrack.py n cpu
