@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo ====================================================
echo   One-Click Safe Sync to GitHub (small-lm-policy-distill)
echo ====================================================
set /p MSG=请输入本次更新说明（直接回车则自动使用时间戳）: 
if "%MSG%"=="" (
    python -X utf8 scripts\sync_github.py
) else (
    python -X utf8 scripts\sync_github.py -m "%MSG%"
)
echo.
pause
