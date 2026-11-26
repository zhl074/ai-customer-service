@echo off
chcp 65001 >nul
cd /d "%~dp0"

echo ============================================
echo   星辰商城 · AI 智能客服
echo ============================================
echo.

if "%DASHSCOPE_API_KEY%"=="" (
    echo [错误] 未设置环境变量 DASHSCOPE_API_KEY
    echo.
    echo 请先在 PowerShell 里执行：
    echo   setx DASHSCOPE_API_KEY "你的key"
    echo 然后重新打开这个窗口
    echo.
    pause
    exit /b 1
)

echo 正在启动服务，稍等…
echo 启动后浏览器打开: http://127.0.0.1:8000
echo 按 Ctrl+C 停止服务
echo.

"%~dp0..\.venv\Scripts\python.exe" -m uvicorn app:app --host 127.0.0.1 --port 8000

pause