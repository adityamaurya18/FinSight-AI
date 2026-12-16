@echo off
setlocal
cd /d "%~dp0"
if not exist finsight_app.py (
 echo Extract this package alongside finsight_app.py in FinSight-AI.
 goto failed
)
set "V=%LOCALAPPDATA%\FinSightAI\pdf-venv"
set "PY=%V%\Scripts\python.exe"
if not exist "%PY%" (
 uv venv --python 3.12 "%V%" || goto failed
)
uv pip install --python "%PY%" -r requirements.txt httpx pymupdf python-dotenv "openai>=1.75" || goto failed
"%PY%" -B test_pdf_chat.py || goto failed
echo When startup completes open http://127.0.0.1:8010/pdf-chat
"%PY%" -m uvicorn finsight_pdf:app --host 127.0.0.1 --port 8010
exit /b %errorlevel%
:failed
pause
exit /b 1
