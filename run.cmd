@echo off
rem Sobe a camera simulada e o monitor com janela e alarme sonoro.
rem Outros cenarios: run.cmd --scenario person-in-water-close   (lista em sim\scenarios.json)
setlocal
cd /d "%~dp0"
where uv >nul 2>nul || (echo uv nao encontrado: https://docs.astral.sh/uv/ & exit /b 1)
where ffmpeg >nul 2>nul || (echo ffmpeg nao encontrado: winget install Gyan.FFmpeg & exit /b 1)
uv sync --quiet || exit /b 1
set PYTHONIOENCODING=utf-8
uv run poolguard demo %*
