@echo off
rem Opens the Lindy launcher window (app/lindy_launcher.py) with the simulator venv's Python.
start "" "%~dp0..\external\sim-venv\Scripts\pythonw.exe" "%~dp0lindy_launcher.py"
