@echo off
REM Run RAG Benchmark with GPU Acceleration
REM Uses the CUDA-enabled venv from Internship folder

echo Activating CUDA-enabled virtual environment...
call "C:\Users\Mayank\Desktop\Internship\venv\Scripts\activate.bat"

echo.
echo Changing to RAG system directory...
cd "c:\Users\Mayank\Desktop\RAG system"

echo.
echo Starting benchmark (40 questions, 2 systems only, NO LLM JUDGE, small model)...
echo This will take approximately 3-5 minutes...
echo.
python benchmark/run_benchmark.py --systems naive,mine --questions 40 --force --no-llm-judge

echo.
echo Benchmark complete! Check benchmark/results/benchmark_report.md for results.
pause
