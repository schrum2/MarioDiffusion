@echo off
setlocal enabledelayedexpansion

:: Run all root-level tools and read/write model artifacts from the repository root.
pushd "%~dp0\..\.."

:: Mario-Mar1and2 conditional models (MLM)
python calculate_execution_time.py Mario-Mar1and2-conditional-regular 0 9 --seed-names
python calculate_execution_time.py Mario-Mar1and2-conditional-absence 0 9 --seed-names
python calculate_execution_time.py Mario-Mar1and2-conditional-negative 0 9 --seed-names

:: Mario-Mar1and2 conditional MiniLM models (single sentence)
python calculate_execution_time.py Mario-Mar1and2-conditional-MiniLM-single-regular 0 9 --seed-names
python calculate_execution_time.py Mario-Mar1and2-conditional-MiniLM-single-absence 0 9 --seed-names
python calculate_execution_time.py Mario-Mar1and2-conditional-MiniLM-single-negative 0 9 --seed-names

:: Mario-Mar1and2 conditional MiniLMsplit models (multiple sentences)
python calculate_execution_time.py Mario-Mar1and2-conditional-MiniLM-multiple-regular 0 4 --seed-names
python calculate_execution_time.py Mario-Mar1and2-conditional-MiniLM-multiple-absence 0 4 --seed-names
python calculate_execution_time.py Mario-Mar1and2-conditional-MiniLM-multiple-negative 0 4 --seed-names

:: Mario-Mar1and2 conditional GTE models (single sentence)
python calculate_execution_time.py Mario-Mar1and2-conditional-GTE-single-regular 0 4 --seed-names
python calculate_execution_time.py Mario-Mar1and2-conditional-GTE-single-absence 0 4 --seed-names
python calculate_execution_time.py Mario-Mar1and2-conditional-GTE-single-negative 0 4 --seed-names

:: Mario-Mar1and2 conditional GTEsplit models (multiple sentences)
python calculate_execution_time.py Mario-Mar1and2-conditional-GTE-multiple-regular 0 0 --seed-names
python calculate_execution_time.py Mario-Mar1and2-conditional-GTE-multiple-absence 0 0 --seed-names
python calculate_execution_time.py Mario-Mar1and2-conditional-GTE-multiple-negative 0 0 --seed-names

:: Mario-Mar1and2 unconditional models
python calculate_execution_time.py Mario-Mar1and2-unconditional 0 29 --seed-names

:: MLM Models
python calculate_execution_time.py Mario-Mar1and2-MLM-absence 0 9 --seed-names
python calculate_execution_time.py Mario-Mar1and2-MLM-regular 0 9 --seed-names

:: WGAN Models
python calculate_execution_time.py Mario-Mar1and2-wgan 0 29

:: Five Dollar Models
python calculate_execution_time.py Mario-Mar1and2-fdm-GTE-absence 0 29
python calculate_execution_time.py Mario-Mar1and2-fdm-GTE-regular 0 29
python calculate_execution_time.py Mario-Mar1and2-fdm-MiniLM-absence 0 29
python calculate_execution_time.py Mario-Mar1and2-fdm-MiniLM-regular 0 29



REM TODO: FDM, WGAN

echo All execution time calculations complete!
pause
popd
