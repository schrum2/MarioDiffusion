@echo off
setlocal
pushd "%~dp0\..\.."


REM Loop through all Mario directories starting with Mar1and2-conditional in the current directory
for /D %%D in ("Mario-Mar1and2-conditional*0") do (
    echo Processing %%D
    python evaluate_solvability.py --num_runs 1 --model_path "%%D"
)

:: Unconditional Models
python evaluate_solvability.py --num_runs 1 --model_path "Mario-Mar1and2-unconditional-seed0"

:: FDM Models
python evaluate_solvability.py --num_runs 1 --model_path "Mario-Mar1and2-fdm-MiniLM-regular0"
python evaluate_solvability.py --num_runs 1 --model_path "Mario-Mar1and2-fdm-MiniLM-absence0"
python evaluate_solvability.py --num_runs 1 --model_path "Mario-Mar1and2-fdm-GTE-regular0"
python evaluate_solvability.py --num_runs 1 --model_path "Mario-Mar1and2-fdm-GTE-absence0"


:: WGAN Models : Mario-Mar1and2-wgan0-samples
python evaluate_solvability.py --num_runs 1 --model_path "Mario-Mar1and2-wgan0"

:: MarioGPT Models
python calculate_gpt2_metrics.py --generated_levels "Game_Mario/DATA/MarioGPT_LevelsAndCaptions-regular.json" --training_levels "Game_Mario/DATA/Mar1and2_LevelsAndCaptions-regular.json" --output_dir "MarioGPT_metrics//short_levels"

popd
endlocal
