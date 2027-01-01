@echo off
setlocal enabledelayedexpansion
REM Usage: evaluate_caption_adherence_multi.bat <model_path> <type> <data> <game> [compare_checkpoints] [caption_source_key ...]
REM <type> should be "regular", "absence", "deterministic", "llm", or "mixed"
REM <data> Dataset prefix: should be "SMB1", "SMB2", "Mar1and2", "LR", etc
REM <game> Game: Mario, LR, MMLV, etc.
REM [compare_checkpoints] optional, defaults to yes. Set to no to skip the calls
REM that include --compare_checkpoints on evaluate_caption_adherence.py.
REM Any extra arguments after <game> are forwarded as caption_source_keys values to
REM evaluate_caption_adherence.py so multi-caption datasets can be expanded into one
REM output entry per requested caption source.
REM This script runs all standard evaluate_caption_adherence.py calls for a given model and type.

set MODEL_PATH=%1
set TYPE=%2
set DATA=%3
set GAME=%4
set COMPARE_CHECKPOINTS=yes

REM --- Read optional compare_checkpoints flag and caption_source_key values ---
REM CALL gives the parser its own argument list: SHIFT inside the subroutine does not
REM alter the original model/type/data/game variables. Skip those four positional
REM arguments, consume an optional yes/no, then collect all remaining source keys.
set "CAPTION_SOURCE_KEYS="
set "CAPTION_SOURCE_KEYS_ARG="
call :collect_caption_source_keys %*
goto :collect_caption_source_keys_done

:collect_caption_source_keys
shift
shift
shift
shift
if /I "%~1"=="yes" (
    set "COMPARE_CHECKPOINTS=yes"
    shift
) else if /I "%~1"=="no" (
    set "COMPARE_CHECKPOINTS=no"
    shift
)
:collect_caption_source_keys_loop
if "%~1"=="" exit /b 0
REM Accept both bare key names and the --caption_source_keys form passed by training.
if /I "%~1"=="--caption_source_keys" (
    shift
    if "%~1"=="" exit /b 0
)
set "CAPTION_SOURCE_KEYS=!CAPTION_SOURCE_KEYS! %~1"
shift
goto collect_caption_source_keys_loop

:collect_caption_source_keys_done
if defined CAPTION_SOURCE_KEYS (
    set "CAPTION_SOURCE_KEYS_ARG=--caption_source_keys !CAPTION_SOURCE_KEYS:~1!"
)

set GAME_DIR=Game_%GAME%
if /I "%GAME%"=="MM-Simple" set GAME_DIR=Game_MM
if /I "%GAME%"=="MM-Full" set GAME_DIR=Game_MM

if "%MODEL_PATH%"=="" (
    echo ERROR: Must provide model_path as first argument.
    exit /b 1
)
if "%TYPE%"=="" set TYPE=regular
set DATA_TYPE=%TYPE%
if /I "%TYPE%"=="deterministic" set DATA_TYPE=regular
if /I "%TYPE%"=="mixed" set DATA_TYPE=llm
if /I "%TYPE%"=="deterministic" set "CAPTION_SOURCE_KEYS_ARG=--caption_source_keys deterministic_captions"
REM Never silently fall back to the rule-based "caption" field for an LLM run.
if /I "%TYPE%"=="llm" if not defined CAPTION_SOURCE_KEYS (
    echo ERROR: LLM evaluation requires caption source keys.
    exit /b 1
)

REM Add --describe_absence flag if TYPE is absence
set DESCRIBE_ABSENCE_FLAG=
if /I "%TYPE%"=="absence" set DESCRIBE_ABSENCE_FLAG=--describe_absence

set DATA_PREFIX=%GAME_DIR%/DATA/%DATA%
set DATA_PATH=%DATA_PREFIX%_LevelsAndCaptions-%DATA_TYPE%
set TEST_DATA=%DATA_PATH%-test.json

REM RandomTest captions have no source scene, so randomize the generated width across the
REM training width range. --width_range_json supplies that range for models trained before
REM training_widths.json existed; newer models also carry it in the model directory.
if /I not "%DATA_TYPE%"=="llm" if /I not "%TYPE%"=="deterministic" (
    python evaluate_caption_adherence.py --model_path %MODEL_PATH% --save_as_json --json %DATA_PREFIX%_RandomTest-%DATA_TYPE%.json --output_dir samples-from-random-%DATA%-captions --random_width --width_range_json %DATA_PREFIX%_LevelsAndCaptions-%DATA_TYPE%.json --game %GAME% %DESCRIBE_ABSENCE_FLAG%
    if /I "%COMPARE_CHECKPOINTS%"=="yes" (
        python evaluate_caption_adherence.py --model_path %MODEL_PATH% --save_as_json --json %DATA_PREFIX%_RandomTest-%DATA_TYPE%.json --compare_checkpoints --random_width --width_range_json %DATA_PREFIX%_LevelsAndCaptions-%DATA_TYPE%.json --game %GAME% %DESCRIBE_ABSENCE_FLAG%
    )
)

REM LevelsAndCaptions captions come from real scenes. Multi-width datasets automatically recreate
REM each caption at its source scene's width; single-width datasets keep the old fixed width.
REM LLM captions are only evaluated on the held-out test split.
REM The output dir name stays the same for LLM data so evaluate_metrics.py still finds it;
REM caption_source.txt records which file the samples actually came from.
set REAL_CAPTIONS_JSON=%DATA_PATH%.json
if /I "%DATA_TYPE%"=="llm" set REAL_CAPTIONS_JSON=%TEST_DATA%
if /I "%TYPE%"=="deterministic" set REAL_CAPTIONS_JSON=%TEST_DATA%
REM LLM wording is not compatible with deterministic caption matching. Mixed training
REM uses LLM-only prompts here; its deterministic adherence plot is produced during training.
set "CAPTION_SCORE_FLAG="
if /I "%TYPE%"=="llm" set "CAPTION_SCORE_FLAG=--no_caption_score"
if /I "%TYPE%"=="mixed" set "CAPTION_SCORE_FLAG=--no_caption_score"
set REAL_CAPTIONS_DIR=samples-from-real-%DATA%-captions
python evaluate_caption_adherence.py --model_path %MODEL_PATH% --save_as_json --json %REAL_CAPTIONS_JSON% --output_dir %REAL_CAPTIONS_DIR% --game %GAME% %DESCRIBE_ABSENCE_FLAG% %CAPTION_SCORE_FLAG% %CAPTION_SOURCE_KEYS_ARG%
if exist "%MODEL_PATH%\%REAL_CAPTIONS_DIR%" (
    > "%MODEL_PATH%\%REAL_CAPTIONS_DIR%\caption_source.txt" echo Samples generated from captions in: %REAL_CAPTIONS_JSON%
    if defined CAPTION_SOURCE_KEYS >> "%MODEL_PATH%\%REAL_CAPTIONS_DIR%\caption_source.txt" echo Caption source keys: !CAPTION_SOURCE_KEYS:~1!
)
if /I "%COMPARE_CHECKPOINTS%"=="yes" (
    REM Avoid comparing on the full dataset for LLM captions; use the held-out test
    REM split only. Deterministic runs retain both full-data and test comparisons.
    if /I not "%DATA_TYPE%"=="llm" (
        python evaluate_caption_adherence.py --model_path %MODEL_PATH% --save_as_json --json %DATA_PATH%.json --compare_checkpoints --game %GAME% %DESCRIBE_ABSENCE_FLAG% %CAPTION_SOURCE_KEYS_ARG%
    )
    python evaluate_caption_adherence.py --model_path %MODEL_PATH% --save_as_json --json %TEST_DATA% --compare_checkpoints --game %GAME% %DESCRIBE_ABSENCE_FLAG% %CAPTION_SCORE_FLAG% %CAPTION_SOURCE_KEYS_ARG%
)
