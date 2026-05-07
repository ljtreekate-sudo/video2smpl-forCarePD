@echo off
setlocal EnableExtensions EnableDelayedExpansion

set "WSL_DISTRO=Ubuntu"
set "PT_VERSION=2.6"
set "PYTHON_VERSION=3.12.9"
set "ENV_NAME=phmr_pt2.6"
set "INPUT_VIDEO=data/examples/video2.mp4"
set "RUN_FLAGS=--no-run-viser"

if not "%~2"=="" set "INPUT_VIDEO=%~2"

set "REPO_WIN=%~dp0"

if /I "%~1"=="help" goto :help
if /I "%~1"=="check" goto :check
if /I "%~1"=="setup" goto :setup
if /I "%~1"=="run" goto :run
if /I "%~1"=="all" goto :all
if "%~1"=="" goto :all
goto :help

:help
echo Usage:
echo   %~nx0 [check^|setup^|run^|all^|help] [relative_input_video]
echo.
echo Modes:
echo   check  Show what is already prepared in the current repository.
echo   setup  Create the WSL conda environment and install remaining packages.
echo   run    Run demo_video.py with the configured example video.
echo   all    Check, set up the environment, then run the demo.
echo.
echo Defaults:
echo   WSL distro : %WSL_DISTRO%
echo   Env name   : %ENV_NAME%
echo   PT version : %PT_VERSION%
echo   Input video: %INPUT_VIDEO%
echo.
echo Notes:
echo   - This project's world-video wheels are Linux-only, so this wrapper uses WSL.
echo   - SMPL / SMPL-X downloads require your official model account if files are missing.
exit /b 0

:preflight_wsl
where wsl >nul 2>nul
if errorlevel 1 (
    echo [error] The `wsl` command is not available on this Windows machine.
    echo         Install WSL2 first, then rerun this script.
    exit /b 1
)

wsl -d %WSL_DISTRO% bash -lc "exit 0" >nul 2>nul
if errorlevel 1 (
    echo [error] WSL distro "%WSL_DISTRO%" is not available or not initialized.
    echo         Run `wsl --install -d %WSL_DISTRO%` first, then open WSL once to finish setup.
    exit /b 1
)
exit /b 0

:resolve_repo_wsl
set "REPO_WSL="
for /f "usebackq delims=" %%I in (`wsl -d %WSL_DISTRO% wslpath -a "%REPO_WIN%"`) do set "REPO_WSL=%%I"
if not defined REPO_WSL (
    echo [error] Unable to resolve the WSL path for the repository.
    exit /b 1
)
exit /b 0

:resolve_conda
set "CONDA_SH="
for /f "usebackq delims=" %%I in (`wsl -d %WSL_DISTRO% bash -lc "if [ -f \"$HOME/miniconda3/etc/profile.d/conda.sh\" ]; then printf '%s' \"$HOME/miniconda3/etc/profile.d/conda.sh\"; elif [ -f \"$HOME/anaconda3/etc/profile.d/conda.sh\" ]; then printf '%s' \"$HOME/anaconda3/etc/profile.d/conda.sh\"; elif command -v conda >/dev/null 2>&1; then conda info --base 2>/dev/null | sed 's#$#/etc/profile.d/conda.sh#'; fi"` ) do set "CONDA_SH=%%I"

if not defined CONDA_SH (
    echo [error] Could not find conda inside WSL distro "%WSL_DISTRO%".
    echo         Install Miniconda/Anaconda in WSL first, or edit CONDA_SH detection in this file.
    exit /b 1
)
exit /b 0

:check_wsl_tools
set "MISSING_WSL_TOOLS="
for /f "usebackq delims=" %%I in (`wsl -d %WSL_DISTRO% bash -lc "for cmd in git wget unzip ffmpeg; do command -v \$cmd >/dev/null 2>&1 || echo \$cmd; done"`) do (
    if defined MISSING_WSL_TOOLS (
        set "MISSING_WSL_TOOLS=!MISSING_WSL_TOOLS!, %%I"
    ) else (
        set "MISSING_WSL_TOOLS=%%I"
    )
)

if defined MISSING_WSL_TOOLS (
    echo [error] Missing required WSL packages: !MISSING_WSL_TOOLS!
    echo         Install them in WSL, for example:
    echo         sudo apt update ^&^& sudo apt install -y git wget unzip ffmpeg
    exit /b 1
)
exit /b 0

:check_wsl_gpu
wsl -d %WSL_DISTRO% bash -lc "nvidia-smi -L >/dev/null 2>&1"
if errorlevel 1 (
    echo [error] No NVIDIA GPU was detected inside WSL.
    echo         The video demo in this repository expects CUDA under WSL2.
    echo         Check your NVIDIA Windows driver and WSL GPU support first.
    exit /b 1
)
exit /b 0

:refresh_status
set "HAS_SMPL=1"
set "HAS_SMPLX=1"
set "HAS_SMPLX_AUX=1"
set "HAS_PRETRAIN=1"
set "HAS_WORLD_WHEELS=1"
set "HAS_EXAMPLE_VIDEO=1"
set "HAS_YOLO=1"
set "HAS_EVAL_ANN=1"

if not exist "%REPO_WIN%data\body_models\smpl\SMPL_NEUTRAL.pkl" set "HAS_SMPL=0"
if not exist "%REPO_WIN%data\body_models\smpl\SMPL_FEMALE.pkl" set "HAS_SMPL=0"
if not exist "%REPO_WIN%data\body_models\smpl\SMPL_MALE.pkl" set "HAS_SMPL=0"

if not exist "%REPO_WIN%data\body_models\smplx\SMPLX_NEUTRAL.npz" set "HAS_SMPLX=0"
if not exist "%REPO_WIN%data\body_models\smplx\SMPLX_FEMALE.npz" set "HAS_SMPLX=0"
if not exist "%REPO_WIN%data\body_models\smplx\SMPLX_MALE.npz" set "HAS_SMPLX=0"

if not exist "%REPO_WIN%data\body_models\smplx2smpl.pkl" set "HAS_SMPLX_AUX=0"
if not exist "%REPO_WIN%data\body_models\smplx2smpl_joints.npy" set "HAS_SMPLX_AUX=0"
if not exist "%REPO_WIN%data\body_models\smpl_mean_params.npz" set "HAS_SMPLX_AUX=0"
if not exist "%REPO_WIN%data\body_models\J_regressor_h36m.npy" set "HAS_SMPLX_AUX=0"

if not exist "%REPO_WIN%data\pretrain\checkpoint.ckpt" set "HAS_PRETRAIN=0"
if not exist "%REPO_WIN%data\pretrain\prhmr_release_002.ckpt" set "HAS_PRETRAIN=0"
if not exist "%REPO_WIN%data\pretrain\camcalib_sa_biased_l2.ckpt" set "HAS_PRETRAIN=0"
if not exist "%REPO_WIN%data\pretrain\droidcalib.pth" set "HAS_PRETRAIN=0"
if not exist "%REPO_WIN%data\pretrain\vitpose-h-coco_25.pth" set "HAS_PRETRAIN=0"
if not exist "%REPO_WIN%data\pretrain\sam_vit_h_4b8939.pth" set "HAS_PRETRAIN=0"
if not exist "%REPO_WIN%data\pretrain\sam2_hiera_tiny.pt" set "HAS_PRETRAIN=0"
if not exist "%REPO_WIN%data\pretrain\keypoint_rcnn_5ad38f.pkl" set "HAS_PRETRAIN=0"

if not exist "%REPO_WIN%data\wheels\detectron2-0.9-cp312-cp312-linux_x86_64.whl" set "HAS_WORLD_WHEELS=0"
if not exist "%REPO_WIN%data\wheels\droid_backends_intr-0.4-cp312-cp312-linux_x86_64.whl" set "HAS_WORLD_WHEELS=0"
if not exist "%REPO_WIN%data\wheels\lietorch-0.4-cp312-cp312-linux_x86_64.whl" set "HAS_WORLD_WHEELS=0"
if not exist "%REPO_WIN%data\wheels\sam2-1.6-cp312-cp312-linux_x86_64.whl" set "HAS_WORLD_WHEELS=0"

if not exist "%REPO_WIN%%INPUT_VIDEO%" set "HAS_EXAMPLE_VIDEO=0"
if not exist "%REPO_WIN%data\yolo11x.pt" set "HAS_YOLO=0"

if not exist "%REPO_WIN%data\emdb" if not exist "%REPO_WIN%data\EMDB" set "HAS_EVAL_ANN=0"
exit /b 0

:check
call :refresh_status
echo [check] Current repository status
if "%HAS_SMPL%"=="1" (
    echo   [done] fetch_smplx.sh - SMPL male/female/neutral models already exist.
) else (
    echo   [missing] fetch_smplx.sh - SMPL pkl files are incomplete.
)
if "%HAS_SMPLX%"=="1" (
    echo   [done] fetch_smplx.sh - SMPL-X body models already exist.
) else (
    echo   [missing] fetch_smplx.sh - SMPL-X npz files are incomplete.
)
if "%HAS_SMPLX_AUX%"=="1" (
    echo   [done] fetch_smplx.sh - Supplementary body-model files already exist.
) else (
    echo   [missing] fetch_smplx.sh - Supplementary body-model files are incomplete.
)
if "%HAS_PRETRAIN%"=="1" (
    echo   [done] fetch_data.sh - PromptHMR checkpoints and third-party checkpoints needed for demo_video are present.
) else (
    echo   [missing] fetch_data.sh - Some checkpoints required by demo_video are missing.
)
if "%HAS_WORLD_WHEELS%"=="1" (
    echo   [done] install.sh --world-video=true - Linux wheel packages are already downloaded locally.
) else (
    echo   [missing] install.sh --world-video=true - Some Linux wheel packages still need to be downloaded.
)
if "%HAS_YOLO%"=="1" (
    echo   [done] Extra runtime asset - data\yolo11x.pt exists.
) else (
    echo   [missing] Extra runtime asset - data\yolo11x.pt is missing.
)
if "%HAS_EXAMPLE_VIDEO%"=="1" (
    echo   [done] Example input video exists: %INPUT_VIDEO%
) else (
    echo   [missing] Example input video not found: %INPUT_VIDEO%
)
if "%HAS_EVAL_ANN%"=="1" (
    echo   [done] Evaluation annotation folder appears to exist.
) else (
    echo   [note] Evaluation annotation folders were not found under data\. This does not block the demo run.
)
echo.
echo   New environment still needs to be created and packages still need to be installed into that environment.
exit /b 0

:setup
call :preflight_wsl
if errorlevel 1 exit /b 1
call :resolve_repo_wsl
if errorlevel 1 exit /b 1
call :resolve_conda
if errorlevel 1 exit /b 1
call :check_wsl_tools
if errorlevel 1 exit /b 1
call :refresh_status
set "FETCH_SMPLX=0"

if "%HAS_SMPL%"=="0" goto :need_fetch_smplx
if "%HAS_SMPLX%"=="0" goto :need_fetch_smplx
if "%HAS_SMPLX_AUX%"=="0" goto :need_fetch_smplx
goto :after_smplx_check

:need_fetch_smplx
echo [setup] Missing SMPL / SMPL-X assets detected.
echo         The script will prompt for your official model account inside WSL.
set "FETCH_SMPLX=1"
goto :after_smplx_check

:after_smplx_check
echo [setup] Creating or reusing WSL conda environment %ENV_NAME%...
wsl -d %WSL_DISTRO% bash -lc "source '%CONDA_SH%' && cd '%REPO_WSL%' && if conda env list | awk '{print \$1}' | grep -qx '%ENV_NAME%'; then echo 'Environment %ENV_NAME% already exists.'; else conda create -n '%ENV_NAME%' python=%PYTHON_VERSION% -y; fi"
if errorlevel 1 exit /b 1

echo [setup] Installing base packages into %ENV_NAME%...
wsl -d %WSL_DISTRO% bash -lc "source '%CONDA_SH%' && cd '%REPO_WSL%' && conda activate '%ENV_NAME%' && python -m pip install --upgrade pip setuptools && pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu126 && pip install torch-scatter -f https://data.pyg.org/whl/torch-2.6.0+cu126.html && pip install -r requirements.txt && mkdir -p python_libs && if [ ! -d python_libs/chumpy/.git ]; then git clone https://github.com/Arthur151/chumpy python_libs/chumpy; fi && python -m pip install -e python_libs/chumpy --no-build-isolation && pip install -U xformers==0.0.29.post2 --index-url https://download.pytorch.org/whl/cu126 --no-deps"
if errorlevel 1 exit /b 1

if "%FETCH_SMPLX%"=="1" (
    echo [setup] Fetching missing SMPL / SMPL-X files...
    wsl -d %WSL_DISTRO% bash -lc "source '%CONDA_SH%' && cd '%REPO_WSL%' && conda activate '%ENV_NAME%' && bash scripts/fetch_smplx.sh"
    if errorlevel 1 exit /b 1
)

call :refresh_status
if "%HAS_PRETRAIN%"=="0" (
    echo [setup] Fetching missing checkpoints and demo assets...
    wsl -d %WSL_DISTRO% bash -lc "source '%CONDA_SH%' && cd '%REPO_WSL%' && conda activate '%ENV_NAME%' && bash scripts/fetch_data.sh"
    if errorlevel 1 exit /b 1
)

call :refresh_status
if "%HAS_WORLD_WHEELS%"=="0" (
    echo [setup] Fetching missing world-video wheel files for PT 2.6...
    wsl -d %WSL_DISTRO% bash -lc "source '%CONDA_SH%' && cd '%REPO_WSL%' && conda activate '%ENV_NAME%' && gdown --folder -O ./data/ https://drive.google.com/drive/folders/151gPvMaUWok_pDQT6h8Rpvk_rCcKvcWZ?usp=sharing"
    if errorlevel 1 exit /b 1
)

call :refresh_status
if "%HAS_WORLD_WHEELS%"=="1" (
    echo [setup] Installing local Linux wheel packages for world-video demo...
    wsl -d %WSL_DISTRO% bash -lc "source '%CONDA_SH%' && cd '%REPO_WSL%' && conda activate '%ENV_NAME%' && pip install data/wheels/sam2-1.6-cp312-cp312-linux_x86_64.whl && pip install data/wheels/detectron2-0.9-cp312-cp312-linux_x86_64.whl && pip install data/wheels/droid_backends_intr-0.4-cp312-cp312-linux_x86_64.whl && pip install data/wheels/lietorch-0.4-cp312-cp312-linux_x86_64.whl"
    if errorlevel 1 exit /b 1
) else (
    echo [error] World-video wheel files are still missing after fetch.
    exit /b 1
)

echo [setup] Environment setup completed.
exit /b 0

:run
call :preflight_wsl
if errorlevel 1 exit /b 1
call :resolve_repo_wsl
if errorlevel 1 exit /b 1
call :resolve_conda
if errorlevel 1 exit /b 1
call :check_wsl_tools
if errorlevel 1 exit /b 1
call :check_wsl_gpu
if errorlevel 1 exit /b 1
call :refresh_status

if "%HAS_SMPL%"=="0" (
    echo [error] Missing SMPL files. Run: %~nx0 setup
    exit /b 1
)
if "%HAS_SMPLX%"=="0" (
    echo [error] Missing SMPL-X files. Run: %~nx0 setup
    exit /b 1
)
if "%HAS_SMPLX_AUX%"=="0" (
    echo [error] Missing supplementary body-model files. Run: %~nx0 setup
    exit /b 1
)
if "%HAS_PRETRAIN%"=="0" (
    echo [error] Missing checkpoints. Run: %~nx0 setup
    exit /b 1
)
if "%HAS_WORLD_WHEELS%"=="0" (
    echo [error] Missing Linux wheel files. Run: %~nx0 setup
    exit /b 1
)
if "%HAS_YOLO%"=="0" (
    echo [error] Missing data\yolo11x.pt
    exit /b 1
)
if "%HAS_EXAMPLE_VIDEO%"=="0" (
    echo [error] Missing input video: %INPUT_VIDEO%
    exit /b 1
)

echo [run] Running demo_video.py on %INPUT_VIDEO% ...
wsl -d %WSL_DISTRO% bash -lc "source '%CONDA_SH%' && cd '%REPO_WSL%' && conda activate '%ENV_NAME%' && PROMPTHMR_BATCH_SIZE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python scripts/demo_video.py --input-video '%INPUT_VIDEO%' %RUN_FLAGS%"
if errorlevel 1 exit /b 1

echo [run] Finished.
exit /b 0

:all
call :check
if errorlevel 1 exit /b 1
echo.
call :setup
if errorlevel 1 exit /b 1
echo.
call :run
exit /b %errorlevel%
