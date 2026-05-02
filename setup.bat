@echo off
echo ============================================================
echo  MedLex - Setup Script (GPU/CUDA Edition)
echo ============================================================

echo.
echo [1/5] Installing Python dependencies (GPU TensorFlow)...
.venv\Scripts\pip.exe install -r requirements.txt
if %errorlevel% neq 0 (
    echo ERROR: pip install failed.
    pause
    exit /b 1
)

echo.
echo [2/5] Verifying GPU/CUDA availability...
.venv\Scripts\python.exe -c "import tensorflow as tf; gpus = tf.config.list_physical_devices('GPU'); print(f'GPUs found: {len(gpus)}'); [print(f'  - {g}') for g in gpus]"

echo.
echo [3/5] Downloading spaCy English model...
.venv\Scripts\python.exe -m spacy download en_core_web_sm

echo.
echo [4/5] Running data cleaning pipeline...
.venv\Scripts\python.exe -c "from data.cleaner import clean_all; clean_all()"
if %errorlevel% neq 0 (
    echo ERROR: Data cleaning failed.
    pause
    exit /b 1
)

echo.
echo [5/5] Training the BiLSTM model on GPU...
.venv\Scripts\python.exe train_model.py
if %errorlevel% neq 0 (
    echo ERROR: Model training failed.
    pause
    exit /b 1
)

echo.
echo ============================================================
echo  Setup complete! Run the app with:
echo  .venv\Scripts\python.exe app.py
echo  Then open: http://localhost:5000
echo ============================================================
pause
