# How to Start WeatherSense AI

Follow these steps from the project root folder (`Ai-ML_disasterManagement`) in Windows PowerShell.

---

## 1. First-Time Setup (Only Needed Once)

Create a Python virtual environment, activate it, and install the dependencies:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r ml/requirements.txt django fastapi uvicorn
```

*(If PowerShell blocks script activation, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once, or use `.\venv\Scripts\activate.bat` in Command Prompt.)*

---

## 2. Start the Website (Main Demo)

The trained model (`ml/ml_model.joblib`) and sample datasets (`ml/data/`) are already ready in the repository, so you can start Django right away:

```powershell
cd weather_web
python manage.py migrate
python manage.py runserver
```

Open any of these pages in your browser:
- **Dashboard:** `http://127.0.0.1:8000/`
- **Upload CSV / One-Click Demos:** `http://127.0.0.1:8000/upload/`
- **Live Sensor Simulator:** `http://127.0.0.1:8000/single-test/`
- **Architecture Overview:** `http://127.0.0.1:8000/about/`

*(To stop the server, press `Ctrl + C` in the terminal.)*

---

## 3. Optional: Start the Standalone ML API

If you also want to demo the standalone FastAPI service (`ml/api.py`), open a **second terminal**, activate `venv`, and run:

```powershell
cd ml
uvicorn api:app --host 0.0.0.0 --port 8001 --reload
```

- **Health Check:** `http://127.0.0.1:8001/`
- **Interactive Swagger UI:** `http://127.0.0.1:8001/docs`

**Quick PowerShell test for `/predict`:**
```powershell
$body = @{
    timestamp = "2026-11-20 12:00:00"
    temp      = 85.0
    humidity  = 150.0
    pressure  = 0.0
    wind      = 1.4
    rain      = 0.0
} | ConvertTo-Json

Invoke-RestMethod -Uri "http://127.0.0.1:8001/predict" -Method Post -ContentType "application/json" -Body $body
```

---

## 4. Optional: Verify Tests Before Presenting

Run the 7 ML pipeline checks and Django unit tests:

```powershell
# ML pipeline self-checks (from inside ml/)
cd ml
python verify.py

# Django tests (from inside weather_web/)
cd ..\weather_web
python manage.py test
```

> **Note:** Do not run `python ml/clean.py` or `python ml/ml.py` before your demo unless you want to overwrite the existing calibrated `ml/data/history.csv` and `ml/ml_model.joblib`.
