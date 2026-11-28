# SEMICON INTEL
## Semiconductor Economic Intelligence & Forecasting Platform

A local Streamlit demonstration application for the research project:
**Macroeconomic Forecasting: Replicating a Goldman Sachs-Inspired Inflation Prediction Pipeline Using FRED Data.**

### Included
- `app.py` — complete interactive Streamlit application
- `data/semiconductor_inflation_master_dataset.csv` — supplied master FRED dataset
- `research_reference.ipynb` — original research notebook for traceability
- `requirements.txt` — dependencies (no statsmodels dependency; commodity Holt calculations use NumPy)

### Modules
1. **Inflation Forecast** — six direct H1–H6 forecasts with selected horizon models, historical PPI, and empirical prediction ranges.
2. **Device Cost Scenario** — user-controlled BOM and pass-through assumptions for an illustrative device price scenario.
3. **Surge Detection** — three-month PPI inflation momentum and the research threshold of 2.3223 percentage points.
4. **Commodity Outlook** — copper, aluminium and nickel history with damped-trend Holt-style projections.
5. **Research & Model Evidence** — research context, model evaluation evidence and limitations.

The application uses Plotly charts and interactive Streamlit controls. The code is designed to run locally and does not require paid APIs or credentials.

### Run on Windows

Open PowerShell in this folder and run:

```powershell
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Then open the local address printed by Streamlit (usually `http://localhost:8501`).

### Important research interpretation
- The target is **YoY semiconductor-sector Producer Price Index inflation**, not an individual chip price or a consumer device retail price.
- H1–H6 are direct horizon-specific estimates, not recursive predictions.
- H4 uses persistence as specified in the research horizon mapping.
- The empirical prediction range is not guaranteed coverage, especially during structural breaks and abrupt shocks.
- The device-cost tool is a hypothetical BOM/pass-through scenario, not a trained retail-price model.
- Commodity forecasts are auxiliary scenario inputs, not direct semiconductor PPI predictions.
- The supplied master dataset ends in September 2026. Refresh the dataset before presenting the forecasts as current.
- The commodity Holt-style implementation avoids `statsmodels` because some Windows environments block its compiled DLLs. Its output may differ from the notebook's exact `statsmodels` fit.

### Troubleshooting
If `pip.exe` is blocked by Windows Application Control, use `python -m pip` rather than `pip`. If Windows blocks an installed package DLL, do not disable organization security controls; use an IT-approved Python environment or ask the administrator to approve the dependency.

### Python version compatibility
This dependency set is pinned for Python 3.8. NumPy 1.24.4 is the final NumPy 1.x release line supporting Python 3.8. For a newer Python installation, use a separately created environment and update dependencies deliberately.
