# Volatility Forecasting and Value-at-Risk for Indian Equity Indices

Nifty 50 and Bank Nifty: stylised facts, GARCH-family models, rolling out-of-sample
forecasts, VaR / Expected Shortfall, Kupiec and Christoffersen backtests, stress-period
analysis, an automatic report and a Streamlit dashboard.

## Quick start
```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python run_all.py            # downloads data, runs everything (a few minutes)
streamlit run app.py         # interactive dashboard
python -m pytest -q          # unit tests (or: python tests/test_core.py)
```
Outputs go to `results/`: `report.md`, `report.pdf`, CSV tables, `figures/`, saved forecasts.

Useful flags: `--fast` (re-fit every 63 days), `--jobs 4` (parallel models), `--refresh`
(re-download), `--recompute` (redo cached forecasts).

### If the download fails
Download the historical index data from niftyindices.com / nseindia.com and save as
`data/raw/Nifty_50.csv`, `data/raw/Bank_Nifty.csv`, `data/raw/India_VIX.csv`
(columns Date, Open, High, Low, Close). Without High/Low the Parkinson proxy is skipped.
`--allow-synthetic` generates fake data purely to test the code; the report then carries a
warning banner. **Never submit synthetic results as findings.**

## Layout
| File | Role (brief section) |
|---|---|
| `config.py` | window length, re-fit frequency, VaR levels, stress windows |
| `volvar/data.py` | acquisition, cleaning, returns, frozen snapshot + manifest |
| `volvar/stats_tests.py` | descriptive stats, ADF, KPSS, ACF, Ljung-Box, ARCH-LM, JB, sign-bias |
| `volvar/models.py` | GARCH / GJR / EGARCH, Normal and Student-t, ML estimation |
| `volvar/forecast.py` | baselines (constant, rolling, EWMA) and rolling OOS forecasts |
| `volvar/evaluate.py` | MSE, QLIKE, Diebold-Mariano, yearly sub-periods |
| `volvar/risk.py` | parametric / historical / filtered-HS VaR, ES, Kupiec, Christoffersen, Basel zones |
| `volvar/stress.py` | stress vs calm losses, violations, reaction speed |
| `volvar/analysis.py` | in-sample AIC/BIC + residual diagnostics, India VIX comparison |
| `volvar/report.py` | builds the report from the result tables |
| `app.py` | Streamlit dashboard |

## Design notes
* No look-ahead: the forecast for day t uses returns up to t-1 only (verified by a unit test).
* Models are estimated with scipy (not `arch`), so the code has few dependencies; a test
  checks that known GJR-t parameters are recovered from simulated data.
* Layers save to disk (`results/forecasts_*.csv`), so the slow step runs once.

## Not implemented (optional items in the brief)
Skewed-t innovations, formal ES backtest, regime-switching models, ML benchmark,
Model Confidence Set.
