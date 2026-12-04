"""Central configuration for the project. Edit here, not inside the modules."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_RAW = ROOT / "data" / "raw"
DATA_PROC = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
FIGS = RESULTS / "figures"

# display name -> Yahoo Finance ticker
INDICES = {"Nifty 50": "^NSEI", "Bank Nifty": "^NSEBANK"}
VIX_NAME, VIX_TICKER = "India VIX", "^INDIAVIX"
START_DATE = "2008-01-01"
END_DATE = None            # None = up to today

# Rolling out-of-sample design
WINDOW = 1000              # estimation window (trading days, ~4 years)
REFIT_EVERY = 21           # re-estimate parameters every ~month
HS_WINDOW = 500            # historical-simulation window
EWMA_LAMBDA = 0.94         # RiskMetrics decay
ROLL_SHORT = 60            # short rolling-std window
VAR_LEVELS = (0.05, 0.01)  # tail probabilities -> 95% and 99% VaR
ANNUAL = 252

# Stress windows (inclusive). Everything else in the OOS sample is "calm".
STRESS = {
    "2020 COVID crash": ("2020-02-20", "2020-04-30"),
    "2022 global tightening": ("2022-01-01", "2022-06-30"),
    "2024 election shock": ("2024-05-20", "2024-06-28"),
}

SEED = 42
