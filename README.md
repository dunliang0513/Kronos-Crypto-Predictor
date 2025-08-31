# Kronos Crypto Predictor

Forecast crypto price movements using Kronos with a runnable, crypto-focused example pipeline and a simple Web UI.

Not financial advice. Use at your own risk.

## Features
- Crypto example script: `examples/crypto_prediction.py`
- Kronos-based time-series forecasting with OHLCV
- Auto device selection (CPU, CUDA, MPS on Apple Silicon)
- Web UI for interactive predictions (`webui/`)
- Easy to extend with new symbols, features, or models

## Requirements
- Python 3.10+
- pip
- Internet access for model/data downloads (Hugging Face, Binance via CCXT, and FX API)

## Installation
```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Quick Start (CLI)
- Run the crypto example (uses Binance via `ccxt` and live USD→SGD FX):
```bash
python -m examples.crypto_prediction
```
- Optional flags (edit the script or pass via env/config if you adapt it):
  - `SYMBOL` (e.g., `XRP/USDT`, `BTC/USDT`)
  - `TIMEFRAME` (e.g., `15m`)
  - `LIMIT` context length (e.g., `400`)
  - `pred_len` forecast length (e.g., `100`)
- Notes:
  - Downloads tokenizer/model from Hugging Face on first run:
    - `NeoQuasar/Kronos-Tokenizer-base`
    - `NeoQuasar/Kronos-base`
  - Auto-selects device: MPS (Mac) > CUDA > CPU
  - Uses `exchangerate.host` for USD→SGD; falls back if unreachable

## Quick Start (Web UI)
- Launch the Web UI and visit http://localhost:7070:
```bash
cd webui
python run.py      # or: ./start.sh
```
- See `webui/README.md` for features and troubleshooting.

## Examples
- `examples/crypto_prediction.py`: Live crypto example with plotting and logs
- `examples/prediction_example.py`: Local CSV example with visualization
- `examples/prediction_wo_vol_example.py`: Example without volume/amount

## Configuration
- Proxies (if needed): `HTTP_PROXY`, `HTTPS_PROXY`
- Local data: point scripts to your CSV/Feather/Parquet if not using exchange APIs
- Reproducibility: add and set a `--seed` or constant seed in your scripts if desired

## Project Structure
```
.
├─ examples/                 # Example scripts
│  ├─ crypto_prediction.py
│  ├─ prediction_example.py
│  └─ prediction_wo_vol_example.py
├─ model/                    # Kronos models + docs
│  └─ README.md
├─ finetune/                 # Finetuning pipeline (Qlib-based)
├─ webui/                    # Flask-based Web UI
├─ predictions/              # Saved charts and logs from runs
├─ figures/                  # Images used in docs
├─ requirements.txt          # Python dependencies
├─ LICENSE
└─ README.md                 # This file
```

## Extending
- Symbols: adjust `SYMBOL` and `TIMEFRAME` in your script or add args
- Features: add indicators (RSI, MACD, rolling stats), on-chain metrics, order book features
- Models: swap in `Kronos-small`/`Kronos-base` or finetuned checkpoints
- Backtesting: connect predictions to a basic strategy/backtester

## Troubleshooting
- First-run model download is slow: this pulls from Hugging Face and may take time
- CCXT/Exchange errors: ensure symbol/timeframe exists on the selected exchange
- MPS/CUDA not used: confirm `torch.backends.mps.is_available()` or `torch.cuda.is_available()`
- Plot display on servers: the script saves `.png` under `predictions/`; GUI display is optional

## License
This repository builds on the Kronos project. See `LICENSE` for terms.

## Acknowledgements
- Kronos authors and contributors for the foundational codebase
- Open-source community for libraries used (PyTorch, Hugging Face, CCXT, Pandas, Matplotlib, etc.)
