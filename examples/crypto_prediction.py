import ccxt
import pandas as pd
import matplotlib.pyplot as plt
from model import Kronos, KronosTokenizer, KronosPredictor
import matplotlib.dates as mdates
import torch
import requests
import os
from datetime import datetime, timezone

# ===== FX helper =====
def fetch_usd_to_sgd_rate():
    url = "https://api.exchangerate.host/convert"
    params = {"from": "USD", "to": "SGD"}
    resp = requests.get(url, params=params, timeout=5)
    resp.raise_for_status()
    data = resp.json()
    rate = data.get("result")
    if rate is None:
        raise RuntimeError(f"USD→SGD fetch failed: {data}")
    print(f"[FX] 1 USD = {rate:.6f} SGD (live)")
    return rate

# ========= Configs =========
SYMBOL = 'XRP/USDT'     # <-- You are using XRP/USDT
TIMEFRAME = '15m'
LIMIT = 400
SAVE_DIR = "predictions"

# ===== Main Script Begins =====
try:
    USD_TO_SGD = fetch_usd_to_sgd_rate()
except Exception as e:
    print("Warning:", e)
    print("Using fallback USD→SGD rate of 1.35")
    USD_TO_SGD = 1.28

def plot_history_and_prediction(kline_df, pred_df, y_timestamp, save_path):
    # 将所有时间戳转换为 naive 时间戳，去掉时区信息
    kline_df['timestamp'] = kline_df['timestamp'].dt.tz_localize(None)
    pred_df.index = pred_df.index.tz_localize(None)
    y_timestamp = y_timestamp.dt.tz_localize(None)

    # 创建一个图表，分为左右两个子图
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6), sharey=True)

    # 绘制左边的历史数据（历史 Close Price）
    ax1.plot(kline_df['timestamp'], kline_df['close'], label='Close Price', color='blue', linewidth=1.5)
    ax1.set_title('Historical Data', fontsize=16)
    ax1.set_xlabel('Timestamp', fontsize=14)
    ax1.set_ylabel('Close Price', fontsize=14)
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc='upper left', fontsize=12)

    # 绘制右边的预测数据（预测 Close Price）
    ax2.plot(y_timestamp, pred_df['close'], label='Predicted Close Price', color='red', linewidth=1.5)
    ax2.set_title('Predicted Data', fontsize=16)
    ax2.set_xlabel('Timestamp', fontsize=14)
    ax2.set_ylabel('Close Price', fontsize=14)
    ax2.grid(True)
    ax2.legend(loc='upper left', fontsize=12)

    # 格式化 X 轴为日期时间
    # ax1.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d %H:%M'))
    # ax2.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d %H:%M'))
    # plt.xticks(rotation=45)

    # plt.tight_layout()
        # Date formatting + diagonal ticks
    for ax in (ax1, ax2):
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d\n%H:%M'))
        for label in ax.get_xticklabels():
            label.set_rotation(45)
            label.set_ha('right')

    plt.tight_layout()
    # Ensure save directory exists, then save with timestamp
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"Chart saved to: {save_path}")

    # Show if you still want an on-screen preview
    # plt.show()
    plt.close(fig)

def calculate_percentage_change(actual, predicted):
    return (predicted - actual) / actual * 100

# =============== Fetch data ===============
exchange = ccxt.binance()
ohlcv = exchange.fetch_ohlcv(SYMBOL, TIMEFRAME, limit=LIMIT)

# 转换为 Pandas DataFrame
df = pd.DataFrame(ohlcv, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])

# 将时间戳从 UTC 转换为中国标准时间 (CST)
df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')  # 将时间戳转换为 datetime 格式
df['timestamp'] = df['timestamp'].dt.tz_localize('UTC').dt.tz_convert('Asia/Shanghai')  # 转换为 CST 时区

# 只保留最新的 400 条数据
df = df.tail(LIMIT)

# Verify the symbol being used
print(f"Using symbol: {SYMBOL} (XRP/USDT) with timeframe {TIMEFRAME}")
print("Sample of historical data (head):")
print(df.head())
print("Sample of historical data (tail):")
print(df.tail())

# USD -> SGD conversions (USDT ~ USD)
for col in ['open', 'high', 'low', 'close']:
    df[f'{col}_sgd'] = df[col] * USD_TO_SGD

# 加载模型和 Tokenizer
tokenizer = KronosTokenizer.from_pretrained("NeoQuasar/Kronos-Tokenizer-base")
model = Kronos.from_pretrained("NeoQuasar/Kronos-base")

# Choose the best available device on Mac
if torch.backends.mps.is_available():
    device = "mps"           # Apple Silicon GPU
    print("Using MPS device")
elif torch.cuda.is_available():
    device = "cuda:0"        # NVIDIA CUDA (not your case)
    print("Using CUDA device")
else:
    device = "cpu"           # Fallback
    print("Using CPU device")

# 初始化预测器
predictor = KronosPredictor(model, tokenizer, device=device, max_context=512)

# 准备数据
lookback = LIMIT  # 使用最新的400条数据
pred_len = 100  # 预测未来2小时（8个15分钟数据点）

x_df = df[['open', 'high', 'low', 'close', 'volume']]
x_timestamp = pd.Series(df['timestamp'])  # 获取最新的时间戳，确保顺序正确

# 生成未来预测的时间戳（接在最后一根K线之后）
last_time = df['timestamp'].iloc[-1]
y_timestamp = pd.Series(pd.date_range(
    start=last_time + pd.Timedelta(minutes=15),
    periods=pred_len,
    freq='15min',
    tz="Asia/Shanghai"  # 明确设置时区为 Asia/Shanghai
))

# 进行预测
pred_df = predictor.predict(
    df=x_df,
    x_timestamp=x_timestamp,
    y_timestamp=y_timestamp,
    pred_len=pred_len,
    T=1.0,
    top_p=0.9,
    sample_count=1,
    verbose=True
)

# 确保预测数据的时间戳正确设置
pred_df.index = y_timestamp  # 设置预测数据的时间戳为 y_timestamp

# # 打印预测数据
# print("预测数据：")
# print(pred_df)

# Add SGD column to predictions
pred_df['close_sgd'] = pred_df['close'] * USD_TO_SGD

# Print predicted head
print("Predictions (head):")
print(pred_df.head())

# =============== % change vs last close ===============
last_close_usd = df['close'].iloc[-1]
pred_changes = pred_df['close'].apply(lambda x: calculate_percentage_change(last_close_usd, x))
last_close_sgd = last_close_usd * USD_TO_SGD

print("\nPredicted percentage change vs last known close:")
print(pred_changes)

# =============== Plot, Save & Log ===============
timestamp_str = datetime.now(timezone.utc).astimezone().strftime('%Y%m%d_%H%M%S')
base_name = f"{SYMBOL.replace('/','-')}_{TIMEFRAME}_{timestamp_str}"
run_dir = os.path.join(SAVE_DIR, base_name)
os.makedirs(run_dir, exist_ok=True)

img_path = os.path.join(run_dir, f"{base_name}.png")
log_path = os.path.join(run_dir, f"{base_name}.log")

# Save chart image
plot_history_and_prediction(df, pred_df, y_timestamp, img_path)

# Build and write a detailed log file
lines = []
lines.append(f"Run: {base_name}")
lines.append(f"Symbol: {SYMBOL}")
lines.append(f"Timeframe: {TIMEFRAME}")
lines.append(f"FX USD→SGD: {USD_TO_SGD:.6f}")
lines.append(f"Device: {device}")
lines.append(f"Model: Kronos-base | Tokenizer: Kronos-Tokenizer-base")
lines.append(f"History rows used: {len(df)}")
lines.append(f"Prediction length: {pred_len}")
lines.append(f"Last known close (USD): {last_close_usd:.6f}")
lines.append(f"Last known close (SGD): {last_close_sgd:.6f}")
lines.append("")  # blank line

lines.append("Detailed predictions (USD and SGD) with % change:")
for i in range(pred_len):
    t = y_timestamp.iloc[i]
    usd = float(pred_df['close'].iloc[i])
    sgd = float(pred_df['close_sgd'].iloc[i])
    pct = float(pred_changes.iloc[i])
    lines.append(f"Time: {t} | Close USD: {usd:.6f} | Close SGD: {sgd:.6f} | Δ%: {pct:.3f}")

with open(log_path, "w", encoding="utf-8") as f:
    f.write("\n".join(lines))

print(f"Log saved to: {log_path}")

# =============== Detailed Printout ===============
print("\nDetailed predictions (USD and SGD) with % change:")
for i in range(pred_len):
    t = y_timestamp.iloc[i]
    usd = pred_df['close'].iloc[i]
    sgd = pred_df['close_sgd'].iloc[i]
    pct = pred_changes.iloc[i]
    print(f"Time: {t} | Close USD: {usd:.6f} | Close SGD: {sgd:.6f} | Δ%: {pct:.3f}")
