import yfinance as yf
import pandas as pd
import numpy as np
import streamlit as st
import matplotlib.pyplot as plt

st.title("📊 Algorithmic Trading Strategy Dashboard")

# -----------------------------
# Sidebar Controls
# -----------------------------
stock = st.sidebar.text_input("Stock Symbol", "AAPL")
period = st.sidebar.selectbox("Data Period", ["1y","2y","5y"], index=1)

short_window = st.sidebar.slider("Short Moving Average", 10,100,50)
long_window = st.sidebar.slider("Long Moving Average", 100,300,200)

# -----------------------------
# 1. Download Data
# -----------------------------
data = yf.download(stock, period=period)

# -----------------------------
# 2. Moving Averages
# -----------------------------
data['MA_short'] = data['Close'].rolling(short_window).mean()
data['MA_long'] = data['Close'].rolling(long_window).mean()

# -----------------------------
# 3. Trading Signals
# -----------------------------
data['Signal'] = 0
data.loc[data['MA_short'] > data['MA_long'], 'Signal'] = 1
data['Position'] = data['Signal'].diff()

# -----------------------------
# 4. Backtesting
# -----------------------------
data['Market Return'] = data['Close'].pct_change()
data['Strategy Return'] = data['Market Return'] * data['Signal'].shift(1)

data.dropna(inplace=True)

data['Cumulative Market'] = (1 + data['Market Return']).cumprod()
data['Cumulative Strategy'] = (1 + data['Strategy Return']).cumprod()

# -----------------------------
# 5. Performance Metrics
# -----------------------------
trading_days = 252

total_return = data['Cumulative Strategy'].iloc[-1] - 1
cagr = (data['Cumulative Strategy'].iloc[-1])**(trading_days/len(data)) - 1
volatility = data['Strategy Return'].std() * np.sqrt(trading_days)
sharpe_ratio = (data['Strategy Return'].mean() * trading_days) / volatility

rolling_max = data['Cumulative Strategy'].cummax()
drawdown = data['Cumulative Strategy'] / rolling_max - 1
max_drawdown = drawdown.min()

win_rate = (data['Strategy Return'] > 0).sum() / len(data)

# -----------------------------
# Dashboard Metrics
# -----------------------------
st.subheader("📈 Strategy Performance")

col1,col2,col3 = st.columns(3)

col1.metric("Total Return", f"{round(total_return*100,2)}%")
col2.metric("CAGR", f"{round(cagr*100,2)}%")
col3.metric("Volatility", f"{round(volatility*100,2)}%")

col1,col2,col3 = st.columns(3)

col1.metric("Sharpe Ratio", round(sharpe_ratio,2))
col2.metric("Max Drawdown", f"{round(max_drawdown*100,2)}%")
col3.metric("Win Rate", f"{round(win_rate*100,2)}%")

# -----------------------------
# Price + Moving Average Chart
# -----------------------------
st.subheader("📊 Price Chart")

fig, ax = plt.subplots()

ax.plot(data['Close'], label="Price")
ax.plot(data['MA_short'], label="Short MA")
ax.plot(data['MA_long'], label="Long MA")

ax.set_title(stock)
ax.legend()

st.pyplot(fig)

# -----------------------------
# Strategy vs Market
# -----------------------------
st.subheader("📈 Strategy vs Market")

fig2, ax2 = plt.subplots()

ax2.plot(data['Cumulative Market'], label="Buy & Hold")
ax2.plot(data['Cumulative Strategy'], label="Strategy")

ax2.legend()

st.pyplot(fig2)

# -----------------------------
# Show Raw Data
# -----------------------------
if st.checkbox("Show Raw Data"):
    st.write(data.tail())