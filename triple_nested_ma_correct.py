'''
    Backtesting triple nested moving average.
    Idea from here: https://lirannh.medium.com/forget-50-indicators-this-3-line-qqq-strategy-beats-90-of-traders-85eb3edbddc2
    adapted by me for Python.

    1. First make sure the market is in an uptrend:
        ma1 > ma2(of ma1) > ma3(of ma2)
        and
        price > ma3
    2. Enter a long trade when: uptrend and close < sma(5) - entry_mult * atr
        atr = average true range
        entry_mult = multiplier
    3. Calculate take profit: long_exit = close > sma(5) + exit_mult * atr
'''


from datetime import timedelta, date
import argparse
import pandas as pd
import yfinance as yf
from backtesting import Backtest, Strategy
import quantstats as qs
import matplotlib.pyplot as plt


# =========================
# DATA LOADER
# =========================
def load_stock_data_from_yahoo(ticker):
    today = date.today()
    start_date = date(today.year - 10, today.month, today.day)
    end_date = today - timedelta(days=1)

    ticker_obj = yf.Ticker(ticker)

    df = ticker_obj.history(
        start=start_date,
        end=end_date,
        interval="1d",
        auto_adjust=True
    )

    df = df[['Open', 'High', 'Low', 'Close', 'Volume']]

    # 🔥 REMOVE TIMEZONE
    df.index = df.index.tz_localize(None)

    return df



# =========================
# ATR
# =========================
def calculate_atr(df, period=20):
    high = df["High"]
    low = df["Low"]
    close = df["Close"]

    prev_close = close.shift(1)

    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs()
    ], axis=1).max(axis=1)

    atr = tr.ewm(alpha=1/period, adjust=False).mean()

    return atr


# =========================
# PREP DATA
# =========================
def get_triple_ma_data(ticker, period):
    df = load_stock_data_from_yahoo(ticker)

    df["SMA_1"] = df["Close"].rolling(window=period).mean()
    df["SMA_2"] = df["SMA_1"].rolling(window=period).mean()
    df["SMA_3"] = df["SMA_2"].rolling(window=period).mean()

    df["ATR"] = calculate_atr(df, period=20)

    df["MEAN"] = df["Close"].rolling(window=5).mean()

    df.dropna(inplace=True)

    return df


# =========================
# STRATEGY
# =========================
class Triple_MA_Strategy(Strategy):

    def init(self):
        self.stop_loss = None
        self.entry_mult = 2
        self.last_trade_count = 0
        self.stop_series = []
        self.exit_mult = 2

    def next(self):

        price = self.data.Close[-1]
        atr = self.data.ATR[-1]

        sma1 = self.data.SMA_1[-1]
        sma2 = self.data.SMA_2[-1]
        sma3 = self.data.SMA_3[-1]
        mean = self.data.MEAN[-1]

        # Current and previous regime
        uptrend = False
        if sma1 > sma2 > sma3 and self.data.Close > sma3:
            uptrend = True

        current_date = self.data.index[-1]

        # ======================
        # ENTRY: New Uptrend Only
        # ======================
        if self.position.size == 0:

            if uptrend:
                if uptrend and price < mean - self.entry_mult * atr:
                    self.buy()

        #
        # Exit
        #
        if self.position:
            if price > mean + self.exit_mult * atr:
                self.position.close()


def plot_full_strategy(df, stats):

    equity = stats['_equity_curve']['Equity']
    trades = stats['_trades']

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(15, 10),
        sharex=True,
        gridspec_kw={'height_ratios': [3, 1]}
    )

    # =====================
    # UPTREND SHADING
    # =====================
    uptrend = (df["SMA_1"] > df["SMA_2"]) & (df["SMA_2"] > df["SMA_3"])

    ax1.fill_between(
        df.index,
        df["Close"].min(),
        df["Close"].max(),
        where=uptrend,
        color="green",
        alpha=0.08
    )

    # =====================
    # PRICE + MAs
    # =====================
    ax1.plot(df.index, df["Close"], label="Close", color="black", linewidth=1.8)
    ax1.plot(df.index, df["SMA_1"], label="SMA 1", color="blue")
    ax1.plot(df.index, df["SMA_2"], label="SMA 2", color="orange")
    ax1.plot(df.index, df["SMA_3"], label="SMA 3", color="green")
    '''
    if "Stop" in df.columns:
        ax1.plot(df.index, df["Stop"],
                 color="red",
                 linestyle="--",
                 linewidth=1.2,
                 label="ATR Stop")
    '''

    # =====================
    # TRADE MARKERS
    # =====================
    for _, trade in trades.iterrows():

        ax1.scatter(
            trade["EntryTime"],
            trade["EntryPrice"],
            marker="^",
            color="green",
            s=100
        )

        ax1.scatter(
            trade["ExitTime"],
            trade["ExitPrice"],
            marker="v",
            color="red",
            s=100
        )

    ax1.set_title("Triple MA Strategy with Uptrend Shading")
    ax1.legend()
    ax1.grid(alpha=0.3)

    # =====================
    # EQUITY PANEL
    # =====================
    ax2.plot(equity.index, equity, color="purple", linewidth=1.5)
    ax2.set_title("Equity Curve")
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument('-t', '--ticker', required=True)
    args = parser.parse_args()

    df = get_triple_ma_data(args.ticker, period=20)

    bt = Backtest(df, Triple_MA_Strategy,
                  cash=10000,
                  commission=0.001,
                  exclusive_orders=True,
                  finalize_trades=True)

    stats = bt.run()
    '''
    stop_series = pd.Series(
        stats._strategy.stop_series,
        index=df.index[-len(stats._strategy.stop_series):]
    )

    df.loc[stop_series.index, "Stop"] = stop_series
    '''

    print(stats)

    equity = stats['_equity_curve']['Equity']

    # Convert to daily returns
    strategy_returns = equity.pct_change().dropna()
    buy_hold_returns = df['Close'].pct_change().dropna()

    qs.reports.html(
        strategy_returns,
        benchmark=buy_hold_returns,
        output="report.html",
        title="Triple MA Strategy Report"
    )

    # 🔥 Print trades after backtest
    trades = stats['_trades']

    for _, trade in trades.iterrows():
        result = "WIN ✅" if trade['PnL'] > 0 else "LOSS ❌"

        print(
            f"{trade['ExitTime'].date()} | "
            f"BUY {trade['EntryPrice']:.2f} → "
            f"SELL {trade['ExitPrice']:.2f} | "
            f"P/L: {trade['PnL']:.2f} | {result}"
        )
    bt.plot()

    plot_full_strategy(df, stats)
