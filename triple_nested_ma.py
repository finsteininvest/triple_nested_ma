from datetime import timedelta, date
import argparse
import pandas as pd
import yfinance as yf
from backtesting import Backtest, Strategy


# =========================
# DATA LOADER
# =========================
def load_stock_data_from_yahoo(ticker):
    today = date.today()
    start_date = date(today.year - 10, today.month, today.day)
    end_date = today - timedelta(days=1)

    df = yf.download(
        ticker,
        start=start_date,
        end=end_date,
        interval="1d",
        auto_adjust=True
    )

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

    df.dropna(inplace=True)

    return df


# =========================
# STRATEGY
# =========================
class Triple_MA_Strategy(Strategy):

    def init(self):
        self.stop_loss = None
        self.entry_mult = 1

    def next(self):

        price = self.data.Close[-1]
        atr = self.data.ATR[-1]

        sma1 = self.data.SMA_1[-1]
        sma2 = self.data.SMA_2[-1]
        sma3 = self.data.SMA_3[-1]

        uptrend = sma1 > sma2 > sma3

        # ENTRY
        if not self.position:
            if uptrend and price < sma1 - self.entry_mult * atr:
                self.buy()
                self.stop_loss = price - 2 * atr

        # TRAILING STOP
        if self.position:
            new_stop = price - 2 * atr

            if self.stop_loss is None or new_stop > self.stop_loss:
                self.stop_loss = new_stop

            if price < self.stop_loss:
                self.position.close()


if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument('-t', '--ticker', required=True)
    args = parser.parse_args()

    df = get_triple_ma_data(args.ticker, period=20)

    bt = Backtest(df, Triple_MA_Strategy,
                  cash=10000,
                  commission=0.001)

    stats = bt.run()
    print(stats)

    bt.plot()
