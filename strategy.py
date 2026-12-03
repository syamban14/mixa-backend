import numpy as np
import pandas as pd


def compute_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    """Menghitung RSI menggunakan smoothing Wilder (EWM) yang aman dari pembagian nol/NaN."""
    if series is None or len(series) == 0:
        return pd.Series(dtype=float)

    delta = series.astype(float).diff()
    gain = delta.clip(lower=0.0).ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    loss = (-delta.clip(upper=0.0)).ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()

    rs = gain / loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    rsi = rsi.where(loss > 0.0, np.where(gain > 0.0, 100.0, 50.0))
    return rsi.fillna(50.0).clip(0.0, 100.0)


class BaseStrategy:
    """Kelas dasar (Blueprint) agar strategi bisa ditukar-tukar dengan mudah."""

    def analyze(self, df: pd.DataFrame) -> str:
        """Mengembalikan nilai 'BUY', 'SELL', atau 'HOLD'"""
        raise NotImplementedError("Fungsi ini harus diimplementasikan di subclass")


class MovingAverageStrategy(BaseStrategy):
    """
    Strategi Teknikal menggunakan Simple Moving Average (SMA).
    Beli: Jika SMA periode cepat menyilang ke atas SMA periode lambat (Golden Cross).
    Jual: Jika SMA periode cepat menyilang ke bawah SMA periode lambat (Death Cross).
    Mengevaluasi candle yang sudah close (iloc[-2] vs iloc[-3]) untuk mencegah repainting.
    """

    def __init__(self, fast_period: int = 10, slow_period: int = 50):
        self.fast_period = fast_period
        self.slow_period = slow_period

    def analyze(self, df: pd.DataFrame) -> str:
        if df.empty or len(df) < self.slow_period + 2:
            return "HOLD"

        df = df.copy()
        fast_col = f"SMA_{self.fast_period}"
        slow_col = f"SMA_{self.slow_period}"

        df = df.assign(**{
            fast_col: df["close"].rolling(window=self.fast_period).mean(),
            slow_col: df["close"].rolling(window=self.slow_period).mean(),
            "RSI_14": compute_rsi(df["close"], period=14),
        })

        last_row = df.iloc[-2]
        prev_row = df.iloc[-3]

        if (
            pd.isna(prev_row[fast_col])
            or pd.isna(prev_row[slow_col])
            or pd.isna(last_row[fast_col])
            or pd.isna(last_row[slow_col])
        ):
            return "HOLD"

        if prev_row[fast_col] <= prev_row[slow_col] and last_row[fast_col] > last_row[slow_col]:
            return "BUY"

        if prev_row[fast_col] >= prev_row[slow_col] and last_row[fast_col] < last_row[slow_col]:
            return "SELL"

        return "HOLD"


class HybridAIStrategy(BaseStrategy):
    """Strategi Pembungkus (Wrapper) untuk integrasi AI."""

    def __init__(self, ta_strategy: BaseStrategy):
        self.ta_strategy = ta_strategy

    def analyze(self, df: pd.DataFrame) -> str:
        return self.ta_strategy.analyze(df)


class RSIBreakoutStrategy(BaseStrategy):
    """
    Strategi Teknikal menggunakan Relative Strength Index (RSI Wilder).
    Beli: Jika RSI menyilang ke atas batas oversold (misal 30).
    Jual: Jika RSI menyilang ke bawah batas overbought (misal 70).
    Mengevaluasi candle yang sudah close (iloc[-2] vs iloc[-3]).
    """

    def __init__(self, period: int = 14, oversold: float = 30.0, overbought: float = 70.0):
        self.period = period
        self.oversold = oversold
        self.overbought = overbought

    def analyze(self, df: pd.DataFrame) -> str:
        if df.empty or len(df) < self.period + 3:
            return "HOLD"

        df = df.copy()
        df = df.assign(RSI=compute_rsi(df["close"], period=self.period))

        last_row = df.iloc[-2]
        prev_row = df.iloc[-3]

        if pd.isna(prev_row["RSI"]) or pd.isna(last_row["RSI"]):
            return "HOLD"

        if prev_row["RSI"] <= self.oversold and last_row["RSI"] > self.oversold:
            return "BUY"

        if prev_row["RSI"] >= self.overbought and last_row["RSI"] < self.overbought:
            return "SELL"

        return "HOLD"


class BollingerBandsStrategy(BaseStrategy):
    """
    Strategi Teknikal menggunakan Bollinger Bands.
    Beli: Jika harga penutupan menyilang ke atas pita bawah (Lower Band).
    Jual: Jika harga penutupan menyilang ke bawah pita atas (Upper Band).
    Mengevaluasi candle yang sudah close (iloc[-2] vs iloc[-3]).
    """

    def __init__(self, period: int = 20, std_dev: float = 2.0):
        self.period = period
        self.std_dev = std_dev

    def analyze(self, df: pd.DataFrame) -> str:
        if df.empty or len(df) < self.period + 2:
            return "HOLD"

        df = df.copy()
        sma = df["close"].rolling(window=self.period).mean()
        std = df["close"].rolling(window=self.period).std()

        df = df.assign(
            UpperBand=sma + (std * self.std_dev),
            LowerBand=sma - (std * self.std_dev),
        )

        last_row = df.iloc[-2]
        prev_row = df.iloc[-3]

        if (
            pd.isna(prev_row["UpperBand"])
            or pd.isna(prev_row["LowerBand"])
            or pd.isna(last_row["UpperBand"])
            or pd.isna(last_row["LowerBand"])
        ):
            return "HOLD"

        if prev_row["close"] <= prev_row["LowerBand"] and last_row["close"] > last_row["LowerBand"]:
            return "BUY"

        if prev_row["close"] >= prev_row["UpperBand"] and last_row["close"] < last_row["UpperBand"]:
            return "SELL"

        return "HOLD"


class GridTradingStrategy(BaseStrategy):
    """
    Strategi Grid Trading (Ping-Pong) dengan konfirmasi pantulan agar tidak menangkap pisau jatuh.
    Mengevaluasi candle yang sudah close (iloc[-2] vs iloc[-3]).
    """

    def __init__(self, period: int = 20):
        self.period = period

    def analyze(self, df: pd.DataFrame) -> str:
        if df.empty or len(df) < self.period + 2:
            return "HOLD"

        df = df.copy()
        df = df.assign(
            HighestHigh=df["high"].rolling(window=self.period).max(),
            LowestLow=df["low"].rolling(window=self.period).min(),
        )

        last_row = df.iloc[-2]
        prev_row = df.iloc[-3]

        if pd.isna(last_row["LowestLow"]) or pd.isna(last_row["HighestHigh"]) or pd.isna(prev_row["close"]):
            return "HOLD"

        has_bounce = (last_row["close"] > last_row["open"]) or (last_row["close"] > prev_row["close"])
        if last_row["close"] <= last_row["LowestLow"] * 1.005 and has_bounce:
            return "BUY"

        if last_row["close"] >= last_row["HighestHigh"] * 0.995:
            return "SELL"

        return "HOLD"
