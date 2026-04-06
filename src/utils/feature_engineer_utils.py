import pandas as pd
import numpy as np
import joblib
from statsmodels.tsa.statespace.sarimax import SARIMAX
from arch import arch_model
from scipy.stats import entropy


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values("Date").copy()
    df = df[["Name", "Date", "Open", "High", "Low", "Close", "Adj Close", "Volume"]]
    df["Date"] = pd.to_datetime(df["Date"])

    df["log_ret_1"] = np.log(df["Close"] / df["Close"].shift(1))
    df["log_ret_5"] = np.log(df["Close"] / df["Close"].shift(5))
    df["log_ret_21"] = np.log(df["Close"] / df["Close"].shift(21))

    df["rv_5"] = (df["log_ret_1"]**2).rolling(5).sum()
    df["rv_21"] = (df["log_ret_1"]**2).rolling(21).sum()
    df["rv_63"] = (df["log_ret_1"]**2).rolling(63).sum()

    df["vol_of_vol"] = df["rv_5"].rolling(21).std()

    df["skew_21"] = df["log_ret_1"].rolling(21).skew()
    df["kurt_21"] = df["log_ret_1"].rolling(21).kurt()

    df["downside_var_21"] = (
        df["log_ret_1"].where(df["log_ret_1"] < 0, 0) ** 2
    ).rolling(21).mean()

    df["reversal_5"] = -df["log_ret_5"]
    df["momentum_21"] = df["log_ret_21"]

    df["trend_persistence_10"] = (
        df["log_ret_1"].rolling(10).apply(lambda x: (x > 0).mean(), raw=True)
    )

    rolling_max_63 = df["Close"].rolling(63).max()
    df["drawdown_63"] = (df["Close"] - rolling_max_63) / (rolling_max_63 + 1e-9)

    df["time_since_peak_63"] = (
        df["Close"].rolling(63).apply(lambda x: len(x) - np.argmax(x) - 1, raw=True)
    )

    df["entropy_20"] = df["log_ret_1"].rolling(20).apply(
        lambda x: entropy(np.histogram(x, bins=10)[0] + 1e-9),
        raw=False,
    )

    df["ret_vol_interaction"] = df["log_ret_1"] * df["rv_5"]
    df["skew_vol_interaction"] = df["skew_21"] * df["rv_21"]

    for lag in [1, 2, 3, 5, 10]:
        df[f"log_ret_lag_{lag}"] = df["log_ret_1"].shift(lag)
        df[f"rv_21_lag_{lag}"] = df["rv_21"].shift(lag)

    if "Volume" in df.columns:
        df["Volume"] = df["Volume"].replace(0, np.nan)

        df["vol_z_21"] = (
            (df["Volume"] - df["Volume"].rolling(21).mean())
            / (df["Volume"].rolling(21).std() + 1e-9)
        )

    df["target"] = (df["Close"].shift(-5) > df["Close"]).astype(int)
    df["future_ret_5"] = np.log(df["Close"].shift(-5) / df["Close"])

    exogenus_features = ["rv_21", "skew_21"]

    sarimax = SARIMAX(
        df["log_ret_1"],
        exog=df[exogenus_features],
        order=(1, 0, 1),
    )

    sarimax_fit = sarimax.fit(disp=False)
    df["resid"] = sarimax_fit.resid

    garch = arch_model(
        df["resid"].dropna(),
        vol="GARCH",
        p=1,
        q=1,
    )

    garch_fit = garch.fit(disp="off")
    df["garch_vol"] = garch_fit.conditional_volatility

    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.dropna()

    return df