from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot_acf_pacf(series, lags=30, title=""):
    # Clean input
    series = np.asarray(series).squeeze()
    series = series[~np.isnan(series)]

    n = len(series)
    if n < 4:
        raise ValueError("Time series too short for ACF/PACF")

    # ACF: up to n-1
    acf_lags = min(lags, n - 1)

    # PACF: strictly < n/2
    pacf_lags = min(lags, (n // 2) - 1)

    if pacf_lags < 1:
        raise ValueError("Time series too short for PACF")

    fig, ax = plt.subplots(1, 2, figsize=(12, 4))

    plot_acf(
        series,
        lags=acf_lags,
        ax=ax[0],
        zero=False
    )

    plot_pacf(
        series,
        lags=pacf_lags,
        ax=ax[1],
        method="ywm"
    )

    fig.suptitle(title)
    plt.tight_layout()
    plt.show()


def plot_rolling_vol(series, window=10):
    series = np.asarray(series).squeeze()
    series = series[~np.isnan(series)]

    vol = (
        pd.Series(series)
        .rolling(window)
        .std()
        .dropna()
    )

    plt.figure(figsize=(8, 4))
    plt.plot(vol)
    plt.title("Rolling Volatility")
    plt.xlabel("Time")
    plt.ylabel("Std Dev")
    plt.show()
