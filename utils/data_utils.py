# Responsibilities of this file:

# Load price data

# Compute financial features

# Normalize

# Create sliding windows (for TimeGAN)

import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.preprocessing import StandardScaler


def load_price_data(
    ticker: str,
    start: str,
    end: str
) -> pd.DataFrame:
    """
    Download price data from Yahoo Finance
    Robust to MultiIndex columns and missing Adj Close
    """
    df = yf.download(ticker, start=start, end=end, auto_adjust=False)

    # If columns are MultiIndex, flatten them
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    # Prefer Adj Close, fallback to Close
    if 'Adj Close' in df.columns:
        price_col = 'Adj Close'
    elif 'Close' in df.columns:
        price_col = 'Close'
    else:
        raise ValueError("Neither 'Adj Close' nor 'Close' found in data")

    df = df[[price_col]].dropna()
    df.rename(columns={price_col: 'price'}, inplace=True)

    return df


def compute_features(
    df: pd.DataFrame,
    vol_window: int = 20
) -> pd.DataFrame:
    """
    Compute log returns and rolling volatility
    """
    df = df.copy()

    df['log_return'] = np.log(df['price']).diff()

    df['volatility'] = (
        df['log_return']
        .rolling(window=vol_window)
        .std()
    )

    df.dropna(inplace=True)
    return df


def normalize_features(
    df: pd.DataFrame,
    feature_cols
):
    """
    Standardize features (mean=0, std=1)
    """
    scaler = StandardScaler()
    scaled = scaler.fit_transform(df[feature_cols])
    return scaled, scaler


def create_sequences(
    data: np.ndarray,
    seq_len: int
):
    """
    Convert time-series into overlapping sequences
    """
    sequences = []
    for i in range(len(data) - seq_len + 1):
        sequences.append(data[i:i + seq_len])
    return np.array(sequences)

def inverse_transform(sequences, scaler):
    flat = sequences.reshape(-1, sequences.shape[-1])
    inv = scaler.inverse_transform(flat)
    return inv.reshape(sequences.shape)
