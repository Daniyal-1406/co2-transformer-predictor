import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler

def load_data(path="co2.csv"):
    """
    Loads CO2 data, cleans it, scales it properly
    without data leakage, and returns train/test splits.
    """
    # Load CSV
    df = pd.read_csv(path)

    # Keep only valid readings (missing values stored as -99.99)
    df = df[df["average"] > 0].reset_index(drop=True)

    # Keep date for plotting later
    # Combine year + month into a proper datetime column
    df["date"] = pd.to_datetime(
        df[["year", "month"]].assign(day=1)
    )

    # Extract CO2 values as a numpy array
    data = df["average"].values.reshape(-1, 1)
    # reshape(-1,1) turns [315, 317, 318...]
    # into [[315], [317], [318]...]
    # because sklearn expects 2D input

    # ── SPLIT BEFORE SCALING ──────────────────────────────────────
    # 90% train, 10% test - chronological, never shuffle time series
    split = int(len(data) * 0.9)

    train_raw = data[:split]
    test_raw  = data[split:]
    dates     = df["date"].values  # keep dates for plotting

    # ── SCALE ONLY ON TRAIN ───────────────────────────────────────
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaler.fit(train_raw)          # learn min/max from train only

    train_scaled = scaler.transform(train_raw)
    test_scaled  = scaler.transform(test_raw)

    print(f"Total data points : {len(data)}")
    print(f"Training samples  : {len(train_scaled)}")
    print(f"Test samples      : {len(test_scaled)}")
    print(f"Date range        : {dates[0]} → {dates[-1]}")

    return train_scaled, test_scaled, scaler, dates


def create_sequences(data, seq_len=60):
    """
    Converts time series into (input_window, target) pairs.

    Example with seq_len=3 and data=[a,b,c,d,e]:
    → X[0]=[a,b,c]  y[0]=d
    → X[1]=[b,c,d]  y[1]=e

    Args:
        data    : scaled numpy array, shape (n, 1)
        seq_len : how many past months to look at

    Returns:
        X : shape (samples, seq_len, 1)
        y : shape (samples, 1)
    """
    X, y = [], []

    for i in range(len(data) - seq_len):
        X.append(data[i : i + seq_len])   # 60 months input
        y.append(data[i + seq_len])        # next month target

    return np.array(X), np.array(y)