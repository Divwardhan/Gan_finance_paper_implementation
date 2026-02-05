import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from utils.data_utils import (
    load_price_data,
    compute_features,
    normalize_features,
    create_sequences,
    inverse_transform
)

from models.timegan import (
    Embedder, Recovery, Generator,
    Supervisor, Discriminator
)

from training.train_timegan import (
    train_autoencoder,
    train_supervisor,
    train_timegan
)

from evaluation.distribution import plot_kde, plot_qq
from evaluation.temporal import plot_acf_pacf, plot_rolling_vol
from evaluation.stress import plot_drawdown
from evaluation.generate import generate_synthetic


# =====================
# CONFIG
# =====================
TICKER = "^NSEI"      # NIFTY 50
START = "2001-01-01"
END = "2024-01-01"
SEQ_LEN = 60
BATCH_SIZE = 256

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")


# =====================
# LOAD + PREP DATA
# =====================
df = load_price_data(TICKER, START, END)
df = compute_features(df)

features = ["log_return", "volatility"]
scaled, scaler = normalize_features(df, features)

sequences = create_sequences(scaled, SEQ_LEN)

print("Raw feature shape:", scaled.shape)
print("Sequence tensor shape:", sequences.shape)


# =====================
# DATASET
# =====================
dataset = TensorDataset(torch.tensor(sequences, dtype=torch.float32))
loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)


# =====================
# MODEL SETUP
# =====================
input_dim = sequences.shape[2]
hidden_dim = 24
noise_dim = 8
seq_len = sequences.shape[1]

E = Embedder(input_dim, hidden_dim).to(device)
R = Recovery(hidden_dim, input_dim).to(device)
G = Generator(noise_dim, hidden_dim).to(device)
S = Supervisor(hidden_dim).to(device)
D = Discriminator(hidden_dim).to(device)


# =====================
# TRAINING
# =====================
train_autoencoder(
    E, R,
    loader,
    epochs=200,
    device=device
)

train_supervisor(
    E, S,
    loader,
    epochs=80,
    device=device
)

train_timegan(
    E, R, G, S, D,
    loader,
    epochs=500,
    seq_len=seq_len,
    noise_dim=noise_dim,
    device=device
)


# =====================
# GENERATE SYNTHETIC
# =====================
synthetic = generate_synthetic(
    G, S, R,
    num_samples=1000,
    seq_len=seq_len,
    noise_dim=noise_dim,
    device=device
)

print("Synthetic shape:", synthetic.shape)


# =====================
# INVERSE TRANSFORM
# =====================
synthetic_real = inverse_transform(synthetic, scaler)
real_real = inverse_transform(sequences[:1000], scaler)

real_returns = real_real[:, :, 0].flatten()
synthetic_returns = synthetic_real[:, :, 0].flatten()


# =====================
# EVALUATION
# =====================
plot_kde(
    real_returns,
    synthetic_returns,
    title="KDE: Real vs Synthetic Returns"
)

plot_qq(
    real_returns,
    synthetic_returns,
    title="QQ Plot: Real vs Synthetic Returns"
)

plot_acf_pacf(
    np.abs(real_real[0, :, 0]),
    title="ACF |Returns| — Real"
)

plot_acf_pacf(
    np.abs(synthetic_real[0, :, 0]),
    title="ACF |Returns| — Synthetic"
)



plot_rolling_vol(
    real_real[0, :, 0]
)

plot_rolling_vol(
    synthetic_real[0, :, 0]
)

plot_drawdown(
    real_real[0, :, 0],
    synthetic_real[0, :, 0]
)

