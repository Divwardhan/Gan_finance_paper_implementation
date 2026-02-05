import torch
import numpy as np

def generate_synthetic(
    G, S, R,
    num_samples,
    seq_len,
    noise_dim,
    device
):
    G.eval(); S.eval(); R.eval()

    with torch.no_grad():
        z = torch.randn(num_samples, seq_len, noise_dim).to(device)
        h_hat = S(G(z))
        x_hat = R(h_hat)

    return x_hat.cpu().numpy()
