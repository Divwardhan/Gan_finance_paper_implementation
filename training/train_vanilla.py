# training/train_vanilla.py

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import numpy as np

from models.vanilla_gan import Generator, Discriminator


def train_vanilla_gan(
    real_returns,
    epochs=1000,
    batch_size=128,
    noise_dim=16,
    lr=1e-4,
    device="cpu"
):
    dataset = TensorDataset(
        torch.tensor(real_returns, dtype=torch.float32)
    )
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    G = Generator(noise_dim).to(device)
    D = Discriminator().to(device)

    opt_G = torch.optim.Adam(G.parameters(), lr=lr)
    opt_D = torch.optim.Adam(D.parameters(), lr=lr)

    criterion = nn.BCELoss()

    for epoch in range(epochs):
        for (real_x,) in loader:
            real_x = real_x.to(device)

            # ---------------------
            # Train Discriminator
            # ---------------------
            z = torch.randn(len(real_x), noise_dim).to(device)
            fake_x = G(z)

            real_labels = torch.ones(len(real_x), 1).to(device)
            fake_labels = torch.zeros(len(real_x), 1).to(device)

            loss_D = (
                criterion(D(real_x), real_labels) +
                criterion(D(fake_x.detach()), fake_labels)
            )

            opt_D.zero_grad()
            loss_D.backward()
            opt_D.step()

            # ---------------------
            # Train Generator
            # ---------------------
            loss_G = criterion(D(fake_x), real_labels)

            opt_G.zero_grad()
            loss_G.backward()
            opt_G.step()

        if epoch % 100 == 0:
            print(
                f"Epoch {epoch} | "
                f"D loss: {loss_D.item():.4f} | "
                f"G loss: {loss_G.item():.4f}"
            )

    return G
