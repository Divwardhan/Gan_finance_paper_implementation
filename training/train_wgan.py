# training/train_wgan.py

import torch
from torch.utils.data import DataLoader, TensorDataset

from models.wgan import Generator, Critic, gradient_penalty


def train_wgan(
    real_returns,
    epochs=1000,
    batch_size=128,
    noise_dim=16,
    lr=1e-4,
    lambda_gp=10,
    n_critic=5,
    device="cpu"
):
    dataset = TensorDataset(
        torch.tensor(real_returns, dtype=torch.float32)
    )
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    G = Generator(noise_dim).to(device)
    C = Critic().to(device)

    opt_G = torch.optim.Adam(G.parameters(), lr=lr, betas=(0.5, 0.9))
    opt_C = torch.optim.Adam(C.parameters(), lr=lr, betas=(0.5, 0.9))

    for epoch in range(epochs):
        for i, (real_x,) in enumerate(loader):
            real_x = real_x.to(device)

            # ---------------------
            # Train Critic
            # ---------------------
            z = torch.randn(len(real_x), noise_dim).to(device)
            fake_x = G(z)

            gp = gradient_penalty(C, real_x, fake_x, device)

            loss_C = (
                -(C(real_x).mean() - C(fake_x).mean())
                + lambda_gp * gp
            )

            opt_C.zero_grad()
            loss_C.backward()
            opt_C.step()

            # ---------------------
            # Train Generator
            # ---------------------
            if i % n_critic == 0:
                z = torch.randn(len(real_x), noise_dim).to(device)
                fake_x = G(z)
                loss_G = -C(fake_x).mean()

                opt_G.zero_grad()
                loss_G.backward()
                opt_G.step()

        if epoch % 100 == 0:
            print(
                f"Epoch {epoch} | "
                f"Critic loss: {loss_C.item():.4f} | "
                f"Generator loss: {loss_G.item():.4f}"
            )

    return G
