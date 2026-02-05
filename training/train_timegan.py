# training/train_timegan.py

import torch
import torch.nn as nn


# --------------------------------------------------
# Phase 1: Autoencoder (Embedder + Recovery)
# --------------------------------------------------
def train_autoencoder(E, R, dataloader, epochs, device):
    optimizer = torch.optim.Adam(
        list(E.parameters()) + list(R.parameters()), lr=1e-3
    )
    mse = nn.MSELoss()

    E.train()
    R.train()

    for epoch in range(epochs):
        for (x,) in dataloader:
            x = x.to(device)

            h = E(x)
            x_tilde = R(h)

            loss = mse(x_tilde, x)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        if epoch % 50 == 0:
            print(f"[AE] Epoch {epoch} | Loss: {loss.item():.4f}")


# --------------------------------------------------
# Phase 2: Supervisor (Temporal consistency)
# --------------------------------------------------
def train_supervisor(E, S, dataloader, epochs, device):
    optimizer = torch.optim.Adam(S.parameters(), lr=1e-3)
    mse = nn.MSELoss()

    E.eval()      # freeze embedder
    S.train()

    for epoch in range(epochs):
        for (x,) in dataloader:
            x = x.to(device)

            with torch.no_grad():
                h = E(x)

            h_sup = S(h[:, :-1, :])
            loss = mse(h[:, 1:, :], h_sup)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        if epoch % 50 == 0:
            print(f"[SUP] Epoch {epoch} | Loss: {loss.item():.4f}")


# --------------------------------------------------
# Phase 3: Adversarial Training (TimeGAN)
# --------------------------------------------------
def train_timegan(
    E, R, G, S, D,
    dataloader,
    epochs,
    seq_len,
    noise_dim,
    device,
    gen_steps=2
):
    opt_GS = torch.optim.Adam(
        list(G.parameters()) + list(S.parameters()), lr=1e-4
    )
    opt_D = torch.optim.Adam(D.parameters(), lr=1e-4)

    bce = nn.BCELoss()

    E.eval()   # frozen
    R.eval()   # frozen
    G.train()
    S.train()
    D.train()

    for epoch in range(epochs):
        for (x,) in dataloader:
            x = x.to(device)
            batch_size = x.size(0)

            # ---------------------
            # Train Discriminator
            # ---------------------
            with torch.no_grad():
                h_real = E(x)

            z = torch.distributions.StudentT(df=3).sample(
                (batch_size, seq_len, noise_dim)
            ).to(device)

            h_fake = S(G(z))

            y_real = torch.ones_like(D(h_real))
            y_fake = torch.zeros_like(D(h_fake))

            loss_D = (
                bce(D(h_real), y_real) +
                bce(D(h_fake.detach()), y_fake)
            )

            opt_D.zero_grad()
            loss_D.backward()
            opt_D.step()

            # ---------------------
            # Train Generator + Supervisor
            # ---------------------
            for _ in range(gen_steps):
                z = torch.distributions.StudentT(df=3).sample(
                    (batch_size, seq_len, noise_dim)
                ).to(device)

                h_fake = S(G(z))
                loss_G = bce(D(h_fake), y_real)

                opt_GS.zero_grad()
                loss_G.backward()
                opt_GS.step()

        if epoch % 50 == 0:
            print(
                f"[GAN] Epoch {epoch} | "
                f"D loss: {loss_D.item():.4f} | "
                f"G loss: {loss_G.item():.4f}"
            )
