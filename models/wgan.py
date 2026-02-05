# models/wgan.py

import torch
import torch.nn as nn

class Generator(nn.Module):
    def __init__(self, noise_dim=16, hidden_dim=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(noise_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, z):
        return self.net(z)


class Critic(nn.Module):
    def __init__(self, hidden_dim=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(1, hidden_dim),
            nn.LeakyReLU(0.2),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LeakyReLU(0.2),
            nn.Linear(hidden_dim, 1)   # no sigmoid
        )

    def forward(self, x):
        return self.net(x)


def gradient_penalty(critic, real, fake, device):
    alpha = torch.rand(len(real), 1).to(device)
    interpolates = alpha * real + (1 - alpha) * fake
    interpolates.requires_grad_(True)

    critic_scores = critic(interpolates)

    grads = torch.autograd.grad(
        outputs=critic_scores,
        inputs=interpolates,
        grad_outputs=torch.ones_like(critic_scores),
        create_graph=True,
        retain_graph=True
    )[0]

    grad_norm = grads.norm(2, dim=1)
    return ((grad_norm - 1) ** 2).mean()
