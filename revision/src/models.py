"""Single authoritative revision model definitions. No legacy imports."""
import torch
from torch import nn


class AE2D(nn.Module):
    def __init__(self, H, W, latent_dim=16, in_ch=2):
        super().__init__()
        if H % 8 or W % 8:
            raise ValueError('Spatial dimensions must be divisible by 8')
        self.H, self.W, self.h8, self.w8 = H, W, H // 8, W // 8
        self.latent_dim, self.in_ch = latent_dim, in_ch
        self.enc = nn.Sequential(
            nn.Conv2d(in_ch, 32, 3, stride=2, padding=1), nn.Tanh(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.Tanh(),
            nn.Conv2d(64, 128, 3, stride=2, padding=1), nn.Tanh())
        self.fc_enc = nn.Linear(128 * self.h8 * self.w8, latent_dim)
        self.fc_dec = nn.Linear(latent_dim, 128 * self.h8 * self.w8)
        self.dec = nn.Sequential(
            nn.ConvTranspose2d(128, 64, 4, stride=2, padding=1), nn.Tanh(),
            nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1), nn.Tanh(),
            nn.ConvTranspose2d(32, in_ch, 4, stride=2, padding=1))

    def encode(self, x):
        return self.fc_enc(self.enc(x).flatten(1))

    def decode(self, z):
        return self.dec(self.fc_dec(z).view(z.shape[0], 128, self.h8, self.w8))

    def forward(self, x):
        z = self.encode(x)
        return self.decode(z), z


class MLP(nn.Module):
    def __init__(self, d, hidden=128):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, hidden), nn.Tanh(),
                                 nn.Linear(hidden, hidden), nn.Tanh(), nn.Linear(hidden, d))

    def forward(self, z):
        return self.net(z)


class AE1D(nn.Module):
    def __init__(self, input_dim=256, latent_dim=8, hidden_dim=128):
        super().__init__()
        # Preserve original state_dict keys encoder.net.*, decoder.net.*.
        class Block(nn.Module):
            def __init__(self, a, b):
                super().__init__()
                self.net = nn.Sequential(nn.Linear(a, hidden_dim), nn.Tanh(),
                                         nn.Linear(hidden_dim, hidden_dim), nn.Tanh(), nn.Linear(hidden_dim, b))
            def forward(self, x):
                return self.net(x)
        self.encoder = Block(input_dim, latent_dim)
        self.decoder = Block(latent_dim, input_dim)

    def encode(self, x):
        return self.encoder(x)

    def decode(self, z):
        return self.decoder(z)

    def forward(self, x):
        z = self.encode(x)
        return self.decode(z), z


def rk4(z, f, dt):
    k1 = f(z)
    k2 = f(z + .5 * dt * k1)
    k3 = f(z + .5 * dt * k2)
    k4 = f(z + dt * k3)
    return z + dt / 6. * (k1 + 2 * k2 + 2 * k3 + k4)


def psi(z, f, dt, substeps=1):
    for _ in range(substeps):
        z = rk4(z, f, dt / substeps)
    return z


def activations(model):
    return {k: type(m).__name__ for k, m in model.named_modules()
            if isinstance(m, (nn.Tanh, nn.ReLU, nn.Sigmoid, nn.Dropout))}
