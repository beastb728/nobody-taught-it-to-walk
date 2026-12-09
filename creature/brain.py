"""The brain. A memory reads the last 0.64 s and guesses what is wrong with the body; the actor uses that guess."""
import torch
import torch.nn as nn
from .env import EST, GOALD, HIST, NU, PRIV, PROP, SCAN

NOW, LATENT = PROP + GOALD + SCAN, 16


def mlp(*s):
    out = []
    for a, b in zip(s[:-1], s[1:]):
        out += [nn.Linear(a, b), nn.ELU()]
    return nn.Sequential(*out)


class Brain(nn.Module):
    def __init__(self):
        super().__init__()
        self.memory = mlp(HIST * PROP, 256, 128)
        self.guess = nn.Linear(128, EST)
        self.latent = nn.Linear(128, LATENT)
        self.actor = mlp(NOW + EST + LATENT, 256, 128)
        self.motor = nn.Linear(128, NU)
        self.critic = nn.Sequential(mlp(NOW + PRIV, 256, 128), nn.Linear(128, 1))
        self.logstd = nn.Parameter(torch.full((NU,), -0.5))
        nn.init.orthogonal_(self.motor.weight, .01)
        nn.init.zeros_(self.motor.bias)

    def forward(self, now, hist):
        m = self.memory(hist)
        g = self.guess(m)
        seen = torch.cat([g[:, :4].sigmoid(), g[:, 4:]], 1).detach()     # learned from the truth, not from reward
        a = self.actor(torch.cat([now, seen, torch.tanh(self.latent(m))], 1))
        return self.motor(a), g, (m, a, seen)

    def value(self, now, priv):
        return self.critic(torch.cat([now, priv], 1))[:, 0]

    def dist(self, mu):
        return torch.distributions.Normal(mu, self.logstd.clamp(-2.5, 0).exp())
