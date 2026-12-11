"""The agent's brain: a small convolutional network."""

from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from torch import nn


class SnakeCNN(BaseFeaturesExtractor):
    def __init__(self, observation_space, features_dim=256):
        super().__init__(observation_space, features_dim)
        channels, size, _ = observation_space.shape
        self.net = nn.Sequential(
            nn.Conv2d(channels, 64, 3, padding=1), nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(),
            nn.Flatten(),
            nn.Linear(64 * size * size, features_dim), nn.ReLU(),
        )

    def forward(self, observations):
        return self.net(observations)


POLICY_KWARGS = dict(features_extractor_class=SnakeCNN, normalize_images=False, net_arch=[])
