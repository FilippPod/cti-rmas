import torch
from torch import nn
import torch.nn.functional as F


class InnerRecursiveLink(nn.Module):
    """
    R_in(h) = h + W2(GELU(W1(h)))
    It maps the hidden state of the last layer to its input embedding space.
    """

    def __init__(self, hidden_size: int):
        super().__init__()

        self.fc1 = nn.Linear(hidden_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        residual = hidden_states
        transformed = self.fc2(F.gelu(self.fc1(hidden_states)))
        return residual + transformed


class OuterRecursiveLink(nn.Module):
    """
    R_out(h) = W3(h) + W2(GELU(W1(h)))

    Maps the source agent's latent thoughts to the target agent's input embedding space.
    It also works when the agents have different hidden sizes.
    """

    def __init__(
        self,
        source_hidden_size: int,
        target_hidden_size: int,
        bottleneck_size: int | None = None,
    ):
        super().__init__()

        if bottleneck_size is None:
            bottleneck_size = max(source_hidden_size, target_hidden_size)

        self.fc1 = nn.Linear(source_hidden_size, bottleneck_size)
        self.fc2 = nn.Linear(bottleneck_size, target_hidden_size)
        self.residual_projection = nn.Linear(
            source_hidden_size,
            target_hidden_size,
        )

    def forward(self, source_latent_states: torch.Tensor) -> torch.Tensor:
        residual = self.residual_projection(source_latent_states)
        transformed = self.fc2(F.gelu(self.fc1(source_latent_states)))
        return residual + transformed