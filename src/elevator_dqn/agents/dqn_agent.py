"""Small DQN building blocks for the toy elevator environment."""

from __future__ import annotations

import math
import random
from collections import deque, namedtuple
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn


Transition = namedtuple("Transition", ("state", "action", "reward", "next_state", "done"))
"""Single replay-buffer item used by DQN updates."""


@dataclass(frozen=True)
class DQNHyperparameters:
    """Hyperparameters that control the DQN learning loop."""

    gamma: float = 0.99
    learning_rate: float = 5e-4
    batch_size: int = 32
    replay_buffer_size: int = 50_000
    warmup_steps: int = 1_000
    target_update_interval: int = 1_000
    epsilon_start: float = 1.0
    epsilon_final: float = 0.05
    epsilon_decay_steps: float = 20_000.0
    hidden_size: int = 128


class QNetwork(nn.Module):
    """Feed-forward neural network that estimates Q-values for each action."""

    def __init__(self, observation_dim: int, action_count: int, hidden_size: int = 128) -> None:
        """Create a two-hidden-layer Q-network.

        Args:
            observation_dim: Number of scalar values in one environment observation.
            action_count: Number of discrete actions the environment supports.
            hidden_size: Width of each hidden layer.
        """

        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(observation_dim, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, action_count),
        )

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        """Return Q-values for a batch of observations."""

        return self.net(observations)


class ReplayBuffer:
    """Fixed-size replay buffer for off-policy DQN training."""

    def __init__(self, capacity: int) -> None:
        """Create an empty replay buffer.

        Args:
            capacity: Maximum number of transitions retained before old ones are dropped.
        """

        self.buffer = deque(maxlen=capacity)  # Old transitions are automatically evicted.

    def push(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
    ) -> None:
        """Store one transition in the replay buffer."""

        self.buffer.append(Transition(state, action, reward, next_state, done))

    def sample(self, batch_size: int, device: torch.device) -> tuple[torch.Tensor, ...]:
        """Sample a random mini-batch and convert it to tensors.

        Args:
            batch_size: Number of transitions to sample.
            device: Torch device where the tensors should be placed.

        Returns:
            Tuple of state, action, reward, next_state, done tensors.
        """

        batch = random.sample(self.buffer, batch_size)
        transitions = Transition(*zip(*batch))  # Transpose list[Transition] into fields.
        states = torch.tensor(np.array(transitions.state), dtype=torch.float32, device=device)
        actions = torch.tensor(transitions.action, dtype=torch.long, device=device).unsqueeze(1)
        rewards = torch.tensor(transitions.reward, dtype=torch.float32, device=device).unsqueeze(1)
        next_states = torch.tensor(np.array(transitions.next_state), dtype=torch.float32, device=device)
        dones = torch.tensor(transitions.done, dtype=torch.float32, device=device).unsqueeze(1)
        return states, actions, rewards, next_states, dones

    def __len__(self) -> int:
        """Return the number of transitions currently stored."""

        return len(self.buffer)


def epsilon_by_step(step: int, params: DQNHyperparameters) -> float:
    """Compute exponentially decayed epsilon for epsilon-greedy exploration."""

    decay = math.exp(-float(step) / params.epsilon_decay_steps)  # Smooth exploration decay.
    return params.epsilon_final + (params.epsilon_start - params.epsilon_final) * decay


def select_action(
    q_network: QNetwork,
    observation: np.ndarray,
    epsilon: float,
    action_count: int,
    device: torch.device,
) -> int:
    """Select an action using epsilon-greedy exploration."""

    if random.random() < epsilon:
        return random.randrange(action_count)
    with torch.no_grad():
        obs_tensor = torch.tensor(observation, dtype=torch.float32, device=device).unsqueeze(0)
        return int(q_network(obs_tensor).argmax(dim=1).item())


def optimize_dqn(
    q_network: QNetwork,
    target_network: QNetwork,
    replay_buffer: ReplayBuffer,
    optimizer: torch.optim.Optimizer,
    params: DQNHyperparameters,
    device: torch.device,
) -> float | None:
    """Run one DQN optimization step when enough transitions are available.

    Returns:
        The scalar loss value, or None when the replay buffer is still warming up.
    """

    if len(replay_buffer) < max(params.batch_size, params.warmup_steps):
        return None

    states, actions, rewards, next_states, dones = replay_buffer.sample(params.batch_size, device)
    predicted_q = q_network(states).gather(1, actions)  # Q(s, a) for chosen actions.
    with torch.no_grad():
        next_q = target_network(next_states).max(dim=1, keepdim=True)[0]  # max_a' Q_target(s', a').
        target_q = rewards + params.gamma * next_q * (1.0 - dones)

    loss = nn.functional.smooth_l1_loss(predicted_q, target_q)
    optimizer.zero_grad()
    loss.backward()
    nn.utils.clip_grad_norm_(q_network.parameters(), 10.0)
    optimizer.step()
    return float(loss.item())


def resolve_device(requested_device: str) -> torch.device:
    """Resolve a user-facing device option into a concrete torch device."""

    if requested_device == "auto":
        if torch.backends.mps.is_available():
            return torch.device("mps")
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
    return torch.device(requested_device)
