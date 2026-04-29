"""Evaluation utilities and CLI for elevator policies."""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import torch

from elevator_dqn.agents.dqn_agent import QNetwork
from elevator_dqn.baselines.nearest_call_policy import NearestCallPolicy
from elevator_dqn.baselines.random_policy import RandomPolicy
from elevator_dqn.envs.toy_elevator_env import ToyElevatorEnv


PolicyFn = Callable[[np.ndarray, dict, ToyElevatorEnv], int]
"""Callable policy signature used by all evaluation routines."""


@dataclass
class EpisodeResult:
    """Metrics collected from one completed evaluation episode."""

    episode: int
    policy: str
    reward: float
    served_passengers: int
    avg_wait_time: float
    max_wait_time: int
    avg_travel_time: float
    movement_count: int
    invalid_actions: int
    empty_service_stops: int


def make_env(args: argparse.Namespace, render_mode: str | None = None) -> ToyElevatorEnv:
    """Create a ToyElevatorEnv from CLI arguments."""

    return ToyElevatorEnv(
        num_floors=args.num_floors,
        capacity=args.capacity,
        passenger_spawn_prob=args.passenger_spawn_prob,
        max_steps=args.max_steps,
        destination_floor=args.destination_floor,
        render_mode=render_mode,
        seed=args.seed,
    )


def run_episode(
    env: ToyElevatorEnv,
    policy: PolicyFn,
    episode: int,
    policy_name: str,
    seed: int | None,
    render_replay: bool = False,
) -> EpisodeResult:
    """Run one episode and return the final operating metrics."""

    observation, info = env.reset(seed=seed)
    total_reward = 0.0  # Sum of rewards observed in this episode.

    while True:
        action = policy(observation, info, env)
        observation, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        if render_replay:
            print(env.render_text())
            print()
        if terminated or truncated:
            break

    return EpisodeResult(
        episode=episode,
        policy=policy_name,
        reward=total_reward,
        served_passengers=int(info["served_passengers"]),
        avg_wait_time=float(info["avg_wait_time"]),
        max_wait_time=int(info["max_wait_time"]),
        avg_travel_time=float(info["avg_travel_time"]),
        movement_count=int(info["movement_count"]),
        invalid_actions=int(info["invalid_actions"]),
        empty_service_stops=int(info["empty_service_stops"]),
    )


def evaluate_policy(
    env_factory: Callable[[], ToyElevatorEnv],
    policy: PolicyFn,
    policy_name: str,
    episodes: int,
    seed: int | None,
    render_replay: bool = False,
) -> list[EpisodeResult]:
    """Evaluate a policy across multiple seeded episodes."""

    results: list[EpisodeResult] = []
    for episode in range(1, episodes + 1):
        env = env_factory()
        episode_seed = seed + episode if seed is not None else None  # Avoid repeating the same episode.
        result = run_episode(env, policy, episode, policy_name, episode_seed, render_replay)
        results.append(result)
        env.close()
    return results


def summarize_results(results: list[EpisodeResult]) -> dict[str, float]:
    """Aggregate episode-level results into mean metrics."""

    if not results:
        return {}
    return {
        "episodes": float(len(results)),
        "mean_reward": float(np.mean([row.reward for row in results])),
        "mean_served_passengers": float(np.mean([row.served_passengers for row in results])),
        "mean_avg_wait_time": float(np.mean([row.avg_wait_time for row in results])),
        "mean_invalid_actions": float(np.mean([row.invalid_actions for row in results])),
    }


def write_results_csv(path: Path, results: list[EpisodeResult]) -> None:
    """Write episode-level evaluation results to CSV."""

    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(EpisodeResult.__dataclass_fields__.keys())  # Stable CSV column order.
    with path.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=fieldnames)
        writer.writeheader()
        for row in results:
            writer.writerow(row.__dict__)


def load_dqn_policy(model_path: Path, env: ToyElevatorEnv, hidden_size: int) -> PolicyFn:
    """Load a trained DQN model and return a greedy policy callable."""

    device = torch.device("cpu")  # Evaluation stays on CPU for portability.
    q_network = QNetwork(
        env.observation_space.shape[0],
        env.action_space.n,
        hidden_size=hidden_size,
    ).to(device)
    q_network.load_state_dict(torch.load(model_path, map_location=device))
    q_network.eval()

    def policy(observation: np.ndarray, info: dict, env: ToyElevatorEnv) -> int:
        """Select the greedy DQN action for one observation."""

        del info, env
        with torch.no_grad():
            obs_tensor = torch.tensor(observation, dtype=torch.float32, device=device).unsqueeze(0)
            return int(q_network(obs_tensor).argmax(dim=1).item())

    return policy


def build_policy(args: argparse.Namespace, env: ToyElevatorEnv) -> tuple[str, PolicyFn]:
    """Create the requested policy implementation from CLI arguments."""

    if args.policy == "random":
        return RandomPolicy.name, RandomPolicy(seed=args.seed)
    if args.policy == "nearest":
        return NearestCallPolicy.name, NearestCallPolicy()
    if args.policy == "dqn":
        if args.model_path is None:
            raise ValueError("--model-path is required when --policy dqn")
        return "dqn", load_dqn_policy(Path(args.model_path), env, args.hidden_size)
    raise ValueError(f"Unsupported policy: {args.policy}")


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for policy evaluation."""

    parser = argparse.ArgumentParser(description="Evaluate elevator policies.")
    parser.add_argument("--policy", choices=["random", "nearest", "dqn"], default="nearest")
    parser.add_argument("--episodes", type=int, default=30)
    parser.add_argument("--num-floors", type=int, default=5)
    parser.add_argument("--capacity", type=int, default=4)
    parser.add_argument("--passenger-spawn-prob", type=float, default=0.08)
    parser.add_argument("--max-steps", type=int, default=200)
    parser.add_argument("--destination-floor", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--hidden-size", type=int, default=128)
    parser.add_argument("--model-path", type=str, default=None)
    parser.add_argument("--output", type=Path, default=Path("results/eval_metrics.csv"))
    parser.add_argument("--render-replay", action="store_true")
    return parser.parse_args()


def main() -> None:
    """Run the evaluation CLI."""

    args = parse_args()
    probe_env = make_env(args)
    policy_name, policy = build_policy(args, probe_env)
    probe_env.close()

    results = evaluate_policy(
        env_factory=lambda: make_env(args, render_mode="ansi" if args.render_replay else None),
        policy=policy,
        policy_name=policy_name,
        episodes=args.episodes,
        seed=args.seed,
        render_replay=args.render_replay,
    )
    write_results_csv(args.output, results)
    summary = summarize_results(results)
    print(f"[policy] {policy_name}")
    print(f"[saved] {args.output}")
    print(
        "mean_reward={mean_reward:.2f}  mean_served={mean_served_passengers:.2f}  "
        "mean_wait={mean_avg_wait_time:.2f}  mean_invalid={mean_invalid_actions:.2f}".format(**summary)
    )


if __name__ == "__main__":
    main()
