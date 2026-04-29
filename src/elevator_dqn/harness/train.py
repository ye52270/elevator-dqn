"""DQN training CLI for the toy elevator environment."""

from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path

import numpy as np
import torch
import torch.optim as optim

from elevator_dqn.agents.dqn_agent import (
    DQNHyperparameters,
    QNetwork,
    ReplayBuffer,
    epsilon_by_step,
    optimize_dqn,
    resolve_device,
    select_action,
)
from elevator_dqn.envs.toy_elevator_env import ToyElevatorEnv
from elevator_dqn.harness.evaluate import evaluate_policy, summarize_results, write_results_csv


def make_env(args: argparse.Namespace) -> ToyElevatorEnv:
    """Create a ToyElevatorEnv from training CLI arguments."""

    return ToyElevatorEnv(
        num_floors=args.num_floors,
        capacity=args.capacity,
        passenger_spawn_prob=args.passenger_spawn_prob,
        max_steps=args.max_steps,
        destination_floor=args.destination_floor,
        seed=args.seed,
    )


def make_hyperparameters(args: argparse.Namespace) -> DQNHyperparameters:
    """Convert parsed CLI arguments into DQN hyperparameters."""

    return DQNHyperparameters(
        gamma=args.gamma,
        learning_rate=args.learning_rate,
        batch_size=args.batch_size,
        replay_buffer_size=args.replay_buffer_size,
        warmup_steps=args.warmup_steps,
        target_update_interval=args.target_update_interval,
        epsilon_start=args.epsilon_start,
        epsilon_final=args.epsilon_final,
        epsilon_decay_steps=args.epsilon_decay_steps,
        hidden_size=args.hidden_size,
    )


def write_train_metrics(path: Path, rows: list[dict[str, float | int]]) -> None:
    """Write per-episode training metrics to CSV."""

    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    fieldnames = list(rows[0].keys())  # Preserve insertion order from the row builder.
    with path.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def save_reward_plot(path: Path, rewards: list[float]) -> None:
    """Save a simple training reward curve if matplotlib is installed."""

    if not rewards:
        return
    try:
        import matplotlib.pyplot as plt
    except Exception as exc:  # pragma: no cover - optional plotting dependency.
        print(f"plot skipped: {exc}")
        return

    path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(8, 4))
    plt.plot(rewards, alpha=0.45, label="episode reward")
    if len(rewards) >= 20:
        window = 20  # Moving-average window for a smoother trend line.
        moving_average = np.convolve(rewards, np.ones(window) / window, mode="valid")
        plt.plot(range(window - 1, window - 1 + len(moving_average)), moving_average, label="MA(20)")
    plt.xlabel("episode")
    plt.ylabel("reward")
    plt.title("Toy Elevator DQN Training")
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close()


def train_dqn(args: argparse.Namespace) -> tuple[QNetwork, list[dict[str, float | int]]]:
    """Train a DQN policy and return the trained Q-network plus training metrics."""

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    params = make_hyperparameters(args)
    device = resolve_device(args.device)
    env = make_env(args)
    observation_dim = env.observation_space.shape[0]  # Number of state features.
    action_count = env.action_space.n  # Number of discrete elevator actions.

    q_network = QNetwork(observation_dim, action_count, params.hidden_size).to(device)
    target_network = QNetwork(observation_dim, action_count, params.hidden_size).to(device)
    target_network.load_state_dict(q_network.state_dict())
    optimizer = optim.Adam(q_network.parameters(), lr=params.learning_rate)
    replay_buffer = ReplayBuffer(params.replay_buffer_size)

    train_rows: list[dict[str, float | int]] = []
    rewards: list[float] = []
    global_step = 0  # Counts environment transitions across all episodes.
    last_loss: float | None = None

    print(f"[device] {device}")
    for episode in range(1, args.episodes + 1):
        episode_seed = args.seed + episode if args.seed is not None else None
        observation, info = env.reset(seed=episode_seed)
        episode_reward = 0.0

        while True:
            epsilon = epsilon_by_step(global_step, params)
            action = select_action(q_network, observation, epsilon, action_count, device)
            next_observation, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated

            replay_buffer.push(observation, action, reward, next_observation, done)
            observation = next_observation
            episode_reward += reward
            global_step += 1

            loss = optimize_dqn(q_network, target_network, replay_buffer, optimizer, params, device)
            if loss is not None:
                last_loss = loss

            if global_step % params.target_update_interval == 0:
                target_network.load_state_dict(q_network.state_dict())

            if done:
                break

        rewards.append(episode_reward)
        avg20_reward = float(np.mean(rewards[-20:]))  # Short trend metric for console logs.
        row = {
            "episode": episode,
            "reward": episode_reward,
            "avg20_reward": avg20_reward,
            "epsilon": epsilon,
            "loss": last_loss if last_loss is not None else 0.0,
            "served_passengers": int(info["served_passengers"]),
            "avg_wait_time": float(info["avg_wait_time"]),
            "max_wait_time": int(info["max_wait_time"]),
            "avg_travel_time": float(info["avg_travel_time"]),
            "movement_count": int(info["movement_count"]),
            "invalid_actions": int(info["invalid_actions"]),
            "empty_service_stops": int(info["empty_service_stops"]),
            "replay_buffer_size": len(replay_buffer),
            "global_step": global_step,
        }
        train_rows.append(row)

        if episode == 1 or episode % args.log_every == 0:
            print(
                f"ep {episode:4d}  reward={episode_reward:8.2f}  "
                f"avg20={avg20_reward:8.2f}  eps={epsilon:.3f}  "
                f"served={row['served_passengers']}  invalid={row['invalid_actions']}"
            )

    env.close()
    return q_network, train_rows


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for DQN training."""

    parser = argparse.ArgumentParser(description="Train DQN on ToyElevatorEnv.")
    parser.add_argument("--episodes", type=int, default=1_000)
    parser.add_argument("--eval-episodes", type=int, default=30)
    parser.add_argument("--num-floors", type=int, default=5)
    parser.add_argument("--capacity", type=int, default=4)
    parser.add_argument("--passenger-spawn-prob", type=float, default=0.08)
    parser.add_argument("--max-steps", type=int, default=200)
    parser.add_argument("--destination-floor", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--learning-rate", type=float, default=5e-4)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--replay-buffer-size", type=int, default=50_000)
    parser.add_argument("--warmup-steps", type=int, default=1_000)
    parser.add_argument("--target-update-interval", type=int, default=1_000)
    parser.add_argument("--epsilon-start", type=float, default=1.0)
    parser.add_argument("--epsilon-final", type=float, default=0.05)
    parser.add_argument("--epsilon-decay-steps", type=float, default=20_000.0)
    parser.add_argument("--hidden-size", type=int, default=128)
    parser.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    parser.add_argument("--log-every", type=int, default=25)
    parser.add_argument("--result-dir", type=Path, default=Path("results/toy_5f_1e_downpeak"))
    return parser.parse_args()


def main() -> None:
    """Run DQN training, save artifacts, and perform greedy evaluation."""

    args = parse_args()
    q_network, train_rows = train_dqn(args)

    model_path = args.result_dir / "dqn_model.pt"
    train_metrics_path = args.result_dir / "train_metrics.csv"
    reward_plot_path = args.result_dir / "train_rewards.png"
    eval_metrics_path = args.result_dir / "eval_metrics_dqn.csv"

    args.result_dir.mkdir(parents=True, exist_ok=True)
    torch.save(q_network.cpu().state_dict(), model_path)
    write_train_metrics(train_metrics_path, train_rows)
    save_reward_plot(reward_plot_path, [float(row["reward"]) for row in train_rows])

    eval_env_probe = make_env(args)
    eval_action_count = eval_env_probe.action_space.n  # Needed by the greedy policy closure.
    eval_env_probe.close()

    def greedy_policy(observation: np.ndarray, info: dict, env: ToyElevatorEnv) -> int:
        """Select the highest-Q action from the trained network."""

        del info, env
        device = torch.device("cpu")
        with torch.no_grad():
            obs_tensor = torch.tensor(observation, dtype=torch.float32, device=device).unsqueeze(0)
            q_values = q_network(obs_tensor)
            return int(q_values[:, :eval_action_count].argmax(dim=1).item())

    eval_results = evaluate_policy(
        env_factory=lambda: make_env(args),
        policy=greedy_policy,
        policy_name="dqn",
        episodes=args.eval_episodes,
        seed=args.seed + 100_000 if args.seed is not None else None,
    )
    write_results_csv(eval_metrics_path, eval_results)
    summary = summarize_results(eval_results)

    print(f"[saved] {model_path}")
    print(f"[saved] {train_metrics_path}")
    print(f"[saved] {reward_plot_path}")
    print(f"[saved] {eval_metrics_path}")
    print(
        "eval mean_reward={mean_reward:.2f}  mean_served={mean_served_passengers:.2f}  "
        "mean_wait={mean_avg_wait_time:.2f}  mean_invalid={mean_invalid_actions:.2f}".format(**summary)
    )


if __name__ == "__main__":
    main()
