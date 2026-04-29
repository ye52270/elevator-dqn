"""Environment factory helpers shared by training and evaluation CLIs."""

from __future__ import annotations

from argparse import Namespace

from elevator_dqn.envs.toy_elevator_env import ToyElevatorEnv


def make_toy_env(args: Namespace, render_mode: str | None = None) -> ToyElevatorEnv:
    """Create a ToyElevatorEnv from common CLI/config arguments."""

    return ToyElevatorEnv(
        num_floors=args.num_floors,
        capacity=args.capacity,
        passenger_spawn_prob=args.passenger_spawn_prob,
        max_steps=args.max_steps,
        destination_floor=args.destination_floor,
        render_mode=render_mode,
        seed=args.seed,
    )
