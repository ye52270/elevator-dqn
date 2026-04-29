"""Nearest-call rule baseline for the toy elevator environment."""

from __future__ import annotations

import numpy as np

from elevator_dqn.envs.toy_elevator_env import MOVE_DOWN, MOVE_UP, STOP_AND_SERVICE


class NearestCallPolicy:
    """Simple rule-based policy that serves onboard passengers first, then nearest calls."""

    name = "nearest_call"

    def __call__(self, observation: np.ndarray, info: dict, env) -> int:
        """Choose an elevator action from the current observation and debug info.

        The toy task sends every passenger to floor 0, so onboard passengers are
        best served by moving down until the destination floor is reached.
        """

        del observation
        current_floor = int(info["elevator_position"])  # Current discrete elevator floor.
        destination_floor = env.destination_floor  # In Phase 1 this is always floor 0.
        onboard_count = int(info["onboard_passenger_count"])  # Passengers currently inside.

        if onboard_count > 0:
            if current_floor == destination_floor:
                return STOP_AND_SERVICE
            return MOVE_DOWN

        if current_floor != destination_floor and env.waiting_passengers[current_floor] > 0:
            return STOP_AND_SERVICE

        waiting_floors = np.flatnonzero(env.waiting_passengers)  # Floors with one waiting passenger.
        waiting_floors = waiting_floors[waiting_floors != destination_floor]
        if len(waiting_floors) == 0:
            return STOP_AND_SERVICE

        nearest_floor = int(min(waiting_floors, key=lambda floor: abs(int(floor) - current_floor)))
        if nearest_floor > current_floor:
            return MOVE_UP
        if nearest_floor < current_floor:
            return MOVE_DOWN
        return STOP_AND_SERVICE
