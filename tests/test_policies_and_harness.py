"""Baseline policy and evaluation harness smoke tests."""

import unittest

from elevator_dqn.baselines.nearest_call_policy import NearestCallPolicy
from elevator_dqn.baselines.random_policy import RandomPolicy
from elevator_dqn.envs.toy_elevator_env import MOVE_DOWN, MOVE_UP, STOP_AND_SERVICE, ToyElevatorEnv
from elevator_dqn.harness.evaluate import evaluate_policy


class PolicyAndHarnessTest(unittest.TestCase):
    """Verify that baseline policies and evaluation loops produce valid actions."""

    def test_random_policy_returns_valid_action(self) -> None:
        """RandomPolicy should sample an action accepted by the environment."""

        env = ToyElevatorEnv(passenger_spawn_prob=0.0)
        observation, info = env.reset()
        action = RandomPolicy(seed=1)(observation, info, env)

        self.assertTrue(env.action_space.contains(action))

    def test_nearest_policy_moves_toward_waiting_floor(self) -> None:
        """NearestCallPolicy should move toward the nearest waiting passenger."""

        env = ToyElevatorEnv(passenger_spawn_prob=0.0)
        observation, info = env.reset(
            options={"elevator_position": 1, "waiting_passengers": [0, 0, 1, 0, 0]}
        )
        action = NearestCallPolicy()(observation, info, env)

        self.assertEqual(action, MOVE_UP)

    def test_nearest_policy_moves_down_when_passenger_is_onboard(self) -> None:
        """NearestCallPolicy should prioritize delivering onboard passengers to floor 0."""

        env = ToyElevatorEnv(passenger_spawn_prob=0.0)
        observation, info = env.reset(options={"elevator_position": 3, "onboard_count": 1})
        action = NearestCallPolicy()(observation, info, env)

        self.assertEqual(action, MOVE_DOWN)

    def test_nearest_policy_services_destination_with_onboard_passenger(self) -> None:
        """NearestCallPolicy should open doors at floor 0 when passengers are onboard."""

        env = ToyElevatorEnv(passenger_spawn_prob=0.0)
        observation, info = env.reset(options={"elevator_position": 0, "onboard_count": 1})
        action = NearestCallPolicy()(observation, info, env)

        self.assertEqual(action, STOP_AND_SERVICE)

    def test_evaluate_policy_returns_episode_metrics(self) -> None:
        """evaluate_policy should return one EpisodeResult per requested episode."""

        results = evaluate_policy(
            env_factory=lambda: ToyElevatorEnv(passenger_spawn_prob=0.0, max_steps=3),
            policy=NearestCallPolicy(),
            policy_name=NearestCallPolicy.name,
            episodes=2,
            seed=42,
        )

        self.assertEqual(len(results), 2)
        self.assertEqual(results[0].policy, NearestCallPolicy.name)


if __name__ == "__main__":
    unittest.main()
