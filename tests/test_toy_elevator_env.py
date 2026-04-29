"""ToyElevatorEnv의 MDP 전이를 검증하는 단위 테스트."""

import unittest

import numpy as np

from elevator_dqn.envs.toy_elevator_env import (
    MOVE_DOWN,
    MOVE_UP,
    STOP_AND_SERVICE,
    ToyElevatorEnv,
)


class ToyElevatorEnvTest(unittest.TestCase):
    """Phase 1 toy MDP의 state, action, reward 규칙을 검증한다."""

    def test_reset_returns_seven_dimensional_observation(self) -> None:
        """reset은 명세의 7차원 정규화 observation을 반환해야 한다."""

        env = ToyElevatorEnv(passenger_spawn_prob=0.0)
        obs, info = env.reset()

        self.assertEqual(obs.shape, (7,))
        self.assertEqual(obs.dtype, np.float32)
        self.assertTrue(env.observation_space.contains(obs))
        self.assertEqual(info["elevator_position"], 0)
        self.assertEqual(info["waiting_passenger_count"], 0)

    def test_invalid_move_down_at_ground_floor_is_recorded(self) -> None:
        """0층에서 아래로 이동하면 위치는 유지되고 invalid action이 기록된다."""

        env = ToyElevatorEnv(passenger_spawn_prob=0.0)
        env.reset()

        obs, reward, terminated, truncated, info = env.step(MOVE_DOWN)

        self.assertTrue(env.observation_space.contains(obs))
        self.assertEqual(reward, -0.0)
        self.assertFalse(terminated)
        self.assertFalse(truncated)
        self.assertEqual(info["elevator_position"], 0)
        self.assertTrue(info["last_invalid"])
        self.assertEqual(info["invalid_actions"], 1)

    def test_invalid_move_up_at_top_floor_is_recorded(self) -> None:
        """최상층에서 위로 이동하면 위치는 유지되고 invalid action이 기록된다."""

        env = ToyElevatorEnv(passenger_spawn_prob=0.0)
        env.reset(options={"elevator_position": 4})

        _, _, _, _, info = env.step(MOVE_UP)

        self.assertEqual(info["elevator_position"], 4)
        self.assertTrue(info["last_invalid"])
        self.assertEqual(info["invalid_actions"], 1)

    def test_stop_and_service_boards_one_waiting_passenger_above_ground(self) -> None:
        """1층 이상에서 stop_and_service를 하면 현재 층의 대기 승객 1명을 태운다."""

        env = ToyElevatorEnv(passenger_spawn_prob=0.0, capacity=4)
        env.reset(options={"elevator_position": 2, "waiting_passengers": [0, 0, 5, 0, 0]})

        _, reward, _, _, info = env.step(STOP_AND_SERVICE)

        self.assertEqual(info["last_boarded"], 1)
        self.assertEqual(info["onboard_passenger_count"], 1)
        self.assertEqual(info["waiting_passenger_count"], 0)
        self.assertEqual(reward, -1.0)

    def test_stop_and_service_delivers_passengers_at_ground(self) -> None:
        """0층에서 stop_and_service를 하면 탑승객이 모두 하차한다."""

        env = ToyElevatorEnv(passenger_spawn_prob=0.0, capacity=4)
        env.reset(
            options={
                "elevator_position": 0,
                "onboard_count": 3,
                "onboard_wait_time": 2,
                "onboard_travel_time": 4,
            }
        )

        _, reward, _, _, info = env.step(STOP_AND_SERVICE)

        self.assertEqual(info["last_delivered"], 3)
        self.assertEqual(info["served_passengers"], 3)
        self.assertEqual(info["onboard_passenger_count"], 0)
        self.assertEqual(info["avg_wait_time"], 3.0)
        self.assertEqual(info["avg_travel_time"], 5.0)
        self.assertEqual(reward, -0.0)

    def test_reward_is_negative_waiting_plus_onboard_count(self) -> None:
        """reward는 대기 승객 수와 탑승 승객 수의 음수 합이어야 한다."""

        env = ToyElevatorEnv(passenger_spawn_prob=0.0)
        env.reset(
            options={
                "elevator_position": 1,
                "waiting_passengers": [0, 2, 1, 0, 0],
                "onboard_count": 1,
            }
        )

        _, reward, _, _, info = env.step(MOVE_UP)

        self.assertEqual(info["waiting_passenger_count"], 2)
        self.assertEqual(info["onboard_passenger_count"], 1)
        self.assertEqual(reward, -3.0)

    def test_new_passengers_are_spawned_after_reward_calculation(self) -> None:
        """이번 step에 새로 생긴 승객은 다음 step의 reward부터 반영된다."""

        env = ToyElevatorEnv(passenger_spawn_prob=1.0)
        env.reset()

        _, reward, _, _, info = env.step(STOP_AND_SERVICE)

        self.assertEqual(reward, -0.0)
        self.assertEqual(info["waiting_passenger_count"], 4)

    def test_constructor_seed_is_used_only_for_first_reset(self) -> None:
        """생성자 seed는 첫 reset만 고정하고 이후 reset은 RNG를 반복 초기화하지 않는다."""

        env = ToyElevatorEnv(passenger_spawn_prob=0.5, seed=7)

        env.reset()
        env.step(STOP_AND_SERVICE)
        first_waiting = env.waiting_passengers.copy()

        env.reset()
        env.step(STOP_AND_SERVICE)
        second_waiting = env.waiting_passengers.copy()

        seeded_env = ToyElevatorEnv(passenger_spawn_prob=0.5, seed=7)
        seeded_env.reset()
        seeded_env.step(STOP_AND_SERVICE)

        self.assertTrue(np.array_equal(first_waiting, seeded_env.waiting_passengers))
        self.assertFalse(np.array_equal(first_waiting, second_waiting))

    def test_episode_truncates_at_max_steps(self) -> None:
        """max_steps에 도달하면 truncated가 True가 되어야 한다."""

        env = ToyElevatorEnv(passenger_spawn_prob=0.0, max_steps=2)
        env.reset()

        _, _, _, truncated_1, _ = env.step(STOP_AND_SERVICE)
        _, _, _, truncated_2, _ = env.step(STOP_AND_SERVICE)

        self.assertFalse(truncated_1)
        self.assertTrue(truncated_2)

    def test_render_text_contains_floor_and_action_state(self) -> None:
        """render_text는 episode replay에 필요한 핵심 상태를 포함해야 한다."""

        env = ToyElevatorEnv(passenger_spawn_prob=0.0, render_mode="ansi")
        env.reset(options={"elevator_position": 1, "waiting_passengers": [0, 1, 0, 0, 0]})
        env.step(STOP_AND_SERVICE)

        text = env.render()

        self.assertIsInstance(text, str)
        self.assertIn("action=stop_and_service", text)
        self.assertIn("1F", text)
        self.assertIn("E(occ=1", text)


if __name__ == "__main__":
    unittest.main()
