"""Phase 1 toy elevator MDP environment.

이 모듈은 Yuan et al. 2008의 단일 엘리베이터 toy 설정을 기반으로 한
Gymnasium 스타일 환경을 제공한다. DQN을 붙이기 전에 state, action,
reward 전이가 명확하게 동작하는지 검증하기 위한 가장 작은 시뮬레이터다.

FrozenLake가 Gymnasium에 이미 들어 있는 미니 환경이라면, 이 파일은
프로젝트에서 직접 만든 "미니 엘리베이터 환경"이다. 나중에 DQN 학습 코드는
이 환경을 import한 뒤 `reset()`과 `step(action)`을 호출해서
`s, a, r, s'` transition을 수집한다.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces


MOVE_DOWN = 0
"""엘리베이터가 한 층 아래로 이동하는 action 번호."""

STOP_AND_SERVICE = 1
"""현재 층에서 멈춰 문을 열고 승객을 태우거나 내리는 action 번호."""

MOVE_UP = 2
"""엘리베이터가 한 층 위로 이동하는 action 번호."""

ACTION_NAMES = {
    MOVE_DOWN: "move_down",
    STOP_AND_SERVICE: "stop_and_service",
    MOVE_UP: "move_up",
}
"""action 번호를 사람이 읽기 쉬운 이름으로 바꾸기 위한 매핑."""


@dataclass
class ToyElevatorMetrics:
    """Toy elevator episode의 운영 지표를 누적한다.

    DQN 학습 reward만으로는 정책의 품질을 설명하기 어렵기 때문에,
    평균 대기 시간, 처리 승객 수, invalid action 수 같은 운영 지표를
    환경 단계에서 함께 기록한다.

    얼마나 잘 운행했는지
    얼마나 비효율적으로 움직였는지
    승객을 얼마나 처리했는지
    대기시간이 얼마나 됐는지 등을 계속 기록하는 클래스

    """

    episode_reward: float = 0.0  # 한 episode 동안 누적된 reward 합계.
    served_passengers: int = 0  # 0층 목적지까지 실제로 하차 완료한 승객 수.
    movement_count: int = 0  # 엘리베이터가 위/아래로 실제 이동한 횟수.
    invalid_actions: int = 0  # 0층에서 하강 등 불가능한 action을 선택한 횟수.
    empty_service_stops: int = 0  # 멈췄지만 승하차가 전혀 없었던 횟수.
    total_wait_time: float = 0.0  # 하차 완료 승객들이 탑승 전까지 기다린 시간 합계.
    max_wait_time: int = 0  # 관측된 개별 승객의 최대 대기 시간.
    total_travel_time: float = 0.0  # 하차 완료 승객들이 탑승 후 이동한 시간 합계.
    delivered_travel_times: list[int] = field(default_factory=list)  # 승객별 탑승 후 이동 시간 기록.

    def to_info(self) -> dict[str, float | int]:
        """현재까지 누적된 metric을 Gymnasium info dict에 넣기 좋게 변환한다.

        Returns:
            episode 진행 중 누적된 운영 지표와 평균값을 담은 딕셔너리.
        """

        avg_wait_time = (
            self.total_wait_time / self.served_passengers
            if self.served_passengers > 0
            else 0.0
        )
        avg_travel_time = (
            self.total_travel_time / self.served_passengers
            if self.served_passengers > 0
            else 0.0
        )
        return {
            "episode_reward": self.episode_reward,
            "served_passengers": self.served_passengers,
            "movement_count": self.movement_count,
            "invalid_actions": self.invalid_actions,
            "empty_service_stops": self.empty_service_stops,
            "avg_wait_time": avg_wait_time,
            "max_wait_time": self.max_wait_time,
            "avg_travel_time": avg_travel_time,
        }


class ToyElevatorEnv(gym.Env):
    """5층 단일 엘리베이터 toy MDP 환경.

    이 환경은 Phase 1의 명세인 5층, 엘리베이터 1대, 정원 4명,
    층별 최대 대기 승객 1명, 목적지 0층 down-peak 시나리오를 구현한다.
    DQN 학습 전 단계에서
    MDP 전이와 reward를 검증하기 위한 기준 환경이다.
    """

    metadata = {"render_modes": ["ansi"], "render_fps": 4}

    def __init__(
        self,
        num_floors: int = 5,
        capacity: int = 4,
        passenger_spawn_prob: float = 0.08,
        max_steps: int = 200,
        destination_floor: int = 0,
        render_mode: str | None = None,
        seed: int | None = None,
    ) -> None:
        """Toy elevator 환경을 초기화한다.

        Args:
            - num_floors: 건물 층 수. Phase 1 기본값은 5다.
            - capacity: 엘리베이터 최대 탑승 인원. Phase 1 기본값은 4다.
            - passenger_spawn_prob: 각 step마다 1층부터 최상층에 승객이 새로 생길 확률이다.
            - max_steps: episode를 종료할 최대 step 수다.
            - destination_floor: 모든 승객의 목적지 층이다. Phase 1에서는 down-peak toy 설정을 위해 0층으로 고정한다.
            - render_mode: Gymnasium 렌더링 모드다. 현재는 `ansi`만 지원한다.
            - seed: 환경 난수 시드다.
        """

        if num_floors < 2:
            raise ValueError("num_floors는 최소 2 이상이어야 한다.")
        if not 0 <= destination_floor < num_floors:
            raise ValueError("destination_floor는 유효한 층 번호여야 한다.")
        if capacity < 1:
            raise ValueError("capacity는 최소 1 이상이어야 한다.")
        if not 0.0 <= passenger_spawn_prob <= 1.0:
            raise ValueError("passenger_spawn_prob는 0과 1 사이여야 한다.")
        if render_mode is not None and render_mode not in self.metadata["render_modes"]:
            raise ValueError("render_mode는 None 또는 'ansi'만 지원한다.")

        self.num_floors = num_floors
        self.capacity = capacity
        self.passenger_spawn_prob = passenger_spawn_prob
        self.max_steps = max_steps
        self.destination_floor = destination_floor
        self.render_mode = render_mode
        self.seed_value = seed
        self._has_reset = False

        self.action_space = spaces.Discrete(3)
        self.observation_space = spaces.Box(
            # observation 각 칸의 최소값이다.
            # 5층 기본 환경 예: [call1=0, call2=0, call3=0, call4=0, position=0, velocity=-1, occupancy=0]
            low=np.array([0.0] * (num_floors - 1) + [0.0, -1.0, 0.0], dtype=np.float32),

            # observation 각 칸의 최대값이다.
            # 5층 기본 환경 예: [call1=1, call2=1, call3=1, call4=1, position=1, velocity=1, occupancy=1]
            high=np.array([1.0] * (num_floors - 1) + [1.0, 1.0, 1.0], dtype=np.float32),
            dtype=np.float32,
        )

        self.current_step = 0  # 현재 episode에서 몇 step이 진행됐는지 기록.
        self.elevator_position = 0  # 현재 엘리베이터 층 위치. 기본 시작은 0층.
        self.elevator_velocity = 0  # 현재 이동 방향. -1=하강, 0=정지, 1=상승.
        self.waiting_passengers = np.zeros(self.num_floors, dtype=np.int64)  # 층별 대기 승객 수.
        self.waiting_queues: list[list[int]] = [[] for _ in range(self.num_floors)]  # 층별 승객 대기시간 큐.
        self.onboard_wait_times: list[int] = []  # 탑승객들이 타기 전까지 기다린 시간 목록.
        self.onboard_travel_times: list[int] = []  # 탑승객들이 엘리베이터 안에서 이동한 시간 목록.
        self.metrics = ToyElevatorMetrics()  # 한 episode 동안 누적할 평가 지표 모음.
        self._last_action: int | None = None  # 직전 step에서 선택된 action 번호.
        self._last_reward = 0.0  # 직전 step에서 계산된 reward.
        self._last_invalid = False  # 직전 action이 invalid action이었는지 여부.
        self._last_boarded = 0  # 직전 stop_and_service에서 새로 탑승한 승객 수.
        self._last_delivered = 0  # 직전 stop_and_service에서 하차 완료한 승객 수.

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """환경을 episode 시작 상태로 되돌린다.

        Args:
            seed: Gymnasium 표준 난수 시드다. 주어지면 이 episode의 난수를
                재현 가능하게 초기화한다.
            options: 테스트 편의를 위한 초기 상태 override다.

        Returns:
            정규화된 observation과 초기 info dict를 반환한다.
        """

        reset_seed = seed
        if reset_seed is None and not self._has_reset:
            reset_seed = self.seed_value
        super().reset(seed=reset_seed)
        self._has_reset = True

        options = options or {}
        self.current_step = 0  # 새 episode 시작이므로 step 카운터를 0으로 초기화.
        self.elevator_position = int(options.get("elevator_position", 0))  # options에 없으면 0층에서 시작.
        self.elevator_velocity = int(options.get("elevator_velocity", 0))  # options에 없으면 정지 상태로 시작.
        self.waiting_passengers = np.zeros(self.num_floors, dtype=np.int64)  # 층별 대기 승객 수를 0명으로 초기화.
        self.waiting_queues = [[] for _ in range(self.num_floors)]  # 각 층의 승객별 대기시간 큐를 빈 리스트로 초기화.
        initial_waiting = options.get("waiting_passengers")  # 테스트용으로 넘긴 층별 초기 대기 승객 수.
        if initial_waiting is not None:
            self.waiting_passengers[:] = np.clip(
                np.array(initial_waiting, dtype=np.int64),
                0,
                1,
            )  # 예: [0, 0, 1, 0, 0].
            self.waiting_queues = [
                [0] * int(count) for count in self.waiting_passengers.tolist()
            ]  # 호출이 있는 층에 대기시간 0인 승객을 1명 생성.
        self.waiting_passengers[self.destination_floor] = 0  # 목적지 0층에는 새 대기 호출을 두지 않음.
        self.waiting_queues[self.destination_floor] = []  # 목적지 층의 대기 큐도 비워서 down-peak 가정을 유지.

        onboard_count = int(options.get("onboard_count", 0))  # 테스트용 초기 탑승객 수.
        onboard_count = min(max(onboard_count, 0), self.capacity)  # 음수는 0, 정원 초과는 capacity로 보정.
        onboard_wait_time = int(options.get("onboard_wait_time", 0))  # 초기 탑승객들이 타기 전 기다린 시간.
        onboard_travel_time = int(options.get("onboard_travel_time", 0))  # 초기 탑승객들이 이미 이동한 시간.
        self.onboard_wait_times = [onboard_wait_time] * onboard_count  # 탑승객 수만큼 대기시간 기록 생성.
        self.onboard_travel_times = [onboard_travel_time] * onboard_count  # 탑승객 수만큼 이동시간 기록 생성.

        self.metrics = ToyElevatorMetrics()
        self._last_action = None
        self._last_reward = 0.0
        self._last_invalid = False
        self._last_boarded = 0
        self._last_delivered = 0

        return self._get_observation(), self._get_info()

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        """선택한 action을 환경에 적용하고 한 step 전이한다.

        Args:
            action: `MOVE_DOWN`, `STOP_AND_SERVICE`, `MOVE_UP` 중 하나다.

        Returns:
            Gymnasium 규약에 따라 observation, reward, terminated,
            truncated, info를 반환한다.
        """

        if not self.action_space.contains(action):
            raise ValueError(f"지원하지 않는 action입니다: {action}")

        self._last_action = action  # 이번 step에서 agent가 선택한 action을 기록.
        self._last_invalid = False  # 이번 action이 invalid인지 새로 판단하기 위해 초기화.
        self._last_boarded = 0  # 이번 step에서 탑승한 승객 수를 0으로 초기화.
        self._last_delivered = 0  # 이번 step에서 하차 완료한 승객 수를 0으로 초기화.

        self._age_existing_passengers()  # 이미 기다리거나 탑승 중인 승객들의 시간 값을 1 증가.
        self._apply_action(action)  # move_down, stop_and_service, move_up 중 선택된 action을 실제 적용.

        waiting_count = int(self.waiting_passengers.sum())  # 전체 층에서 아직 기다리는 승객 수.
        onboard_count = len(self.onboard_wait_times)  # 엘리베이터 안에 아직 타고 있는 승객 수.
        reward = -float(waiting_count + onboard_count)  # Yuan식 dense reward: 처리되지 않은 승객 수의 음수.

        self._spawn_passengers()  # reward 계산 후 1~4층 빈 호출 슬롯에 새 승객을 확률적으로 생성.

        self.current_step += 1
        self.metrics.episode_reward += reward
        self._last_reward = reward

        terminated = False
        truncated = self.current_step >= self.max_steps
        return self._get_observation(), reward, terminated, truncated, self._get_info()

    def render(self) -> str | None:
        """현재 환경 상태를 텍스트로 렌더링한다.

        Returns:
            render_mode가 `ansi`이면 층별 호출과 엘리베이터 상태를 담은 문자열을
            반환하고, render_mode가 없으면 None을 반환한다.
        """

        if self.render_mode != "ansi":
            return None
        return self.render_text()

    def render_text(self) -> str:
        """디버깅과 보고서용 텍스트 replay 한 장면을 생성한다.

        Returns:
            현재 step, 최근 action, reward, 층별 대기 승객, 엘리베이터 위치를
            사람이 읽기 쉬운 문자열로 반환한다.
        """

        action_name = (
            ACTION_NAMES[self._last_action] if self._last_action is not None else "reset"
        )
        lines = [
            (
                f"t={self.current_step:03d} | action={action_name} | "
                f"reward={self._last_reward:.1f} | invalid={self._last_invalid}"
            )
        ]
        for floor in reversed(range(self.num_floors)):
            elevator = ""
            if floor == self.elevator_position:
                elevator = (
                    f"E(occ={len(self.onboard_wait_times)}, "
                    f"dir={self.elevator_velocity:+d})"
                )
            lines.append(
                f"{floor}F | waiting={int(self.waiting_passengers[floor])} | {elevator}"
            )
        return "\n".join(lines)

    def _get_observation(self) -> np.ndarray:
        """현재 내부 상태를 DQN 입력용 정규화 observation으로 변환한다.

        Returns:
            `docs/02_mdp_definition.md`의 7차원 상태 정의를 따르는
            `np.float32` observation 배열.
        """

        calls = [
            1.0 if self.waiting_passengers[floor] > 0 else 0.0
            for floor in range(1, self.num_floors)
        ]
        return np.array(
            calls
            + [
                self.elevator_position / (self.num_floors - 1),
                float(self.elevator_velocity),
                len(self.onboard_wait_times) / self.capacity,
            ],
            dtype=np.float32,
        )

    def _get_info(self) -> dict[str, Any]:
        """현재 step의 디버깅 정보와 누적 metric을 반환한다.

        Returns:
            최근 action 결과, 승객 수, 누적 운영 지표를 담은 info dict.
        """

        info: dict[str, Any] = {
            "step": self.current_step,
            "elevator_position": self.elevator_position,
            "elevator_velocity": self.elevator_velocity,
            "waiting_passenger_count": int(self.waiting_passengers.sum()),
            "onboard_passenger_count": len(self.onboard_wait_times),
            "last_action": self._last_action,
            "last_action_name": (
                ACTION_NAMES[self._last_action]
                if self._last_action is not None
                else None
            ),
            "last_invalid": self._last_invalid,
            "last_boarded": self._last_boarded,
            "last_delivered": self._last_delivered,
        }
        info.update(self.metrics.to_info())
        return info

    def _age_existing_passengers(self) -> None:
        """이미 존재하던 승객들의 대기 시간과 이동 시간을 1 step 증가시킨다.

        이 처리는 step 시작 시점에 수행한다. 새로 생성된 승객은 다음 step부터
        대기 비용과 대기 시간 누적에 반영된다.
        """

        for floor in range(self.num_floors):
            self.waiting_queues[floor] = [
                wait_time + 1 for wait_time in self.waiting_queues[floor]
            ]
            if self.waiting_queues[floor]:
                self.metrics.max_wait_time = max(
                    self.metrics.max_wait_time,
                    max(self.waiting_queues[floor]),
                )
        self._sync_waiting_counts()
        self.onboard_wait_times = [wait_time + 1 for wait_time in self.onboard_wait_times]
        self.onboard_travel_times = [
            travel_time + 1 for travel_time in self.onboard_travel_times
        ]

    def _apply_action(self, action: int) -> None:
        """action에 따라 엘리베이터 이동 또는 승하차를 처리한다.

        Args:
            action: `MOVE_DOWN`, `STOP_AND_SERVICE`, `MOVE_UP` 중 하나다.
        """

        if action == MOVE_DOWN:
            self._move(delta=-1)
        elif action == MOVE_UP:
            self._move(delta=1)
        else:
            self._stop_and_service()

    def _move(self, delta: int) -> None:
        """엘리베이터를 한 층 이동시키고 invalid action을 기록한다.

        Args:
            delta: `-1`이면 아래로, `1`이면 위로 이동한다.
        """

        next_position = self.elevator_position + delta
        if next_position < 0 or next_position >= self.num_floors:
            self._last_invalid = True
            self.metrics.invalid_actions += 1
            self.elevator_velocity = 0
            return

        self.elevator_position = next_position
        self.elevator_velocity = delta
        self.metrics.movement_count += 1

    def _stop_and_service(self) -> None:
        """현재 층에서 승객 하차와 탑승을 처리한다.

        0층에서는 탑승객을 모두 하차시키고, 1층 이상에서는 대기 승객 1명을
        태운다. 아무도 타거나 내리지 않으면 empty stop으로 기록한다.
        """

        self.elevator_velocity = 0
        delivered = 0
        boarded = 0

        if self.elevator_position == self.destination_floor:  # 목적지 0층이면 탑승객을 하차시킴.
            delivered = len(self.onboard_wait_times)  # 이번 stop에서 하차 완료할 승객 수.
            self.metrics.served_passengers += delivered  # 누적 처리 승객 수에 더함.
            self.metrics.total_wait_time += sum(self.onboard_wait_times)  # 하차 승객들의 탑승 전 대기시간 합계.
            self.metrics.total_travel_time += sum(self.onboard_travel_times)  # 하차 승객들의 탑승 후 이동시간 합계.
            self.metrics.delivered_travel_times.extend(self.onboard_travel_times)  # 승객별 이동시간 기록 보존.
            self.onboard_wait_times = []  # 하차했으므로 엘리베이터 안 대기시간 기록을 비움.
            self.onboard_travel_times = []  # 하차했으므로 엘리베이터 안 이동시간 기록을 비움.
        else:
            available_capacity = self.capacity - len(self.onboard_wait_times)  # 현재 추가로 태울 수 있는 인원.
            waiting_here = len(self.waiting_queues[self.elevator_position])  # 현재 층에서 기다리는 승객 수.
            boarded = min(available_capacity, waiting_here)  # Phase 1에서는 최대 1명만 탑승.
            boarded_wait_times = [
                self.waiting_queues[self.elevator_position].pop(0)
                for _ in range(boarded)
            ]  # 대기열 앞사람부터 태우고, 그 승객들의 대기시간을 꺼냄.
            self.onboard_wait_times.extend(boarded_wait_times)  # 탑승객별 탑승 전 대기시간을 엘리베이터에 싣음.
            self.onboard_travel_times.extend([0] * boarded)  # 새 탑승객의 탑승 후 이동시간은 0부터 시작.
            self._sync_waiting_counts()  # waiting_queues 변경 후 층별 대기 승객 수를 다시 맞춤.

        if delivered == 0 and boarded == 0:
            self.metrics.empty_service_stops += 1  # 멈췄지만 아무도 타거나 내리지 않은 stop.

        self._last_delivered = delivered  # render/info에 보여줄 직전 하차 승객 수.
        self._last_boarded = boarded  # render/info에 보여줄 직전 탑승 승객 수.

    def _spawn_passengers(self) -> None:
        """1층부터 최상층 사이에 새 승객을 확률적으로 생성한다.

        Phase 1 down-peak toy 환경에서는 모든 승객의 목적지가 0층이므로,
        목적지 층인 0층에는 새 승객을 만들지 않는다. 또한 state와 실제
        대기 승객 수를 일치시키기 위해 각 층에는 최대 1명만 대기시킨다.
        """

        for floor in range(1, self.num_floors):
            if (
                len(self.waiting_queues[floor]) == 0
                and self.np_random.random() < self.passenger_spawn_prob
            ):
                self.waiting_queues[floor].append(0)
        self._sync_waiting_counts()

    def _sync_waiting_counts(self) -> None:
        """층별 대기 큐 길이를 `waiting_passengers` 배열에 동기화한다.

        상태 관측에는 층별 호출 여부와 대기 인원 수가 필요하고, metric 계산에는
        승객별 대기 시간이 필요하다. 두 표현이 어긋나지 않도록 한 곳에서
        동기화한다.
        """

        self.waiting_passengers = np.array(
            [len(queue) for queue in self.waiting_queues],
            dtype=np.int64,
        )
