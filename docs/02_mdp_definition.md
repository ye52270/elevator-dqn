# Phase 1 MDP 정의

## 환경 개요

Phase 1은 Yuan et al. 2008을 참고한 toy elevator 환경이다. 
목적은 복잡한 엘리베이터 시스템을 완전히 재현하는 것이 아니라, state, action, reward가 명확한 작은 강화학습 문제를 만드는 것이다.

기본 설정:

- 건물은 5층으로 구성된다.
- 층 번호는 `0, 1, 2, 3, 4`를 사용한다.
- 엘리베이터는 1대다.
- 엘리베이터 정원은 4명이다.
- 모든 승객의 목적지는 0층이다.
- 승객은 1층부터 4층 사이에서 확률적으로 발생한다.
- 각 층에는 최대 1명의 승객만 대기할 수 있다.
- 한 step은 하나의 의사결정 단위다.

## 상태

상태 `s`는 7차원 벡터로 정의한다.

```text
s = [
  call_floor_1,
  call_floor_2,
  call_floor_3,
  call_floor_4,
  elevator_position,
  elevator_velocity,
  elevator_occupancy
]
```

각 요소의 의미는 다음과 같다.

| 요소 | 의미 | 값 범위 |
|---|---|---|
| `call_floor_i` | i층에 대기 승객이 있는지 여부 | 0 또는 1 |
| `elevator_position` | 현재 엘리베이터 위치 | 0, 1, 2, 3, 4 |
| `elevator_velocity` | 현재 이동 방향 | -1, 0, 1 |
| `elevator_occupancy` | 현재 탑승 인원 | 0, 1, 2, 3, 4 |

층별 대기 승객 수를 0명 또는 1명으로 제한했기 때문에 `call_floor_i`는
실제 대기 승객 수와 동일하게 해석할 수 있다. 이 제한 덕분에 DQN이 관측하는
state와 reward 계산에 쓰이는 대기 승객 수가 어긋나지 않는다.

DQN 입력에서는 다음과 같이 정규화한다.

```text
[
  call_floor_1,
  call_floor_2,
  call_floor_3,
  call_floor_4,
  elevator_position / 4,
  elevator_velocity,
  elevator_occupancy / 4
]
```

## 행동

행동 `a`는 3개로 정의한다.

```text
0: move_down
1: stop_and_service
2: move_up
```

행동 의미:

- `move_down`: 엘리베이터가 한 층 아래로 이동한다.
- `stop_and_service`: 현재 층에서 문을 열고 승하차를 처리한다.
- `move_up`: 엘리베이터가 한 층 위로 이동한다.

`stop_and_service` 처리 순서:

1. 현재 층이 0층이면 탑승객을 하차시킨다.
2. 현재 층이 1층부터 4층이면 해당 층의 대기 승객 1명을 태운다.
3. 탑승 또는 하차가 없더라도 행동은 수행된 것으로 본다.

제약:

- 0층에서 `move_down`은 invalid action이다.
- 4층에서 `move_up`은 invalid action이다.
- 방향을 즉시 반대로 바꾸는 제약은 첫 구현에서는 metric으로 기록하고, 필요하면 reward penalty로 추가한다.

## 보상

기본 보상은 Yuan et al. 2008에 가깝게 정의한다.

```text
reward = -(waiting_passenger_count + onboard_passenger_count)
```

의미:

- 대기 승객이 많을수록 비용이 커진다.
- 엘리베이터에 탄 승객도 아직 목적지에 도착하지 않았으므로 비용에 포함한다.
- 매 step마다 비용이 발생하므로 승객을 빠르게 태우고 0층으로 내려주는 정책이 유리하다.

한 step의 처리 순서는 다음과 같다.

1. 이미 존재하던 승객의 대기 시간과 이동 시간을 1 증가시킨다.
2. agent가 선택한 action을 적용한다.
3. 현재 남아 있는 대기 승객 수와 탑승 승객 수로 reward를 계산한다.
4. 다음 action 선택 시점부터 관측될 새 승객을 확률적으로 생성한다.

따라서 이번 step에 새로 생성된 승객은 `step()`이 반환하는 다음 state에는
포함되지만, reward 비용과 대기 시간 누적에는 다음 step부터 반영된다.

초기 구현에서는 invalid action penalty를 따로 reward에 넣지 않고 metric으로 기록한다. 학습이 불안정하면 다음 reward variant를 실험한다.

```text
reward = -waiting_count - onboard_count - 1.0 * invalid_action
```

또는 이동 비용을 추가한다.

```text
reward = -waiting_count - onboard_count - 0.05 * moved
```

## 종료 조건

한 episode는 고정된 step 수가 지나면 종료한다.

기본값:

```text
max_steps = 200
```

승객이 모두 사라졌다고 해서 즉시 종료하지 않는다. 시뮬레이션 중 새 승객이 계속 발생할 수 있기 때문이다.

## 평가 지표

학습 reward 외에 다음 지표를 저장한다.

- episode reward
- 평균 대기 시간
- 최대 대기 시간
- 처리 승객 수
- 평균 탑승 후 이동 시간
- 이동 횟수
- invalid action 수
- stop 했지만 승하차가 없었던 횟수

## 단순화한 요소

Phase 1에서는 다음 요소를 의도적으로 제외한다.

- 승객별 다양한 목적지
- 한 층에 여러 명이 동시에 대기하는 상황
- 문 열림 시간
- 승객별 탑승/하차 시간
- 엘리베이터 2대 이상
- 출근/퇴근/점심 traffic pattern
- 목적지 버튼
- 에너지 비용의 정교한 모델링

이 요소들은 Phase 1이 안정화된 뒤 순차적으로 추가한다.
