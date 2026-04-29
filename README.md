# DQN 기반 엘리베이터 제어 시뮬레이터

이 프로젝트는 **강화학습으로 엘리베이터를 어떻게 제어할 수 있는지**를 실험하기 위한 과제용 시뮬레이터다. 실제 건물의 모든 복잡한 조건을 그대로 구현하기보다는, State, Action, Reward가 명확한 작은 엘리베이터 문제를 만들고 DQN이 운행 정책을 학습하는지 확인하는 데 초점을 두었다.

현재 Phase 1 환경은 5층 건물, 엘리베이터 1대, 모든 승객의 목적지가 0층인 down-peak 상황이다. 예를 들어 건물 위층에 있는 사람들이 0층으로 내려가는 출근 전/퇴근 후 흐름을 단순화한 형태라고 볼 수 있다.

## 프로젝트 목표

- 엘리베이터 제어 문제를 강화학습의 `State`, `Action`, `Reward`로 명확하게 정의한다.
- 직접 만든 Gymnasium 스타일 환경에서 DQN을 학습시킨다.
- 학습 전후 reward, 처리 승객 수, invalid action 수를 비교한다.
- Random policy, nearest-call policy 같은 baseline과 비교할 수 있는 실험 구조를 만든다.

## 관련 연구

이 프로젝트는 다음 두 연구를 참고했다.

| 구분 | 참고 문헌 | 이 프로젝트에서 사용한 점 |
|---|---|---|
| 엘리베이터 제어 문제 | Xu Yuan, Lucian Busoniu, Robert Babuska, "Reinforcement Learning for Elevator Control", IFAC World Congress, 2008 | 엘리베이터 제어를 강화학습 문제로 볼 수 있다는 아이디어와 대기/탑승 승객 수를 비용으로 보는 reward 설계 |
| DQN | Volodymyr Mnih et al., "Human-level control through deep reinforcement learning", Nature, 2015 | Q-network, replay buffer, target network를 이용해 Q-learning을 신경망으로 확장하는 방식 |

Yuan et al.의 연구는 엘리베이터 제어를 reinforcement learning benchmark로 다루며, 승객을 오래 기다리게 하거나 아직 목적지에 도착하지 못한 상태를 비용으로 본다. Mnih et al.의 DQN 연구는 Q-table 대신 neural network로 Q-value를 근사하고, replay buffer와 target network로 학습을 안정화하는 방법을 제시한다.

## 환경 설계

현재 구현된 환경은 `ToyElevatorEnv`이며, 위치는 다음과 같다.

```text
src/elevator_dqn/envs/toy_elevator_env.py
```

### 기본 조건

| 항목 | 내용 |
|---|---|
| 건물 | 5층, 층 번호는 `0, 1, 2, 3, 4` |
| 엘리베이터 | 1대 |
| 정원 | 최대 4명 |
| 승객 목적지 | 모두 0층 |
| 승객 생성 | 1층부터 4층 사이에서 확률적으로 생성 |
| 층별 대기 제한 | 각 층 최대 1명 |
| episode 길이 | 기본 200 step |

각 층에 최대 1명만 대기하도록 제한한 이유는 state를 단순하고 명확하게 만들기 위해서다. 이 제한 덕분에 `call_floor_i = 1`이라는 정보가 곧 "i층에 대기 승객 1명이 있다"는 뜻이 된다.

## State, Action, Reward

### State

DQN이 보는 상태는 7차원 벡터다.

```text
state = [
  call_floor_1,
  call_floor_2,
  call_floor_3,
  call_floor_4,
  elevator_position,
  elevator_velocity,
  elevator_occupancy
]
```

| 요소 | 의미 | 값 |
|---|---|---|
| `call_floor_i` | i층에 대기 승객이 있는지 여부 | `0` 또는 `1` |
| `elevator_position` | 현재 엘리베이터 위치 | `0`부터 `4`까지, DQN 입력에서는 `0~1`로 정규화 |
| `elevator_velocity` | 현재 이동 방향 | `-1`: 하강, `0`: 정지, `1`: 상승 |
| `elevator_occupancy` | 현재 탑승률 | 탑승 인원 / 정원 |

예를 들어 아래 상태는 "2층과 4층에 사람이 기다리고 있고, 엘리베이터는 1층에서 위로 이동 중이며, 정원의 절반이 탑승 중"이라는 뜻이다.

```text
[0, 1, 0, 1, 0.25, 1, 0.5]
```

### Action

엘리베이터가 한 step마다 선택할 수 있는 행동은 3개다.

| 번호 | 행동 | 의미 |
|---|---|---|
| `0` | `move_down` | 한 층 아래로 이동 |
| `1` | `stop_and_service` | 현재 층에서 문을 열고 승하차 처리 |
| `2` | `move_up` | 한 층 위로 이동 |

0층에서 `move_down`을 하거나 4층에서 `move_up`을 하면 invalid action으로 기록한다. 초기에는 이런 행동이 자주 나오지만, 학습이 진행되면 점점 줄어드는지를 확인한다.

### Reward

reward는 다음처럼 정의했다.

```text
reward = -(waiting_passenger_count + onboard_passenger_count)
```

즉, 아직 기다리는 승객과 아직 목적지에 도착하지 못한 탑승객이 많을수록 더 큰 비용을 받는다. 이 환경에서는 reward가 대부분 음수로 나오며, 중요한 것은 reward가 양수가 되는지가 아니라 **덜 음수로 개선되는지**다.

예를 들어 어떤 step에서 대기 승객이 3명, 탑승 승객이 2명이면:

```text
reward = -(3 + 2) = -5
```

episode 전체 reward가 `-1000`에서 `-450`으로 올라갔다면, 엘리베이터가 승객을 더 빠르게 처리하도록 학습했다는 의미다.

## DQN 학습 구조

구현 위치:

```text
src/elevator_dqn/agents/dqn_agent.py
src/elevator_dqn/harness/train.py
```

이 프로젝트의 DQN은 다음 구성으로 학습한다.

```text
state
  -> main Q-network
  -> 각 action의 Q-value 예측
  -> epsilon-greedy로 action 선택
  -> env.step(action)
  -> reward, next_state 저장
  -> replay buffer에서 mini-batch sampling
  -> target network로 target Q-value 계산
  -> main network 업데이트
```

### Network 설계

| 항목 | 내용 |
|---|---|
| 입력 | 7차원 state |
| 출력 | 3개 action의 Q-value |
| hidden layer | 128 units, ReLU |
| 구조 | Linear -> ReLU -> Linear -> ReLU -> Linear |

### Main Network와 Target Network

DQN에는 네트워크가 2개 있다.

| 네트워크 | 역할 |
|---|---|
| Main Q-network | 현재 state에서 action별 Q-value를 예측하고 매 학습 step마다 업데이트 |
| Target Q-network | target 값을 계산할 때 사용하며, 일정 step마다 main network 값을 복사 |

target network를 따로 두는 이유는 학습 목표가 매 순간 크게 흔들리지 않도록 하기 위해서다. 이 구조는 DQN 학습을 안정화하는 핵심 요소다.

### Replay Buffer

엘리베이터가 경험한 transition을 replay buffer에 저장한다.

```text
(state, action, reward, next_state, done)
```

학습할 때는 최근 경험만 바로 쓰지 않고, buffer에서 여러 경험을 무작위로 뽑아 mini-batch로 학습한다. 이렇게 하면 연속된 경험 사이의 상관을 줄이고 더 안정적으로 학습할 수 있다.

## 실험 결과

300 episode 학습 결과, episode reward의 이동평균이 점차 0에 가까워지는 경향을 보였다.

![DQN training reward curve](docs/images/train_rewards.png)

그래프에서 파란색은 episode별 reward이고, 주황색은 20 episode 이동평균이다. 초반에는 무작위 행동이 많아서 reward가 낮고 흔들림도 크다. 그러나 학습이 진행되면서 이동평균이 위로 올라가며, 이는 대기/탑승 중인 승객 수를 줄이는 방향으로 정책이 개선되었음을 의미한다.

예시 학습 결과:

```text
ep  300  reward= -551.00  avg20= -452.50  eps=0.097  served=44  invalid=3
eval mean_reward=-423.05  mean_served=45.20  mean_wait=10.11  mean_invalid=0.00
```

해석:

- `mean_reward`가 덜 음수로 개선되었다.
- 평가 episode에서 평균 약 45명의 승객을 처리했다.
- invalid action이 0에 가까워졌다.
- 즉, 엘리베이터가 층 범위를 벗어나는 행동을 피하고 승객을 처리하는 정책을 학습했다.

## 프로젝트 구조

```text
elevator_dqn/
  configs/        실험 설정 파일
  docs/           설계 문서와 참고 내용
  results/        실험 결과 저장 위치, Git에는 .gitkeep만 포함
  src/
    elevator_dqn/
      agents/     DQN 네트워크, replay buffer, 학습 함수
      baselines/  random, nearest-call baseline policy
      envs/       ToyElevatorEnv
      harness/    환경 생성, train/evaluate 실행 로직
  tests/          환경과 policy 단위 테스트
```

## 실행 방법

### 1. 환경 준비

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. 테스트

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
```

### 3. Baseline 평가

Nearest-call policy:

```bash
PYTHONPATH=src python -m elevator_dqn.harness.evaluate \
  --policy nearest \
  --episodes 30 \
  --output results/toy_5f_1e_downpeak/eval_metrics_nearest.csv
```

Random policy:

```bash
PYTHONPATH=src python -m elevator_dqn.harness.evaluate \
  --policy random \
  --episodes 30 \
  --output results/toy_5f_1e_downpeak/eval_metrics_random.csv
```

### 4. DQN 학습

```bash
PYTHONPATH=src python -m elevator_dqn.harness.train \
  --episodes 1000 \
  --eval-episodes 30
```

학습 산출물은 기본적으로 아래 경로에 저장된다.

```text
results/toy_5f_1e_downpeak/
```

## 현재 한계와 개선 방향

현재 환경은 강화학습 개념을 명확하게 보여주기 위한 toy 문제이므로 다음 한계가 있다.

- 모든 승객의 목적지가 0층으로 고정되어 있다.
- 각 층에는 최대 1명만 대기할 수 있다.
- 엘리베이터가 1대뿐이다.
- 상행/하행 호출 버튼을 따로 구분하지 않는다.
- 문 열림 시간, 승하차 시간, 에너지 비용은 단순화했다.

향후에는 승객별 목적지, 방향별 호출, 여러 대의 엘리베이터, 출근/점심/퇴근 traffic pattern을 추가하여 더 현실적인 문제로 확장할 수 있다.

## 참고 문헌

- Xu Yuan, Lucian Busoniu, Robert Babuska, "Reinforcement Learning for Elevator Control", Proceedings of the 17th IFAC World Congress, 2008. [TU Delft Research Portal](https://research.tudelft.nl/en/publications/reinforcement-learning-for-elevator-control/)
- Volodymyr Mnih et al., "Human-level control through deep reinforcement learning", Nature 518, 529-533, 2015. [Nature](https://www.nature.com/articles/nature14236)
