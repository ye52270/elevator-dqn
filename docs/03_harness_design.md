# 실험 하네스 설계

## 목적

하네스의 목적은 DQN이 한 번 돌아가는 코드를 만드는 것이 아니라, 여러 정책을 같은 조건에서 비교하고 결과를 재현할 수 있게 만드는 것이다.

따라서 학습, 평가, metric 저장, 시각화, config 관리를 분리한다.

## 구성 요소

```text
configs/
  toy_5f_1e_downpeak.yaml

src/elevator_dqn/
  envs/
    toy_elevator_env.py
  agents/
    dqn_agent.py
    q_network.py
    replay_buffer.py
  baselines/
    random_policy.py
    nearest_call_policy.py
  harness/
    train.py
    evaluate.py
    experiment_runner.py
    metrics.py
    seeding.py
  visualization/
    plot_metrics.py
    render_text.py
    plot_trajectory.py
```

현재 구현된 Phase 1 범위:

- `agents/dqn_agent.py`: Q-network, replay buffer, epsilon-greedy, DQN update
- `baselines/random_policy.py`: random baseline
- `baselines/nearest_call_policy.py`: nearest-call rule baseline
- `harness/evaluate.py`: baseline 또는 저장된 DQN 모델 검증 CLI
- `harness/train.py`: DQN 학습, metric 저장, 학습 후 greedy 검증 CLI

## Config 관리

환경 설정과 학습 설정은 config 파일에 둔다.

예시:

```yaml
env:
  num_floors: 5
  capacity: 4
  passenger_spawn_prob: 0.08
  max_steps: 200
  seed: 42

train:
  episodes: 1000
  gamma: 0.99
  learning_rate: 0.0005
  batch_size: 32
  replay_buffer_size: 50000
  target_update_interval: 1000
```

## 정책 비교

최소 비교 정책:

- Random policy
- Nearest-call policy
- DQN policy

추가 후보:

- Collective policy
- Double DQN
- Dueling DQN

## 결과 저장

실험 결과는 `results/` 아래에 저장한다.

```text
results/
  toy_5f_1e_downpeak/
    config.yaml
    train_metrics.csv
    eval_metrics.csv
    train_rewards.png
    baseline_comparison.png
    trajectory_sample.png
    replay_sample.txt
```

현재 DQN 학습 CLI가 저장하는 기본 산출물:

- `dqn_model.pt`
- `train_metrics.csv`
- `eval_metrics_dqn.csv`
- `train_rewards.png`

baseline 검증 CLI는 `--output`으로 지정한 CSV 경로에 episode별 metric을 저장한다.

## 재현성

다음 항목을 반드시 저장한다.

- config 파일 복사본
- seed
- episode별 reset seed 규칙
- episode 수
- 학습 hyperparameter
- 평가 episode 수
- policy 이름

환경 생성자에 들어간 seed는 첫 reset에서만 난수 발생기를 초기화한다.
학습 중에는 episode마다 `env.reset(seed=base_seed + episode)`처럼 명시적으로
다른 seed를 넘기면 재현 가능하면서도 매 episode가 같은 승객 생성 패턴으로
반복되는 일을 피할 수 있다.

## 성공 기준

Phase 1의 성공 기준은 다음과 같다.

- DQN이 random policy보다 평균 대기 시간을 낮춘다.
- DQN의 episode reward curve가 학습 중 개선된다.
- DQN의 invalid action 수가 학습 과정에서 줄어든다.
- nearest-call baseline보다 못할 경우에도 그 이유를 metric으로 설명할 수 있다.
