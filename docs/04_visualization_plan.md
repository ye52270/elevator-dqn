# 시각화 계획

## 목적

시각화는 두 가지 목적을 가진다.

1. 학습이 진행되는지 확인한다.
2. 학습된 정책이 실제로 어떤 식으로 엘리베이터를 움직이는지 설명한다.

처음부터 GUI를 만들지는 않는다. Phase 1에서는 그래프와 텍스트 replay를 우선한다.

## 1단계: Metric 그래프

필수 그래프:

- episode reward curve
- 평균 대기 시간 비교
- 처리 승객 수 비교
- invalid action 수 비교
- 이동 횟수 비교

현재 구현 상태:

- DQN 학습 CLI는 `train_rewards.png`로 episode reward와 MA(20)을 저장한다.
- `train_metrics.csv`와 `eval_metrics_*.csv`를 이용하면 평균 대기 시간, 처리 승객 수, invalid action 수 비교 그래프를 추가로 만들 수 있다.

비교 대상:

- Random policy
- Nearest-call policy
- DQN policy

## 2단계: 텍스트 replay

한 episode를 텍스트로 출력한다.

예시:

```text
t=014 | action=move_up | reward=-3
4F | waiting=1 |
3F | waiting=0 |
2F | waiting=1 |
1F | waiting=0 | E(occ=2, dir=+1)
0F | waiting=0 |
```

이 방식은 구현 비용이 낮고, 디버깅과 보고서 설명에 유용하다.

## 3단계: Trajectory plot

x축은 time step, y축은 floor로 둔다.

표시 항목:

- 엘리베이터 위치
- 각 step의 대기 승객 수
- stop action이 발생한 시점
- 하차 승객 수

이 그래프는 DQN이 학습 후 불필요한 왕복을 줄였는지 확인하는 데 좋다.

## 4단계: GIF 또는 간단한 애니메이션

Phase 1이 안정화된 뒤 필요하면 추가한다.

우선순위는 낮다. GUI보다 metric과 trajectory plot이 과제 보고서에 더 직접적으로 유용하다.
