# DQN 기반 엘리베이터 제어 실습

이 프로젝트는 Yuan et al. 2008의 단일 엘리베이터 강화학습 toy 환경을 출발점으로 삼아, Q-learning 기반 설정을 DQN 기반 실험으로 전환하는 것을 목표로 한다.

Phase 1에서는 5층, 엘리베이터 1대, 정원 4명, 각 층 최대 대기 승객 1명, 목적지 0층인 단순 환경을 사용한다. 이후 traffic pattern, Double DQN, Dueling DQN, 멀티 엘리베이터로 단계적으로 확장한다.

## 디렉터리 구조

```text
elevator_dqn/
  docs/           한글 설계 문서와 실험 계획
  configs/        환경 및 학습 설정
  src/            환경, 에이전트, baseline, 하네스 코드
  scripts/        실행 스크립트
  results/        실험 결과
  tests/          환경과 reward 테스트
```

문서의 읽는 순서는 `docs/README.md`에 정리한다. 구현은 `docs/02_mdp_definition.md`의 MDP 정의와 `docs/03_harness_design.md`의 하네스 설계를 기준으로 진행한다.

## 현재 단계

- Phase 1 toy MDP 구현 완료
- 환경 전이 단위 테스트 완료
- Random / nearest-call baseline 평가 CLI 추가
- DQN 학습 및 greedy 검증 CLI 추가
- 학습 metric CSV와 reward curve 저장

## 실행 방법

현재 프로젝트는 `src/` 레이아웃을 사용하므로, `elevator_dqn/` repo 루트에서 실행할 때 `PYTHONPATH`를 지정한다.

환경 테스트:

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
```

baseline 검증:

```bash
PYTHONPATH=src python -m elevator_dqn.harness.evaluate \
  --policy nearest \
  --episodes 30 \
  --output results/toy_5f_1e_downpeak/eval_metrics_nearest.csv
```

DQN 학습 및 학습 후 greedy 검증:

```bash
PYTHONPATH=src python -m elevator_dqn.harness.train \
  --episodes 1000 \
  --eval-episodes 30
```

학습 산출물은 기본적으로 `results/toy_5f_1e_downpeak/` 아래에 저장된다.
