# 프로젝트 개요

## 목적

본 프로젝트는 엘리베이터 제어 문제를 강화학습 환경으로 모델링하고, DQN 에이전트가 승객 대기 비용을 줄이는 정책을 학습하는지 실험한다.

첫 번째 목표는 큰 엘리베이터 시스템을 바로 구현하는 것이 아니다. Yuan et al. 2008에서 제시한 단순한 단일 엘리베이터 문제를 toy MDP로 재구성하고, 기존 Q-learning 방식의 Q-table을 DQN의 neural Q-function으로 바꿔보는 것이다.

## 핵심 주장

이 프로젝트의 주장은 다음과 같이 잡는다.

> 기존 연구의 단순 엘리베이터 Q-learning 환경을 DQN 실험 하네스로 전환하고, baseline 정책과 동일 조건에서 비교하여 DQN 정책의 학습 가능성과 한계를 분석한다.

## 단계별 계획

Phase 1:

- 5층, 엘리베이터 1대 toy 환경
- 모든 승객의 목적지는 0층
- 각 층에는 최대 1명의 승객만 대기
- 3개 action: 아래로 이동, 정지 및 서비스, 위로 이동
- Yuan 2008에 가까운 dense reward
- Random, nearest-call baseline과 비교
- DQN 학습 및 greedy 평가 결과 저장

Phase 2:

- 랜덤 목적지 승객 추가
- metric과 시각화 강화
- reward shaping 비교

Phase 3:

- 출근/점심/퇴근 traffic pattern 추가
- 여러 수요 패턴에서 일반화 성능 비교

Phase 4:

- Double DQN, Dueling DQN, Prioritized Replay 비교
- 시간이 남으면 2대 엘리베이터 환경으로 확장

## 산출물

- 한글 설계 문서
- Gymnasium 스타일 toy 환경
- DQN 학습 코드
- baseline 정책
- 평가 하네스
- metric CSV
- 학습 곡선 및 비교 그래프
- 텍스트 또는 trajectory 기반 episode replay
