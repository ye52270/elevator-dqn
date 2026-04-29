# 문서 인덱스

이 폴더의 문서는 구현 전에 합의한 명세서 역할을 한다. 코드는 이 문서들의 정의를 기준으로 작성하고, 구현 중 정의가 바뀌면 관련 문서를 먼저 업데이트한다.

## 읽는 순서

1. `00_project_overview.md`
   - 프로젝트 목표, 단계별 범위, 산출물을 정의한다.

2. `01_yuan_2008_analysis.md`
   - Yuan et al. 2008 논문에서 어떤 환경 가정을 가져오는지 정리한다.

3. `02_mdp_definition.md`
   - Phase 1 toy 환경의 state, action, reward, 종료 조건, 평가 지표를 정의한다.
   - 환경 구현이 가장 직접적으로 따라야 하는 명세다.

4. `03_harness_design.md`
   - config, train/evaluate 분리, metric 저장, baseline 비교 방식을 정의한다.
   - 학습 및 평가 코드가 따라야 하는 명세다.

5. `04_visualization_plan.md`
   - 학습 곡선, baseline 비교 그래프, 텍스트 replay, trajectory plot의 우선순위를 정의한다.

## AGENTS.md와의 관계

루트의 `AGENTS.md`는 프로젝트 운영 원칙이다. 이 폴더의 문서들은 그 원칙을 실제 구현 가능한 명세로 구체화한다.

관계는 다음과 같다.

```text
AGENTS.md
  -> 전체 작업 원칙, 변경 규칙, 고도화 순서

docs/00_project_overview.md
  -> 프로젝트 목표와 단계별 범위

docs/01_yuan_2008_analysis.md
  -> 논문 기반 근거

docs/02_mdp_definition.md
  -> 환경 구현 명세

docs/03_harness_design.md
  -> 실험 실행 및 평가 명세

docs/04_visualization_plan.md
  -> 결과 시각화 명세
```

