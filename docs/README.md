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

## 문서와 구현의 관계

이 폴더의 문서는 README보다 더 자세한 설계 기록이다. README가 교수님과 팀원이
처음 읽는 요약 문서라면, `docs/`는 구현 의사결정과 단계별 확장 계획을 남기는
작업 문서다.

관계는 다음과 같다.

```text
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
