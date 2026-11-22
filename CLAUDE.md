# 2026-ERICA 컴퓨터비전 팀프로젝트 (5조 베리굿)

딸기 수확 로봇용 비전: A 딸기 분할 → B 숙도 판별 → C 절단점 추정 → D 가림 정도 → E 수확 판단.

- Python: `.venv\Scripts\python.exe`
- 원본 데이터 `dataset/StrawDI_Db1`은 절대 수정·삭제하지 않는다 (읽기만).

## 참고 자료
- `docs/week11_summary.md` — 11주차 발표·보고서 핵심 (모듈 A·B 결과, 숙도 판정 기준표, 절단점 기준, 평가 원칙, 12주차 계획).
  기준이 헷갈리면 이 파일을 먼저 본다. 원본: `docs/week11_slides.pptx`, `docs/week11_report.pdf` (git 제외)
- `labels/flower_thresholds.md` — 꽃 후보 추출 기준값과 근거

## 11주차와 지금 환경의 차이

### 그대로 따를 것
- 절단점(K0): 꽃받침 바로 위 과경에 찍는다. 과경이 안 보이면 '안 보임'으로 따로 표시하고 억지로 찍지 않는다
- 숙도 기준표: 익은 색(빨강+주황) 비율 30% 미만 미숙 / 30~80% 부분숙 / 80% 이상 완숙.
  사람 판정 시 익은 색 = 빨강·주황·분홍(옅은 분홍 포함), 꽃받침 아래 흰 띠가 과실 높이 1/5 이하면 완숙
- 테스트셋은 규칙/모델을 확정한 뒤 한 번만 채점한다. 채점 결과를 보고 규칙을 고치지 않는다
- 결과는 쉬운 말로 정리한다 (지표마다 한 줄 풀이, 채택 안 한 시도와 이유도 남김)
- 발표·보고서 형식은 11주차를 따른다 (`docs/week11_summary.md`의 "결과 정리 방식")

### 다른 점
- 정답 라벨: 11주차 v2 정답(꽃 833개 제거 + 조각 1,145개 병합) 대신 **원본 StrawDI_Db1 + 꽃 정리본 `dataset/StrawDI_Db1_noflower`** 를 쓴다.
  - 꽃 후보 3,616개(`labels/flower_candidates.csv`) **전체를 검수 없이 자동 제외**(배경 0)했다. 꽃/덜 익은 딸기 구분 안 함.
    안전장치: 빨강~주황 비율 0.3 이상은 유지 (해당 0개). 만드는 법: `tools/make_clean_labels.py`, 결과: `results/week12/flower_clean/summary.md`
  - 덜 익은 딸기 일부가 함께 빠졌으므로 이 정리본은 **완숙 딸기 절단점(pose) 학습 전용**이다. 분할·숙도 평가 정답으로 쓰지 않는다
  - 조각난 딸기 병합은 하지 않았으므로 11주차 수치(Mask mAP50 0.981 등)와 직접 비교하지 않는다
  - `tools/flower_reviewer.py`(사람 검수 도구)는 쓰지 않는다
- 절단점 라벨링·pose 학습 사진: `labels/pose_train_images.csv` (완숙 후보가 1개 이상 있는 학습셋 사진 358장,
  완숙 후보(빨강~주황 ≥ 0.6) 551개, 시드 0 고정, `tools/select_pose_images.py`) + `dataset/StrawDI_Db1_noflower` 라벨. 목록을 임의로 바꾸지 않는다
- 절단점 라벨링 도구: 대상 `labels/k0_targets.csv`(`tools/make_k0_targets.py`), 라벨러 `tools/k0_labeler.py` → `labels/k0_labels.csv`,
  YOLO pose 변환 `tools/k0_to_yolo_pose.py` → `dataset/k0_pose`, `data/k0_pose.yaml`, 집계 `tools/k0_summary.py`.
  점: K0 = 절단점(과경), K1 = 꽃받침 중심(선택). visibility 2 보임 / 1 애매 / 0 안 보임(좌표 0,0)
- 모듈 C: 규칙 기준선 `modules/c_rule.py`(R0·R1, α·β는 학습셋으로만 맞춤), 검증 `eval/val_c.py` → `results/week12/c_train/`.
  '안 보임' 임계값은 검증셋에서 정해 `k0_vis_threshold.json`에 기록하고 테스트 때 그대로 쓴다. 테스트셋은 최종 1회만 채점
- 모듈 C 최종 모델: **k0_v2** (`runs/pose/k0_v2/weights/best.pt`, 검증 K0 보임 오차 중앙값 기준 선택), 안 보임 임계값 K0 신뢰도 < 0.76.
  `results/week12/c_train/final_model.json`. 모델 비교는 `eval/compare_c.py`
- 아직 없는 것 (나중에 추가 예정): 모듈 A 학습 가중치, 모듈 B 코드, 숙도 정답 1,073개.
  필요하면 새로 만들거나 추가될 때까지 기다린다 — 11주차 결과가 있다고 가정하지 않는다
