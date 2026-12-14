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
- 모듈 C 최종: **2단계** — k0_v2(전체 사진 pose, 딸기 검출) → 박스 위쪽 정사각형 크롭 384px → **k0crop_v1**(크롭 pose)로 K0·K1.
  안 보임 = 크롭 pose K0 신뢰도 < 0.92. `results/week12/c_train/final_model.json`, 근거 `results/week12/c_train/stage2/summary.md`
  (크롭 `tools/make_k0_crops.py`, 학습 `tools/train_stage2.py`, 평가 `eval/val_c_stage2.py` → `eval/stage2_report.py`).
  이전 최종 k0_v2 단독(임계값 0.76)은 `final_model_history.json`. 단일 모델 비교는 `eval/compare_c.py`.
  **테스트 최종 채점 완료(2026-11-22, 1회)**: `eval/test_c.py` → `results/week12/c_test/summary.md`
  (2단계 K0 보임 중앙값 0.069·PCK@0.1 66.7%, 안 보임 F1 0.843). 이 결과로 모델·임계값을 고치지 않는다
- 모듈 B: `modules/b_ripeness.py` (30/80% 유지, 익은 색 = 빨강 H≤15·≥160 + 주황 H16~20 + 옅은 분홍 S60~89, 어두운 갈색은 판단 불가).
  학습셋 절단점 라벨(완숙/x)로만 맞춤 → `eval/val_b.py`, `results/week12/b_train/summary.md`.
  11주차 규칙(빨강 H≤10·≥160 + 주황 H11~22, S≥80)은 비교 행으로만 둔다.
  **테스트 최종 채점 완료(2026-11-22, 1회)**: 완숙 정밀도 97.0%·재현율 81.4%(판단 불가로 완숙 11개 보류) → `results/week12/b_test/summary.md`.
  이 결과로 규칙을 고치지 않는다. 고치려면 학습셋으로 확인하고 새 사진으로 평가
- A→B 거르기 (12주차 발표에 포함): `modules/gate.py` (신뢰도·모양 → 버림. 가림 보류는 합성 실험 결과로 기본 꺼짐). 신뢰도 기준 **0.37**
  (`eval/tune_gate.py`, 검증셋에서 완숙 108/108 유지 + F1 최대 → `results/week12/gate/conf_threshold.json`, `summary.md`)
- 모듈 E 수확/보류 (**13주차 발표**): `modules/e_harvest.py` (A → 거르기 → B → 완숙만 C → 수확/보류/기다림/무시). 새 기준값 없음.
  (14주차에 D 가시율 단계가 기본으로 들어감 — 아래 "14주차" 참고. `eval/eval_e.py` 는 `vis_min=None` 으로 13주차 구성을 재현)
  C 크롭은 A 마스크 박스로 함(검증셋에서 k0_v2 박스와 차이 작음). 평가 `eval/eval_e.py`(검증 33장 = 절단점 라벨한 사진만),
  테스트 1회 완료 `--final-test` → `results/week12/e_harvest/summary.md` (수확 정밀도 97.4%, 수확 성공 58/76). 영상 통합은 아직
- 각도·가림 (**13주차 발표**, 모듈 D): 영상에서는 추적 ID별 익은 색 비율 중앙값 (`modules/view_fusion.py`, 5장 미만 '불확실'). 가시율 추정 `modules/d_visibility.py`(타원)는
  오차가 커서(0.12) 판정에 안 씀. 근거 `eval/sim_occlusion.py` → `results/week12/d_view/summary.md`, 방법론 `docs/view_occlusion_method.md`
  (14주차부터 가시율은 13주차 U-Net(합성 가림 오차 0.035)으로 계산해 판정에 씀 — 아래 "14주차")

## 14주차 (브랜치 `week14`, 2026-12-03 ~)
- **새 대화는 인수인계 `docs/week15_handoff.md`(2026-12-14, 최신 상태·남은 일·작업 방식)부터 읽는다**
- 깊이 카메라 사진(imanlab 495장)으로 E 평가: 절단점 평균 0.28cm, 가림 딸기 수확 성공 69.2%(수확 중) — summary 8절. 선행연구 1.98cm·58.1% 와는 조건이 달라 "좋아졌다"고 하지 않는다
- 계획 `docs/week14_plan.md` · **실험 결과는 `results/week14/summary.md` 에 한 일 순서대로 쌓는다**(발표·보고서는 여기서 옮김) · 발표 지시문 `docs/week14_slides_prompt.md` · 그림 `eval/w14_figs.py` → `results/week14/*.png`
- 바탕: 13주차 발표 현장 지적(녹취) — 손실이 더 내려갈 여지(교수님), ReduceLROnPlateau(조교님), "크롭=확대"는 틀린 말·타일링이 줄기를 잘랐다(교수님)
- 모듈 C 학습 방식 **선형 감소 200 epoch 채택** (2026-12-07 사용자 결정, 14주차 발표에 반영): 셋 중 오차 가장 낮음(0.054 vs 100 epoch 0.057, PCK@0.1 같음 70.1%) — 단 차이는 우연 범위(95% −0.011~+0.006)라 "좋아졌다"고 하지 않는다. 학습 시간 2배, 추론 시간 같음. 최종 모델은 아직 12주차 k0crop_v1(실제 120 epoch 설정 · 검증셋 best = 81 epoch · σ 기본값, `runs/pose/k0crop_v1/args.yaml`) → 최종 발표 전 200 epoch로 다시 학습할 것. ReduceLROnPlateau 는 처음 설정 나빠짐, 고친 설정 차이 없음 (`eval/w14_lr.py`, 학습 3-fold · 학습 사진 85% · 크롭 박스 = 12주차 k0_v2).
  주의: `optimizer=auto` 는 `lr0` 를 무시하고 AdamW 0.002 를 쓴다 → 학습률을 바꾸려면 `optimizer=AdamW` 명시
- 타일링: 줄기까지 100% 담는 704 타일(`eval/w14_tile.py`)은 크롭과 차이 없음 → 13주차 차이는 512 타일이 줄기를 잘라서. **크롭 유지**(더 빠름). "크롭하면 확대된다"는 표현을 쓰지 않는다
- 가시율 기준 **65%** (2026-12-12 사용자 결정 — 우리 데이터 F1 최대 구간 64~67% 의 가운데, `eval/w14_vis_opt.py`, summary 4-3. 우리 데이터로 고른 값이라 "좋아졌다"고 하지 않는다: 고르지 않은 fold 에서는 60% 와 결과 같음).
  이전 60% 는 Gené-Mola 외 2023 선례값(`docs/week14_visibility_precedents.md`), 14주차 발표·보고서·시연 영상은 60% 기준.
  `modules/e_harvest.py` 기본값: 가시율 < 65% → **'나중에'(later)**, 수확은 가시율 높은 순서. U-Net 가중치 `runs/w13_amodal_net/all.pt`(git 제외)는 `eval/w14_amodal_repro.py` 로 만든다
- 실제 가림 채점(사람이 윤곽 그리기)은 **하지 않기로 함**(2026-12-05) — 모듈 D 는 합성 가림 기준. 그린 27장은 `runs/w13_label_pack/labels/` 에 보관(지우지 않음)
- **사람 라벨링은 더 하지 않는다**(2026-12-05). 남은 실패는 대부분 사진 한 장에서 줄기가 안 보이는 경우(가시율 99% 딸기) → 개선 방향은 영상 여러 프레임 다시 보기(할지 검토 중)
- 채택 안 함: '애매' 줄기를 '안 보임'으로 학습(A1, 절단점 나빠짐)
- 테스트셋은 14주차에도 쓰지 않는다. 개선 결과는 학습 3-fold 기준

## 주차별 발표 공개 범위 (2026-11-23 결정 — 실제로 한 것보다 이 계획이 우선)
- **12주차 공개**: C 절단점(라벨링·학습·2단계·테스트), B 완숙 경계 개선·테스트·숙도 정답 사람 검수, A→B 거르기 기준(0.37).
  발표 프롬프트 `docs/week12_slides_prompt.md` (실제 발표 23장 구성에 맞춤)
- **13주차 공개**: D 가림 정도(타원 피팅 가시율 — 잎에 가린 부분 추정, 합성 가림 실험), E 수확 판단(수확·보류·기다림).
  12주차 슬라이드에는 '예정/다음 단계'로만 적고 결과·수치는 쓰지 않는다. 옮겨 쓸 초안은 프롬프트 파일 맨 아래 '13주차에 발표할 내용'
- 모듈 E는 테스트 1회 채점이 이미 끝났다(2026-11-22). 13주차에 **테스트를 다시 채점하지 않고** 이 수치를 그대로 쓴다.
  결과를 보고 기준을 고치지 않는다. D를 붙여 바꾸면 학습·검증셋으로 다시 정하고 새 사진으로 평가

## 받은 11주차 자료 (2026-11-22, `dataset/etc_data` → 풀어 둔 곳)
- 모듈 A 가중치: `runs/segment/strawdi_y11s_restore/weights/best.pt` (best.pt.part1~3 이어 붙임. YOLO11s-seg, 1024px, 11주차 v3 정답으로 학습,
  학습 기록 `runs/segment/strawdi_y11s_restore/results.csv`·`args.yaml`). 예측은 imgsz=1024, retina_masks=True
- 11주차 코드·결과 원본: `dataset/berrygood_code_results/` (git 제외, 읽기 전용 참고). 발표 그림·GIF: `dataset/week11_images/` (StrawDI 파생이라 git 제외)
- 숙도 정답(test 1,073개, Claude 판정 — **사람 판정 아님**): `labels/ripeness_test.csv` (원본 StrawDI_Db1 test 인스턴스 번호로 옮김,
  `tools/import_week11_ripeness.py`, 근거 파일 `labels/week11/`, 검증 `labels/week11/ripeness_import_check.json`).
  미숙 741 · 부분숙 127 · 완숙 199 · 판단 불가 6. 꽃 57개·아주 작은 2개는 정답 없음
  - **테스트셋 정답이다.** 규칙 고르기·임계값 정하기에 쓰지 않는다. 채점은 `eval/test_b.py --final-test`로 최종 1회만
    (결과 `results/week12/b_test/`, metrics.json 이 있으면 다시 안 돌아감 — 2026-11-22 채점 끝남)
  - 11주차는 이 test 셋을 11주차 규칙 채점에 이미 썼다 (정답 마스크 기준 정확도 95.1%, 완숙 재현율 86.4%)
  - 사람 검수(블라인드, 정답·점수는 고치지 않고 일치율만 보고): 표본 `tools/make_ripeness_review_sample.py` → `labels/ripeness_review_sample.csv`
    (A 단계별 무작위 90 · B 규칙/Claude 엇갈림+경계 60 · C 판단 불가 6 · D 반복 10, 화면 151개, 시드 2026),
    검수 `tools/ripeness_reviewer.py --reviewer <이름>` → `labels/ripeness_review_<이름>.csv`,
    집계 `tools/ripeness_review_summary.py` → `results/week12/ripeness_review/summary.md`. Claude 가 대신 검수하지 않는다 (같은 AI 라 검수가 아님)
- 아직 없는 것: 숙도 정답 학습·검증셋분. 필요하면 새로 만든다
