# 모듈 C 절단점 추정 — 규칙 기준선 vs YOLO11-pose (검증셋)

> **갱신:** 최종 파이프라인이 2단계(k0_v2 검출 + k0crop_v1 크롭 pose, 안 보임 임계값 0.92)로 바뀌었다. 근거는 `stage2/summary.md`. 아래는 단일 모델(k0_v1·k0_v2) 비교 기록이다.

- 작성일: 2026-11-22
- 데이터: `data/k0_pose.yaml` (StrawDI_Db1_noflower 마스크 + `labels/k0_labels.csv`). K0 = 꽃받침 바로 위 과경(절단점), K1 = 꽃받침 중심
- **테스트셋은 채점하지 않았다.** 검증셋 완숙 48개(K0 보임 22 · 애매 3 · 안 보임 23, K1 29개) 기준이라 표본이 작다. K0 보임은 1개 차이로 PCK가 약 4.5%p 움직인다.
- 오차 = 점 사이 거리 ÷ √(정답 마스크 면적). PCK@0.1 = 오차 0.1 이하 비율

## 최종 모델

- **k0_v2** (`runs/pose/k0_v2/weights/best.pt`) — 미리 정한 기준(검증셋 K0 보임 오차 중앙값 최소)으로 선택: k0_v1 0.225, k0_v2 0.206
- '안 보임' 판정: K0 신뢰도 < **0.76** (검증셋 안 보임 F1 0.764). `k0_vis_threshold.json`에 기록, 테스트 평가 때 그대로 쓴다.

## 검증셋 결과

| 방법 | 대상 | n | 평균 오차 | 중앙값 | PCK@0.1 | PCK@0.2 |
|---|---|---:|---:|---:|---:|---:|
| R0 규칙 | K0 보임(2) | 22 | 0.303 | 0.293 | 18.2% | 36.4% |
| R0 규칙 | K0 애매(1) | 3 | 0.594 | 0.402 | 0.0% | 0.0% |
| R0 규칙 | K0 보임+애매 | 25 | 0.338 | 0.321 | 16.0% | 32.0% |
| R0 규칙 | K1 꽃받침 | 29 | 0.169 | 0.113 | 44.8% | 79.3% |
| R1 규칙 | K0 보임(2) | 22 | 0.351 | 0.283 | 4.5% | 31.8% |
| R1 규칙 | K0 애매(1) | 3 | 0.971 | 0.401 | 0.0% | 0.0% |
| R1 규칙 | K0 보임+애매 | 25 | 0.426 | 0.299 | 4.0% | 28.0% |
| R1 규칙 | K1 꽃받침 | 29 | 0.227 | 0.071 | 55.2% | 72.4% |
| pose k0_v1 | K0 보임(2) | 22 | 0.213 | 0.225 | 22.7% | 40.9% |
| pose k0_v1 | K0 애매(1) | 3 | 0.284 | 0.322 | 0.0% | 33.3% |
| pose k0_v1 | K0 보임+애매 | 25 | 0.221 | 0.229 | 20.0% | 40.0% |
| pose k0_v1 | K1 꽃받침 | 29 | 0.096 | 0.087 | 69.0% | 89.7% |
| pose k0_v2 ★ | K0 보임(2) | 22 | 0.221 | 0.206 | 22.7% | 45.5% |
| pose k0_v2 ★ | K0 애매(1) | 3 | 0.244 | 0.247 | 0.0% | 33.3% |
| pose k0_v2 ★ | K0 보임+애매 | 25 | 0.224 | 0.210 | 20.0% | 44.0% |
| pose k0_v2 ★ | K1 꽃받침 | 29 | 0.077 | 0.063 | 69.0% | 93.1% |

## pose 모델 비교

| 모델 | 검출률 | 안 보임 임계값 | 안 보임 F1 | 정밀도 | 재현율 | best.pt epoch | pose 손실 가중치 | epochs / patience | Pose mAP50 (참고) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| k0_v1 | 47/48 (97.9%) | 0.86 | 0.792 | 0.677 | 0.955 | 82 / 100 | 12.0 | 100 / 30 | 0.138 |
| k0_v2 ★ | 46/48 (95.8%) | 0.76 | 0.764 | 0.618 | 1.000 | 38 / 40 | 24 | 40 / 40 | 0.157 |

- 검출률 분모는 완숙 라벨 48개. 두 모델 모두 놓친 딸기는 과경 안 보임 딸기라 K0·K1 오차 표의 대상(n)은 규칙과 같다.
- 안 보임 F1: K0 신뢰도가 임계값 미만이면 '안 보임'으로 판정했을 때 안 보임 클래스의 F1 (검증셋에서 최대가 되는 값).
- 규칙(R0·R1)은 항상 점을 내므로 '안 보임'을 판정하지 못한다.
- Ultralytics 내장 pose mAP는 OKS 시그마가 사람 관절용 기본값이라 참고용.

## 해석

- pose는 두 규칙보다 K0·K1 모두 오차가 작다. 다만 K0 보임 PCK@0.1은 20%대로, 절단점은 아직 딸기 크기의 약 20% 오차가 흔하다.
- 모델 간 K0 보임 중앙값 차이는 0.019로 작고, 검증 22개 기준이라 우연일 수 있다. 평균·검출률·안 보임 F1은 다른 쪽이 나은 항목도 있다 (위 표). 선택은 미리 정한 기준(중앙값)을 그대로 따랐다.

## 규칙 기준선 설정

- R0: 박스 위쪽 가운데 = K1, K0 = 위로 β = 0.35 × 박스 높이
- R1: 마스크 긴 축 양 끝 중 주변 초록(꽃받침)이 많은 쪽 = K1, K0 = 바깥으로 α = 0.33 × 과실 길이
- α·β는 학습셋 K0 보임 221개로만 맞춤 (검증셋 미사용)

## 학습 명령

- k0_v1: `project=runs/pose` 가 상대경로라 결과가 `runs/pose/runs/pose/k0_v1` 에 겹쳐 저장됐다.

```powershell
.venv\Scripts\yolo.exe pose train model=yolo11s-pose.pt data=data/k0_pose.yaml imgsz=1024 epochs=100 patience=30 batch=6 flipud=0 fliplr=0.5 hsv_h=0 hsv_s=0 project=runs/pose name=k0_v1 device=0
```

- **다음부터 쓸 명령** (k0_v2부터 적용) — project 를 절대경로로 주면 `runs/pose/<name>` 에 그대로 저장된다. 새로 학습할 때마다 name 을 바꾸고, 설정을 바꾼 항목(예: k0_v2의 epochs 40 · patience 40 · pose 24)은 명령에 덧붙인다:

```powershell
.venv\Scripts\yolo.exe pose train model=yolo11s-pose.pt data=data/k0_pose.yaml imgsz=1024 epochs=100 patience=30 batch=6 flipud=0 fliplr=0.5 hsv_h=0 hsv_s=0 project="$PWD\runs\pose" name=k0_v2 exist_ok=False device=0
```

- 평가: `python eval/val_c.py --run runs/pose/<name> --out results/week12/c_train/<name>` → `python eval/compare_c.py --runs k0_v1 k0_v2 <name>`

## 파일

- `<run>/summary.md`, `<run>/val_c_metrics.json`, `<run>/val_c_per_instance.csv`, `<run>/k0_vis_threshold_curve.csv`: 모델별 상세
- `final_model.json`, `k0_vis_threshold.json`: 최종 모델과 테스트 때 쓸 임계값
- `rule_params.json`, `rule_grid_curve.csv`, `rule_val_metrics.json`: 규칙 기준선
