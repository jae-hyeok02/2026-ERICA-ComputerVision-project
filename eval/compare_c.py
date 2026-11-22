"""모듈 C 모델 비교·최종 선택 -> results/week12/c_train/{summary.md, final_model.json, k0_vis_threshold.json}

  python eval/compare_c.py                       # k0_v1, k0_v2 비교
  python eval/compare_c.py --runs k0_v1 k0_v2 k0_v3

각 run 은 먼저 `python eval/val_c.py --run <학습폴더> --out results/week12/c_train/<run>` 으로 평가해 둔다.
선택 기준(사전에 정함): 검증셋 K0 보임(visibility 2) 정규화 오차 중앙값이 가장 낮은 모델.
최종 모델의 '안 보임' 임계값을 k0_vis_threshold.json 에 복사해 테스트 평가 때 그대로 쓴다. 테스트셋은 채점하지 않는다.
"""
import argparse
import json
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))
from modules import c_rule as C  # noqa: E402
from val_c import TRAIN_CMD, TRAIN_CMD_USED  # noqa: E402

OUT = ROOT / "results" / "week12" / "c_train"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", default=["k0_v1", "k0_v2"])
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    out = Path(a.out)
    M = {r: json.loads((out / r / "val_c_metrics.json").read_text(encoding="utf-8")) for r in a.runs}
    params = json.loads((out / "rule_params.json").read_text(encoding="utf-8"))
    rules = M[a.runs[0]]["rules"]

    final = min(a.runs, key=lambda r: M[r]["pose"]["metrics"]["k0_v2"]["median"])
    fp = M[final]["pose"]
    th = json.loads((out / final / "k0_vis_threshold.json").read_text(encoding="utf-8"))
    th.update({"final_model": final, "selected_by": "검증셋 K0 보임(2) 정규화 오차 중앙값 최소",
               "selected_on": date.today().isoformat()})
    (out / "k0_vis_threshold.json").write_text(json.dumps(th, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "final_model.json").write_text(json.dumps(
        {"final_model": final, "weights": fp["weights_rel"], "k0_conf_threshold": th["k0_conf_threshold"],
         "criterion": "검증셋 K0 보임(2) 정규화 오차 중앙값 최소",
         "val_k0_v2_median": {r: M[r]["pose"]["metrics"]["k0_v2"]["median"] for r in a.runs}},
        ensure_ascii=False, indent=2), encoding="utf-8")

    L = ["# 모듈 C 절단점 추정 — 규칙 기준선 vs YOLO11-pose (검증셋)", "",
         f"- 작성일: {date.today().isoformat()}",
         "- 데이터: `data/k0_pose.yaml` (StrawDI_Db1_noflower 마스크 + `labels/k0_labels.csv`). "
         "K0 = 꽃받침 바로 위 과경(절단점), K1 = 꽃받침 중심",
         "- **테스트셋은 채점하지 않았다.** 검증셋 완숙 48개(K0 보임 22 · 애매 3 · 안 보임 23, K1 29개) 기준이라 표본이 작다. "
         "K0 보임은 1개 차이로 PCK가 약 4.5%p 움직인다.",
         "- 오차 = 점 사이 거리 ÷ √(정답 마스크 면적). PCK@0.1 = 오차 0.1 이하 비율",
         "", "## 최종 모델", "",
         f"- **{final}** (`{fp['weights_rel']}`) — 미리 정한 기준(검증셋 K0 보임 오차 중앙값 최소)으로 선택: "
         + ", ".join(f"{r} {M[r]['pose']['metrics']['k0_v2']['median']:.3f}" for r in a.runs),
         f"- '안 보임' 판정: K0 신뢰도 < **{th['k0_conf_threshold']:.2f}** (검증셋 안 보임 F1 {th['val']['f1']:.3f}). "
         "`k0_vis_threshold.json`에 기록, 테스트 평가 때 그대로 쓴다.",
         "", "## 검증셋 결과", ""]
    L += C.TABLE_HEAD + C.table_rows("R0 규칙", rules["R0"]) + C.table_rows("R1 규칙", rules["R1"])
    for r in a.runs:
        L += C.table_rows(f"pose {r}" + (" ★" if r == final else ""), M[r]["pose"]["metrics"])
    L += ["", "## pose 모델 비교", "",
          "| 모델 | 검출률 | 안 보임 임계값 | 안 보임 F1 | 정밀도 | 재현율 | best.pt epoch | pose 손실 가중치 | epochs / patience | Pose mAP50 (참고) |",
          "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in a.runs:
        p = M[r]["pose"]
        t, ti, ar, u = p["threshold"], p.get("train", {}), p.get("args", {}), p["ultra"]
        L.append(f"| {r}{' ★' if r == final else ''} | {p['n_matched']}/{p['n_rows']} ({100 * p['n_matched'] / p['n_rows']:.1f}%) | "
                 f"{t['t']:.2f} | {t['f1']:.3f} | {t['precision']:.3f} | {t['recall']:.3f} | "
                 f"{ti.get('best_pt_epoch', '-')} / {ti.get('epochs_run', '-')} | {ar.get('pose', '-')} | "
                 f"{ar.get('epochs', '-')} / {ar.get('patience', '-')} | {u['pose_map50']:.3f} |")
    L += ["",
          "- 검출률 분모는 완숙 라벨 48개. 두 모델 모두 놓친 딸기는 과경 안 보임 딸기라 K0·K1 오차 표의 대상(n)은 규칙과 같다."
          if all(M[r]["pose"]["metrics"]["k0_v2"]["n"] == rules["R0"]["k0_v2"]["n"] for r in a.runs) else
          "- 검출률 분모는 완숙 라벨 48개. pose 오차는 찾은 딸기로만 계산.",
          "- 안 보임 F1: K0 신뢰도가 임계값 미만이면 '안 보임'으로 판정했을 때 안 보임 클래스의 F1 (검증셋에서 최대가 되는 값).",
          "- 규칙(R0·R1)은 항상 점을 내므로 '안 보임'을 판정하지 못한다.",
          "- Ultralytics 내장 pose mAP는 OKS 시그마가 사람 관절용 기본값이라 참고용.",
          "", "## 해석", ""]
    lo, hi = sorted(a.runs, key=lambda r: M[r]["pose"]["metrics"]["k0_v2"]["median"])[:2] if len(a.runs) > 1 else (final, final)
    d_med = M[hi]["pose"]["metrics"]["k0_v2"]["median"] - M[lo]["pose"]["metrics"]["k0_v2"]["median"]
    L += [f"- pose는 두 규칙보다 K0·K1 모두 오차가 작다. 다만 K0 보임 PCK@0.1은 20%대로, 절단점은 아직 딸기 크기의 약 20% 오차가 흔하다.",
          f"- 모델 간 K0 보임 중앙값 차이는 {d_med:.3f}로 작고, 검증 22개 기준이라 우연일 수 있다. "
          "평균·검출률·안 보임 F1은 다른 쪽이 나은 항목도 있다 (위 표). 선택은 미리 정한 기준(중앙값)을 그대로 따랐다.",
          "", "## 규칙 기준선 설정", "",
          f"- R0: 박스 위쪽 가운데 = K1, K0 = 위로 β = {params['beta']} × 박스 높이",
          f"- R1: 마스크 긴 축 양 끝 중 주변 초록(꽃받침)이 많은 쪽 = K1, K0 = 바깥으로 α = {params['alpha']} × 과실 길이",
          f"- α·β는 학습셋 K0 보임 {params['fit_n_k0_v2']}개로만 맞춤 (검증셋 미사용)",
          "", "## 학습 명령", "",
          "- k0_v1: `project=runs/pose` 가 상대경로라 결과가 `runs/pose/runs/pose/k0_v1` 에 겹쳐 저장됐다.", "",
          "```powershell", TRAIN_CMD_USED, "```", "",
          "- **다음부터 쓸 명령** (k0_v2부터 적용) — project 를 절대경로로 주면 `runs/pose/<name>` 에 그대로 저장된다. "
          "새로 학습할 때마다 name 을 바꾸고, 설정을 바꾼 항목(예: k0_v2의 epochs 40 · patience 40 · pose 24)은 명령에 덧붙인다:", "",
          "```powershell", TRAIN_CMD, "```", "",
          "- 평가: `python eval/val_c.py --run runs/pose/<name> --out results/week12/c_train/<name>` → "
          "`python eval/compare_c.py --runs k0_v1 k0_v2 <name>`",
          "", "## 파일", "",
          "- `<run>/summary.md`, `<run>/val_c_metrics.json`, `<run>/val_c_per_instance.csv`, `<run>/k0_vis_threshold_curve.csv`: 모델별 상세",
          "- `final_model.json`, `k0_vis_threshold.json`: 최종 모델과 테스트 때 쓸 임계값",
          "- `rule_params.json`, `rule_grid_curve.csv`, `rule_val_metrics.json`: 규칙 기준선", ""]
    (out / "summary.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
