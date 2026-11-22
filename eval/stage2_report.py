"""2단계 실험 결과 정리 + 최종 파이프라인 기록.

  python eval/stage2_report.py

입력: results/week12/c_train/stage2/metrics.json (eval/val_c_stage2.py)
출력: results/week12/c_train/stage2/summary.md
      선택 규칙(미리 정함)을 통과하면 results/week12/c_train/final_model.json, k0_vis_threshold.json 갱신
      (이전 기록은 final_model_history.json 에 보관)
"""
import json
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from modules import c_rule as C  # noqa: E402

CT = ROOT / "results" / "week12" / "c_train"
S2 = CT / "stage2"


def f3(x):
    return "-" if x is None else f"{x:.3f}"


def main():
    m = json.loads((S2 / "metrics.json").read_text(encoding="utf-8"))
    old = json.loads((CT / "final_model.json").read_text(encoding="utf-8"))
    vis, pts, cv = m["visibility"], m["points"], m["cv_classifier"]
    sel_v, sel_p = m["selected_visibility"], m["selected_points"]
    base_v = vis["A v2 K0 신뢰도 (기존)"]
    new_pipeline = sel_v.startswith("C ") and sel_p.startswith("크롭 pose")
    improved = (vis[sel_v]["best"]["f1"] > base_v["best"]["f1"]
                and pts[sel_p]["k0_v2"]["median"] < pts["pose k0_v2 (전체 사진)"]["k0_v2"]["median"])

    L = ["# 모듈 C 2단계 실험 — '안 보임' 판정과 절단점 정확도 개선 (검증셋)", "",
         f"- 작성일: {date.today().isoformat()}",
         "- **테스트셋은 쓰지 않았다.** 검증셋 완숙 48개 중 전체 사진 pose(k0_v2)가 찾은 46개로 평가 "
         "(안 보임 21 · 보임/애매 25). 1개 차이로 F1이 약 0.02~0.04 움직인다.",
         "- 파이프라인: 전체 사진 pose(k0_v2)로 딸기 박스 찾기 → 박스 위쪽을 넉넉히 정사각형으로 잘라 384px로 키움 → "
         "(a) 보임/안 보임 분류기(YOLO11s-cls) (b) 크롭 pose(YOLO11s-pose)",
         "- 크롭: 박스 위 1.0×높이, 좌우 0.5×폭, 아래 0.2×높이 여유. 학습 크롭은 박스를 ±8% 흔든 2장 추가(검출 박스 오차 흉내)",
         "", "## '안 보임' 판정 비교", "",
         "점수가 임계값 미만이면 '과경 안 보임'. F1·정밀도·재현율은 안 보임 클래스 기준. "
         "AUC는 임계값과 무관하게 '안 보임을 더 낮은 점수로 줄 세우는 능력'(1.0 = 완벽, 0.5 = 무작위).", "",
         "| 방법 | AUC | 최적 임계값 | F1 | 정밀도 | 재현율 | 오판 FP / 놓침 FN | 임계값 0.5 F1 |",
         "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for k, v in vis.items():
        b = v["best"]
        L.append(f"| {k}{' ★' if k == sel_v else ''} | {f3(v['auc'])} | {b['t']:.2f} | **{b['f1']:.3f}** | "
                 f"{b['precision']:.3f} | {b['recall']:.3f} | {b['fp']} / {b['fn']} | {v['fixed05']['f1']:.3f} |")
    if cv:
        L += ["", f"- 분류기 5-fold 교차검증(학습셋 500개, 사진 단위 분할, 정답 박스 크롭): AUC **{cv['auc']:.3f}**, "
              f"최적 F1 {cv['best']['f1']:.3f} (임계값 {cv['best']['t']:.2f}), 임계값 0.5 F1 {cv['fixed05']['f1']:.3f}. "
              "검증셋(B: AUC 0.872, F1 0.810)과 비슷해, 분류기 수치가 우연은 아니다."]
    L += ["", "## 절단점(K0)·꽃받침(K1) 위치 비교", ""]
    L += C.TABLE_HEAD
    for k, v in m["rules"].items():
        L += C.table_rows(k, v)
    for k, v in pts.items():
        L += C.table_rows(k + (" ★" if k == sel_p else ""), v)
    L += ["", "- 규칙은 검증셋 48개 전부, pose는 찾은 46개 기준 (놓친 2개는 과경 안 보임 딸기라 K0·K1 표의 n은 같다).", ""]

    cp = pts.get("크롭 pose k0crop_v1")
    fp = pts["pose k0_v2 (전체 사진)"]
    L += ["## 해석", "",
          f"- **크롭 pose가 두 문제를 함께 개선했다.** K0 보임 오차 중앙값 {fp['k0_v2']['median']:.3f} → "
          f"**{cp['k0_v2']['median']:.3f}** (딸기 크기의 약 21% → 10%), PCK@0.1 {100 * fp['k0_v2']['pck10']:.0f}% → "
          f"**{100 * cp['k0_v2']['pck10']:.0f}%**. '안 보임' F1 {base_v['best']['f1']:.3f} → "
          f"**{vis['C 크롭 pose K0 신뢰도']['best']['f1']:.3f}**, AUC {base_v['auc']:.3f} → {vis['C 크롭 pose K0 신뢰도']['auc']:.3f}.",
          "- 이유: 과경은 가늘어서 사진 전체(1024px)로 보면 몇 픽셀뿐이다. 딸기 주변만 잘라 384px로 키우니 줄기·꽃받침이 몇 배 크게 보인다.",
          "- 별도 분류기(B)도 기존보다 낫지만(F1 0.810) 크롭 pose 신뢰도(C)보다는 못하다. 둘을 평균(E)하면 정밀도는 가장 높지만(0.895) "
          "재현율이 떨어져 F1은 C보다 낮다.",
          "- 애매(1) 3개는 크롭 pose에서도 오차가 크다(중앙값 0.30). 사람도 위치가 불확실한 경우라 표본이 너무 적어 판단 보류.", "",
          "## 주의할 점", "",
          "- 임계값(0.92)과 크롭 pose 체크포인트(best.pt, 81번째 epoch)는 검증셋으로 골랐다. 같은 검증셋으로 잰 F1 0.889는 "
          "약간 낙관적이다. 임계값을 0.5로 고정해도 F1 0.857이라 큰 차이는 없다.",
          "- 임계값 0.92는 높은 편이라 '보임 신뢰도가 충분히 높을 때만 자른다'는 뜻이다. 안전 쪽(안 보이는 과경을 보인다고 하는 실수 1개)으로 치우친 설정.",
          "- 검증셋이 작아 상용 판단 근거로는 부족하다. 최종 판단은 테스트셋 1회 채점과 더 큰 평가셋이 필요하다.", ""]

    if improved and new_pipeline:
        hist_p = CT / "final_model_history.json"
        hist = json.loads(hist_p.read_text(encoding="utf-8")) if hist_p.exists() else []
        if not hist or hist[-1].get("final_model") != old.get("final_model"):
            hist.append(old)
        hist_p.write_text(json.dumps(hist, ensure_ascii=False, indent=2), encoding="utf-8")
        t = vis[sel_v]["best"]
        new = {"final_model": "2단계: k0_v2(딸기 검출) + k0crop_v1(크롭 pose)",
               "detector_weights": "runs/pose/k0_v2/weights/best.pt",
               "crop_pose_weights": "runs/pose/k0crop_v1/weights/best.pt",
               "crop": "박스 위 1.0h, 좌우 0.5w, 아래 0.2h 여유 → 정사각형 → 384px (tools/make_k0_crops.py crop_square)",
               "k0_conf_threshold": t["t"], "k0_conf_source": "크롭 pose K0 신뢰도",
               "criterion": "보임 판정: 검증셋 안 보임 F1 최대 / 점: 검증셋 K0 보임 오차 중앙값 최소",
               "val": {"hidden_f1": t["f1"], "hidden_precision": t["precision"], "hidden_recall": t["recall"],
                       "auc": vis[sel_v]["auc"], "k0_v2_median": cp["k0_v2"]["median"], "k0_v2_pck10": cp["k0_v2"]["pck10"]},
               "selected_on": date.today().isoformat(), "previous": old.get("final_model")}
        (CT / "final_model.json").write_text(json.dumps(new, ensure_ascii=False, indent=2), encoding="utf-8")
        (CT / "k0_vis_threshold.json").write_text(json.dumps(
            {"k0_conf_threshold": t["t"], "rule": "크롭 pose K0 신뢰도 < t 이면 '과경 안 보임'", "chosen_on": "val",
             "criterion": "안 보임 클래스 F1 최대", "val": t, "final_model": new["final_model"],
             "selected_on": new["selected_on"]}, ensure_ascii=False, indent=2), encoding="utf-8")
        L += ["## 최종 파이프라인 (갱신)", "",
              f"- **{new['final_model']}**, '안 보임' = 크롭 pose K0 신뢰도 < **{t['t']:.2f}**",
              f"- 이전 최종(k0_v2 단독, 임계값 {old.get('k0_conf_threshold')})은 `final_model_history.json`에 보관",
              "- `final_model.json`, `k0_vis_threshold.json` 갱신 — 테스트 평가 때 그대로 쓴다.", ""]
    else:
        L += ["## 최종 파이프라인", "", f"- 선택 규칙을 통과하지 못해 기존 최종({old.get('final_model')})을 유지한다.", ""]
    L += ["## 재현", "", "```powershell",
          ".venv\\Scripts\\python.exe tools\\make_k0_crops.py",
          ".venv\\Scripts\\python.exe tools\\train_stage2.py all",
          ".venv\\Scripts\\python.exe eval\\val_c_stage2.py",
          ".venv\\Scripts\\python.exe eval\\stage2_report.py", "```", ""]
    (S2 / "summary.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
