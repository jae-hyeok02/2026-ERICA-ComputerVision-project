# 인수인계 — 14주차 발표 이후 ~ 최종 발표 준비 (2026-12-14)

새 대화·다른 PC 에서 이어받을 때 **이 파일 → `CLAUDE.md` → `results/week14/summary.md`(목차 + 4-3·6·7·8절)** 순서로 읽는다.
이전 인수인계 `docs/week14_handoff.md`(12-07 기준)의 "사용자 작업 방식"은 그대로 유효하다. 아래 4번에 최신판을 다시 적었다.

## 1. 지금 상태

- 브랜치 `week14` (main 은 12차 이전에 한 번 병합됨). 커밋은 사용자 요청 시에만, 이 브랜치에만
- 14주차 발표 PPT·보고서(hwp)·발표 대본은 끝남 — `다운로드 필요 파일/` (git 제외).
  대본 `14주차_발표대본_5조_베리굿.md` (18장, 장마다 "외울 한 문장"·"화면 단서", 예상 질문 Q1~Q14)
- 최종 발표 덱 초안 PDF: `다운로드 필요 파일/딸기 수확 자동화 — TEAM BERRY GOOD.pdf` (23쪽). 모듈별 지시문 `docs/final_{B,C,D,E}_slides_prompt.md`, 고칠 점 `docs/final_review_fix_prompt.md`
- 최종 발표 결과 사진: `results/week15/*_result_*.png` (`eval/w15_{b,c,d}_slide_fig.py`, 디자인은 `eval/fig_style.py` = 시연 영상과 같음)

## 2. 14주차 발표 뒤에 한 일 (자세한 건 summary 해당 절)

| 일 | 결과 | 기록 |
|---|---|---|
| 가시율 최적 기준 찾기 | F1 최대 구간 64~67% → **65% 채택**(12-12 사용자 결정). 고르지 않은 fold 에선 60% 와 결과 같음 → "좋아졌다" 아님 | summary 4-3, `eval/w14_vis_opt.py`, `modules/e_harvest.py` `VIS_MIN = 0.65` |
| 쇼츠 시연 영상 (@semi_farm) | 3개 클립 1080p, 0.5배속, 16:9 판 | summary 6절, `eval/w15_shorts_{screen,demo,169}.py`, 출력 `runs/w15_shorts/demo/`, `다운로드 필요 파일/쇼츠_시연영상/` |
| 줄기 다시 보기 (추적 ID) | 되살린 보류 딸기 **0개**, 판단 깜빡임만 줄어듦 → 기본 꺼짐, `--recheck` 옵션 | summary 7절, `modules/stem_recheck.py`, `eval/w15_recheck.py`, `results/week14/recheck.json` |
| 깊이 카메라 사진으로 E 평가 | 절단점 평균 **0.28cm**(3D 0.34cm), 수확 성공 89.6%, 가림 있음 69.2%(수확 중)·42.2%(딸기 중), 줄기 가림이 원인 | summary 8절, `eval/w15_rgbd_e.py`, `results/week15/rgbd_e.json` |

### 자주 받을 질문 (최신 답)
- **선행연구 1.98cm 보다 좋아졌나?** 숫자로는 0.28cm(약 1/7)지만 같은 조건 아님: 사진 위 점 차이를 딸기 거리(약 20cm)로 cm 환산, 로봇 동작·깊이 오차 빠짐, 정답 절단점 정의 다름, 카메라가 가까움(16~33cm).
  **1.98cm 의 출처가 저장소에 없다** — 사용자에게 논문을 받으면 측정 조건 확인. 발표 문구 예: "영상 단계 오차, 로봇 동작 오차 제외"
- **가림 수확 성공률 58.1%(He 외 2025, 팬 없이) 보다 좋아졌나?** 판단 불가. 분모가 '시도 중'이면 우리 69.2%(높음), '대상 딸기 중'이면 42.2%(낮음). 초록만 확인해 분모 모름. 야외 로봇 실험 vs 우리 사진 판정
- **크롭은 확대?** "크롭하면 확대된다"는 말은 쓰지 않는다. 크롭 = 딸기 주변을 잘라냄. 13주차 "키워서 크게 본다" 표현을 교수님이 지적한 것
- **0.062 / 0.057?** 타일(704) / 크롭 절단점 오차 중앙값, 딸기 크기(√마스크 면적) 대비. 512→704 는 타일에만 적용

## 3. 남은 일

| 할 일 | 상태 |
|---|---|
| 모듈 C 200 epoch 로 다시 학습 (12-07 채택, 아직 k0crop_v1) | 최종 발표 전. 학습 뒤 `python eval/w15_shorts_demo.py` 로 쇼츠 시연 다시 만들기 |
| 1.98cm·58.1% 원문 측정 조건 확인 | 사용자가 논문 주면 |
| `week14` → main 병합 | 팀 결정 |

## 4. 사용자 작업 방식 (꼭 지킬 것)

- 답은 **쉬운 한국어**, 숫자마다 한 줄 풀이. 확인 안 한 숫자·문헌은 쓰지 않는다. "좋아졌다"는 95% 구간이 0 을 넘을 때만, 우리 데이터로 고른 값이면 "좋아졌다"고 하지 않는다
- **PPT 는 고치지도, 고치자고 제안하지도 않는다** (12-12). 결정이 바뀌면 summary·CLAUDE.md 만 갱신
- 실험이 끝나면 `results/week14/summary.md` 에 같은 틀(조건 → 결과 표 → 한 줄 풀이 → 결론·한계 → 재현 명령)로 덧붙인다. 판정 규칙은 결과 보기 전에 스크립트 머리말·summary 에 먼저 적는다
- 테스트셋 다시 쓰지 않음. 사람 라벨링 더 하지 않음. `dataset/StrawDI_Db1` 은 읽기만. 사용자 파일은 덮어쓰지 말고 복사본
- 하던 일부터 끝낸다. 곁가지는 제안만. 결과가 애매하면 해석을 그림으로 확인하고, 틀린 해석은 바로잡았다고 밝힌다 (7절: "모델이 줄기를 못 본다" → 실제론 이미 딴 딸기)
- 시연 영상·GIF 안에는 딸기별 이름표만 (제목·출처 띠 없음). 결과 사진은 `eval/fig_style.py`. 차트 규칙은 메모리 `chart-style`
- 커밋·푸시는 요청할 때만, `week14` 에만, "n차" 형식 메시지 + `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`
- 오래 걸리는 작업은 백그라운드로 돌리고 몇 마디로 진행 상황을 알린다

## 5. 환경 메모 (이 PC)

- Python `.venv\Scripts\python.exe`, RTX 4060 Ti 8GB, Windows·PowerShell (한글 많은 `python -c` 는 파일로 써서 실행)
- ffmpeg: `.venv/Lib/site-packages/imageio_ffmpeg/binaries/ffmpeg-win-x86_64-v9.0.2.exe` (imageio-ffmpeg). yt-dlp 도 `.venv` 에 있음
- 영상 스크립트 하위 프로세스가 끝날 때 0xC0000005 로 죽어도 출력은 정상 → 종료 코드 대신 출력 json 존재로 확인
- 모듈 D U-Net `runs/w13_amodal_net/all.pt` ← `eval/w14_amodal_repro.py`
- 깊이 카메라 사진 `dataset/imanlab_rgbd/` (git 제외, CC-BY-NC-SA). 다시 받기: 저장소 zip 의 `annotations/dyson_annotations.zip` 을 `dataset/imanlab_rgbd/ann.zip` 으로 둔 뒤
  `python tools/get_imanlab_rgbd.py dataset/imanlab_rgbd/data 1` · `... 3` · `... 4` 를 동시에 (약 30분, 495장)
- 쇼츠 원본 `dataset/w15_shorts/` (list.txt 는 cp949), 1080p 원본 `hq/`. PDF 읽기는 `.venv` 에 pypdf 없음 → 임시 폴더에 `pip install --target`
- `results/week14/* - 복사본.png` 는 그림을 다시 그리기 전 사용자 원본 백업 (git 에 안 올림)
