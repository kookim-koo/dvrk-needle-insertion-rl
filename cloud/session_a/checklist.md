# 세션 A 실행 체크리스트

## A. Mac CPU에서 먼저 (seed 1개)

1. 저장소 루트에서 Python 3.11을 준비한다. macOS에서는 apt/CUDA 설치가 없다.
   `PYTHON=python3.11 cloud/session_a/setup.sh` (최초 다운로드 약 5–15분).
   기존 환경은 `SESSION_A_VENV=/path/to/venv`로 재사용한다.
   이후 모든 스크립트에 `PYTHON=/path/to/venv/bin/python`을 지정한다.
   setup은 GPU 이름(CUDA가 없으면 CPU)과 10초 환경 처리량을 출력한다.
2. `cloud/session_a/run_all.sh --dry-run --device cpu --seeds 1`
   8 조합 전체, 학습 16 transitions/조합, 조건별 1 episode, 양쪽 모드와
   ONNX 수치 검증까지 실행한다. 예상 약 2–8분, GPU 비용 0 USD.
   측정치는 아래 실행 기록을 참고한다. tiny 결과는 성능 주장에 사용하지 않는다.
3. 먼저 전체 크기(조합당 2M transitions)로 PPO와 SAC를 하나씩 실행해 시간을 잰다.
   `--only NAME[,NAME...]`으로 하나 이상의 조합을 선택한다. baseline은 계속 평가한다.
   ```bash
   time cloud/session_a/run_all.sh --only ppo_mlp --steps-scale 1 --seeds 1 --device cpu --out outputs/ppo_timing
   time cloud/session_a/run_all.sh --only sac_mlp --steps-scale 1 --seeds 1 --device cpu --out outputs/sac_timing
   ```
   이 Mac에서 PPO+MLP 학습 1M transitions는 43초로 측정되었다.
   따라서 2M 학습의 선형 예상은 약 86초이며, 평가·ONNX export 시간은 별도다.
   SAC 속도는 PPO 속도로 추정하지 말고 위 명령으로 직접 측정한다.
   각 실행의 전체 wall time과 `training.json`의 학습 시간을 따로 기록한다.
   이미 완료된 out을 재사용하면 건너뛰므로 최초 실행 시간을 사용한다.
4. 측정 시간이 허용 가능하면 Mac에서 8개 조합 모두 전체 크기로 실행한다.
   `time cloud/session_a/run_all.sh --steps-scale 1 --seeds 1 --device cpu --out outputs/mac_pilot`
   평가는 조건/모드당 100 episodes이며, seed는 0부터 N-1이다.
   예상 전체 시간은 `Σ(8개 조합의 학습+평가+export 시간) + baseline 평가 시간`이다.
   첫 MLP 측정만 있을 때의 초기 근사는 `4 × PPO_MLP 시간 + 4 × SAC_MLP 시간`이다.
   단일 조합 실행에도 baseline 평가가 포함되므로 이 근사에는 baseline 중복분이
   있으며, LSTM/GRU/Transformer의 추가 연산 비용은 반영되지 않는다.
   다른 encoder의 실제 조합 시간이 쌓이면 합산식을 갱신한다. Mac GPU 비용은 0 USD.

## B. RunPod 확장 실행

1. GPU 인스턴스(예: 시간당 **0.30 USD**인 임대 GPU)를 고르고 실제 표시 가격,
   스토리지 비용과 시작 시각을 기록한다. 이 가격은 예산 계산용 가정이며
   현재 판매 가격 보장이 아니다. Python 3.11/Linux 환경에서 저장소를 복제한다.
2. `cloud/session_a/setup.sh` 후 처리량과 CUDA 장치 이름을 확인한다.
3. 기본 `cloud/session_a/run_all.sh --seeds 1 --steps-scale 1 --device cuda`는
   8 × 2M = 16M transitions. 평가 100 episodes × 5조건 × 2모드/정책,
   baseline 4종은 각 조건/모드에 한 번(seed 0)만 평가한다.
   계획 예산: 학습+평가+export **4–8 GPU시간**, 0.30 USD/h에서 **1.20–2.40 USD**.
   환경 throughput에는 역전파 비용이 없으므로 이를 학습 속도로 간주하지 않는다.
   TODO(T-11): 실제 RunPod 학습 속도/비용은 인간의 첫 실행 후 기록한다.
4. 확대 예: `--seeds 3 --steps-scale 1` (Mac보다 steps 1000배, 3 seeds),
   예상 **12–24 GPU시간**, **3.60–7.20 USD**. 저장/전송 비용 여유를 포함해
   세션 A 지출 10 USD에서 중단하고 전체 35 USD 한도를 지킨다.
   첫 조합의 training.json wall_time_s와 경과 평가 시간을 보고 남은 시간을
   재산정한다. 예상 지출이 10 USD를 넘으면 Ctrl-C 후 축소 계획을 별도 out으로 실행한다.
5. `outputs/session_a/summary.md`의 PRIMARY RETRACT 표를 보고한다.
   success는 삽입 성공, full_success는 삽입 및 완전 회수 성공이다.
   REFERENCE no_retract 표도 보존한다. 숫자는 episode별 평균을 먼저 구하고
   seed별 평균 ± 표본 표준편차로 집계한다(단일 seed는 std=0).
   baseline은 반복 학습하지 않으며 seed 간 변동 추정 대상이 아니다.
   미관측 진입/타깃 오차는 NaN이다. error/damage는 mm, time은 s이다.
6. 중단 시 Ctrl-C, 같은 명령으로 재실행한다. 완료 학습·CSV·export 단위는 건너뛴다.
   중단된 학습은 해당 조합/seed를 처음부터 다시 실행한다. 설정 변경에는 새 --out이 필요하다.
   실행 중 다른 프로세스로 같은 out에 쓰지 않는다.
7. `cloud/session_a/collect.sh`로 CSV/표/ONNX/sidecar/검증/TensorBoard scalar를
   `outputs/session_a_results.tar.gz`에 모은다(체크포인트 제외).
   번들을 다운로드하고 PRIMARY/REFERENCE 표, 실제 경과 시간과 청구 비용을
   PR 또는 후속 댓글에 붙인 뒤 인스턴스를 종료하고 유료 볼륨도 확인한다.
   GPU 실측/실제 청구 확인은 인간의 acceptance 항목이다.

## 로컬 실행 기록

2026-11-14 Mac CPU 실측: 전체 8 조합 dry-run **35.07초** (user 32.69초,
sys 0.79초), seed 0, 16 transitions/조합, 평가 1 episode/조건/모드.
이는 설치 시간을 제외한 측정이며, 위 2–8분은 더 느린 노트북을 고려한 예상이다.

2026-11-16 Mac CPU 전체 크기 실측:
- PPO+MLP: 인간 측정 학습 1M transitions **43초** (2M 선형 예상 86초).
- SAC+MLP: `--only sac_mlp --steps-scale 1 --seeds 1 --device cpu --out outputs/sac_timing`.
  전체 명령 wall time **333.66초** (약 5분 34초), 900초 강제 제한 내 정상 종료.
  학습 2M transitions **250.50초**, 평균 **7,984 transitions/s**.
  전체 시간은 평가(100 episodes/조건/모드), ONNX export·동등성 검증과 baseline 평가를 포함한다.
  PPO 실측은 학습만의 시간이므로 위 전체 시간과 직접 합산하지 말고 같은 범위로 측정한다.

T-20: `run_all.sh --imaging optimistic,realistic` trains both imaging profiles
(8 configs plus CLI override). Each policy and baseline is evaluated under all
three imaging profiles and all motion conditions, with and without RETRACT.
Summary tables identify evaluation imaging and each policy's training imaging.
