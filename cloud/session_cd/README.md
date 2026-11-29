# Isaac Lab 세션 C/D

RTX Linux 호스트의 저장소 루트에서 실행합니다. 세션 B의 설치 환경, 보정 파일,
변환된 모델을 재사용합니다. 파일이 없으면 `PSM_URDF`, `TOOL_LINK`,
`DVRK_MODEL_SHARE`를 지정합니다.

```bash
bash cloud/session_cd/run_all.sh --smoke
bash cloud/session_cd/run_all.sh --estimate
bash cloud/session_cd/run_all.sh
```

`--smoke`는 작은 학습과 평가를 별도 디렉터리에 저장합니다. `--estimate`는
2분간 처리량을 측정해 9개 작업의 예상 학습 시간을 출력합니다.
전체 실행은 완료된 단계를 건너뛰고 `outputs/session_cd/session_cd.tgz`를 생성합니다.
각 정책과 PID-Kalman은 네 영상 프로필에서 시드별로 각각 100 에피소드를 평가합니다.
