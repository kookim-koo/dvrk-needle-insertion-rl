# Colab에서 batch 13 실행

1. GitHub **Settings → Developer settings → Personal access tokens → Fine-grained tokens**에서
   만료 기간을 30일로 설정합니다. 소유자 `kookim-koo`와 저장소 `dVRK_needle_project`만
   선택하고 **Contents: Read-only** 권한을 부여합니다.
2. Colab의 **보안 비밀**(열쇠 아이콘)에 `GITHUB_TOKEN`을 추가하고 노트북 액세스를 켭니다.
3. 유료 Colab의 **런타임 유형 변경**에서 CPU, High-RAM, Python 3.11을 선택합니다.
   `train_batch13.ipynb`를 열고 위에서부터 실행합니다. 복제 셀의 `REF`는 GitHub에서
   접근 가능한 T-39 코드가 포함된 브랜치로 설정합니다.
4. 연결이 끊기면 새 런타임에서 위에서부터 실행합니다. 같은 런타임에서는 실행 셀을
   다시 실행합니다. 결과는 `MyDrive/dVRK_runs/batch13`에 남습니다. 완료 작업은
   건너뛰고 나머지 작업은 Session A의 완료 마커와 평가 CSV를 활용해 이어서 실행합니다.
   작업 실패 시 출력에 표시된 시드 폴더의 `run.log`를 확인합니다.
5. 학습이 성공하면 마지막 셀을 실행합니다. Drive의
   `MyDrive/dVRK_runs/batch13/colab_batch13.zip`을 내려받아 Mac의 저장소 내
   `outputs/colab/`에 넣고 압축을 풉니다.

Mac에서는 저장소 루트에서 학습 가상 환경의 Python으로 실행합니다.

```sh
python -m analysis.batch_runner --jobs mac --workers 4 --root outputs/mac
```

작업을 직접 지정하려면 `--jobs ppo_mlp:em,ppo_gru:us_fast` 형식을 사용합니다.
`--dry-run`으로 검증할 때는 실제 학습과 다른 `--root`를 지정합니다.
