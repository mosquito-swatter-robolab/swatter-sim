# swatter-sim

**침대 주변으로 모기가 날아오면 로봇팔이 먼저 잡을 수 있을까?**

현재 방은 가로·세로 6 m, 천장 높이 2.2 m입니다. 아래는 MuJoCo에서 네 팔을 차례로 움직여 본 **G 배치**입니다. 침대를 중심으로 각 팔이 어느 쪽에서 접근하는지 볼 수 있습니다.

[![MuJoCo로 재생한 6 m 침실 G 배치. 녹색 이불이 덮인 침대와 누운 사람, 독립 받침대에 설치된 로봇팔 네 대](media/bedroom-6m-g.png)](https://mosquito-swatter-robolab.github.io/experiment-viewer/?experiment=bedroom-6m-g-environment)

[6 m 침실 재생 보기](https://mosquito-swatter-robolab.github.io/experiment-viewer/?experiment=bedroom-6m-g-environment) · [실험 뷰어](https://mosquito-swatter-robolab.github.io/experiment-viewer/) · [설계와 시험 기록](https://github.com/mosquito-swatter-robolab/docs)

## 처음에는 얼마나 잡았을까?

[이 저장소의 침실 예제](src/swatter/sim/bedroom_demo.py)는 초기 **4 × 4 m, 천장 높이 2.7 m** 장면입니다. 지름 3 mm의 구를 모기로 가정하고, 같은 초기 위치와 속도에서 장치가 없을 때, 포충등을 켰을 때, 로봇팔을 설치했을 때를 비교했습니다.

초기 네 팔 배치로 100번 시험했을 때 로봇팔이 모기를 먼저 잡은 경우는 **35번**, 모기가 침대 주변 보호 구역에 먼저 들어간 경우는 **36번**이었습니다. 나머지 29번은 5초 동안 어느 쪽도 일어나지 않아 미결로 남겼습니다.

[4 m 방에서 한 사례를 네 시점으로 보기](https://mosquito-swatter-robolab.github.io/experiment-viewer/?experiment=bedroom-four-arm-410042) · [100개 초기 조건의 결과표](https://github.com/mosquito-swatter-robolab/docs/blob/main/evidence/README.md)

6 m 방은 배치와 센서 조건이 달라 별도로 시험합니다. 모든 결과는 가상 환경에서 얻었으며 실제 로봇의 성능이나 사람 주변에서의 안전을 검증하지 않았습니다.

## 내 컴퓨터에서 확인하기

[uv](https://docs.astral.sh/uv/)로 Python 3.12 환경과 의존성을 설치합니다. 기본 예제에는 별도 데이터나 API 키가 필요 없습니다.

```sh
git clone https://github.com/mosquito-swatter-robolab/swatter-sim.git
cd swatter-sim
uv sync --locked --python 3.12
```

먼저 창을 띄우지 않고 네 팔 장면을 불러옵니다. `24 2`가 출력되면 로봇팔 네 대에 관절 구동기 여섯 개씩과 카메라 두 대가 구성된 것입니다.

```sh
uv run --locked python -c "from swatter.sim.bedroom_demo import build_bedroom_scene; model, data = build_bedroom_scene(arm_count=4); print(model.nu, model.ncam)"
```

같은 장면을 구성하는 코드와 네 팔 각각의 초기 명령을 검사할 수 있습니다.

```sh
uv run --locked python -m pytest -q tests/test_bedroom_four_arm.py
```

## 코드에서 살펴볼 질문

| 궁금한 점 | 시작할 곳 |
| --- | --- |
| 카메라와 팔은 어디에 있고, 관측이 늦으면 어떻게 움직일까? | [침실 배치와 제어](src/swatter/sim/bedroom_demo.py) |
| 한 픽셀보다 작은 표적은 영상에 어떻게 나타날까? | [거리·화각별 투영 크기](experiments/pixel_size.py) |
| 두 시점 사이에 채가 표적을 지나치면 어떻게 판정할까? | [접촉 판정](src/swatter/eval/hit.py)과 [대조 시험](tests/eval/test_hit_differential.py) |
| 모기 몸체와 날개의 형태는 어디서 왔을까? | [모델 치수·질량과 원자료](src/swatter/assets/anopheles_coluzzii/README.md) |
| 저장한 관절 위치를 다시 볼 수 있을까? | [MuJoCo 재생 도구](tools/mj_viewer.py) |

## 테스트와 재현 범위

```sh
uv run --locked python -m pytest -m "not slow and not mc" -rs
```

위 명령은 장시간 시험과 몬테카를로 시험을 제외합니다. 카메라 검사는 OpenGL 환경을 사용합니다. 기록 대조에 필요한 원본 상태 로그나 외부 장면이 없으면 해당 시험은 건너뜁니다. [공개 장면 자료](https://github.com/mosquito-swatter-robolab/docs/tree/main/scenes)까지 시험하려면 이 저장소 옆에 문서 저장소를 `docs`로 복제하거나 `SWATTER_DOCS_DIR`에 해당 저장소의 경로를 지정하세요.

[실험 스크립트](experiments/README.md)와 [분석 도구](tools/)에는 과거의 초파리 비행·착지 실험도 있습니다. 개별 실험에 쓰인 `reports/`의 녹화와 원시 로그, Flybody 정책·신경망 가중치는 배포본에 포함되지 않습니다. 일부 스크립트는 별도로 준비한 데이터와 TensorFlow, SciPy, Pillow, FFmpeg 등을 사용합니다. 외부 서비스 호출이 필요한 도구는 [선택 설정 예시](.env.template)를 참고하세요.

저장소 전체를 검사하는 [`tools/gate.py`](tools/gate.py)는 과거 실험·분석 스크립트의 정적 검사에서 중단됩니다. 위의 pytest 명령으로 기능 테스트를 독립적으로 실행할 수 있습니다.

## 출처와 이용 조건

로봇과 곤충 모델의 원본, 수정 내역, 라이선스는 [외부 자료 목록](THIRD_PARTY_NOTICES.md)에 정리했습니다. 자체 작성 코드의 이용 조건은 [LICENSE](LICENSE)를 확인하세요.
