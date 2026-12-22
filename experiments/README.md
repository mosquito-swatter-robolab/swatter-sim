# 실험을 골라 실행하기

침실의 로봇팔 제어와 판정 코드는 [swatter 패키지](../src/swatter/)에 있습니다. 이 폴더에는 그와 별도로 진행한 카메라, 비행, 냄새 반응, 착지 실험의 스크립트가 들어 있습니다. 아래 명령은 [기본 설치](../README.md)를 마친 후 저장소 최상위 폴더에서 실행합니다.

## 별도 데이터 없이 해 볼 수 있는 실험

| 질문 | 측정하는 값 | 코드 |
| --- | --- | --- |
| 모기가 멀어지면 몇 픽셀로 보일까? | 지름 3 mm 구의 투영 면적, 픽셀 경계에서의 최솟값과 최댓값 | [pixel_size.py](pixel_size.py) |
| 카메라 수를 늘리면 얼마나 느려질까? | 프레임 처리 시간의 중앙값과 95백분위수 | [render_throughput.py](render_throughput.py) |

두 실험의 입력과 계산을 작은 표본으로 확인하려면 다음 명령을 실행합니다. MuJoCo가 영상을 그릴 수 있는 OpenGL 환경이 필요합니다.

```sh
uv run --locked python -m pytest -q tests/experiments
```

전체 조건의 표가 필요하면 `uv run --locked python experiments/pixel_size.py` 또는 `uv run --locked python experiments/render_throughput.py`로 실행합니다. 후자는 해상도와 카메라 수를 바꿔 가며 각 조건에서 500프레임을 처리하므로 시간이 걸립니다.

## 별도 입력이 필요한 실험

- [초파리 냄새 조향](multiseed_dn.py)은 냄새 자극 기록과 신경망 데이터를 사용합니다. 신경 신호를 좌우로 구분할 수 있는지와 실제 비행 경로가 달라지는지를 따로 시험합니다.
- [착지 후 접촉 분석](diagnose_landed_fruit_feeding_12.py)과 [로그 용량 비교](lightlog_diagnose_01.py)는 실험 당시의 장면, 초기 상태, 실행 기록이 필요합니다. 원시 기록을 가진 경우에만 해당 시드의 결과를 대조할 수 있습니다.
- 일부 비행 실험은 `reports/upstream-odor-navigation/` 아래의 별도 소스와 학습된 정책을 불러옵니다. [설정 예시](../.env.template)에 적힌 경로에 파일이 자동으로 설치되지는 않습니다.
- [언어 모델을 이용한 비교 실험](llm_fly_control_02.py)은 OpenCode를 호출합니다. 신경망이 조향하는 실험과는 제어 주체가 다릅니다. 선택한 모델에 따라 입력이 외부로 전송될 수 있습니다. [Jev 연결 검사](../tools/jev_probe.py) 역시 `--send`를 지정하면 원격 요청이 발생합니다. 기본 설치와 테스트는 이 두 서비스를 사용하지 않습니다.

과거 실험에는 스크립트를 불러오자마자 실행되거나 결과 파일을 쓰는 코드가 있습니다. 개별 스크립트의 입력과 출력 경로를 먼저 확인하세요.
