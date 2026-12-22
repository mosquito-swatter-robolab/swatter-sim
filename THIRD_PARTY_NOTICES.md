# 외부 모델과 자료의 출처

## Universal Robots UR10e와 UR5e

[MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/370c43965323c0944b433b202aac5058b5f907a9)의 두 모델을 사용합니다. 저작권 표기는 두 모델 모두 ROS Industrial Consortium이며, 각 디렉터리에 BSD 3-Clause 라이선스 원문이 있습니다.

- **UR10e** · [원본](https://github.com/google-deepmind/mujoco_menagerie/tree/370c43965323c0944b433b202aac5058b5f907a9/universal_robots_ur10e)의 XML과 메시 파일을 [그대로 포함](src/swatter/assets/menagerie_ur10e/)합니다. 받침대, 채, 침실과 카메라는 [침실 장면 코드](src/swatter/sim/bedroom_demo.py)에서 추가합니다. [라이선스](src/swatter/assets/menagerie_ur10e/LICENSE)
- **UR5e** · [원본](https://github.com/google-deepmind/mujoco_menagerie/blob/370c43965323c0944b433b202aac5058b5f907a9/universal_robots_ur5e/ur5e.xml)에서 외부 메시 의존성을 제거한 [시험용 XML](tests/fixtures/menagerie_ur5e/ur5e.xml)을 사용합니다. [라이선스](tests/fixtures/menagerie_ur5e/LICENSE)

## myCobot 280 M5

Elephant Robotics의 [mycobot_ros URDF](https://github.com/elephantrobotics/mycobot_ros/blob/c0d6fbe8f7d9b18b46a9fcb0b041e5bc2d66196b/mycobot_description/urdf/mycobot_280_m5/mycobot_280_m5.urdf)를 바탕으로 [MuJoCo 모델](src/swatter/assets/mycobot_280_m5.xml)을 만들었습니다. 메시 대신 단순 도형을 사용하고 시뮬레이션용 구동기와 접촉 조건을 적용했습니다.

[BSD 3-Clause 원문](src/swatter/assets/mycobot_280_m5.LICENSE)의 저작권자 칸에 있는 `[fullname]`은 [해당 리비전의 표기](https://github.com/elephantrobotics/mycobot_ros/blob/c0d6fbe8f7d9b18b46a9fcb0b041e5bc2d66196b/LICENSE)를 유지한 것입니다.

## Anopheles coluzzii

Antoine Cribellier의 [FLiTrak3D](https://git.wur.nl/cribe001/flitrak3d/-/tree/b5ceb9dfb1ac285e43b56fa68a862cc10c758883/data/mosquito_escapes)에서 가져온 [골격 초기값과 날개 윤곽선](src/swatter/assets/anopheles_coluzzii/source/)을 사용합니다. YAML 두 파일과 CSV는 원본입니다. [변환 코드](src/swatter/assets/anopheles_coluzzii/build_model.py)가 윤곽선의 크기를 조절하고 삼각형 메시를 생성합니다. 형상과 질량 배분에 적용한 가정은 [모델 설명](src/swatter/assets/anopheles_coluzzii/README.md)에 적었습니다.

원자료와 이를 가공한 모델에는 원자료의 라이선스가 적용됩니다. [GNU LGPL v3](src/swatter/assets/anopheles_coluzzii/source/LICENCE.txt) 및 [GNU GPL v3](src/swatter/assets/anopheles_coluzzii/source/COPYING) 전문을 함께 제공합니다.

## 침실 장면 이미지

첫 화면의 [6 m 침실 이미지](media/bedroom-6m-g.png)는 [MuJoCo room-220 G 배치 재생 영상](https://github.com/mosquito-swatter-robolab/experiment-viewer/blob/6cefb3c51697c409859dbc33a98b6e41a1bdbf47/assets/videos/bedroom-6m-g-replay.mp4)의 20.60초 지점에서 가져왔습니다. 화면 아래에 표시된 3.16초는 네 팔을 순차로 움직이는 구간 안에서의 시뮬레이션 시간입니다.
