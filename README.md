# 3D Pose Keypoint-Based Action Classification

인공지능과 머신러닝 기말 프로젝트  
20252726 윤예준

## 1. 프로젝트 소개

MediaPipe로 추출한 3D 관절 좌표를 활용하여 게임에서 사용할 수 있는 세 가지 행동을 분류하는 프로젝트입니다.

- Walk : 제자리 걷기
- Jump : 점프
- Crouch : 웅크렸다 일어나기

## 2. 실행 환경

- OS : Windows
- Python : 3.9.25
- Framework : PyTorch 2.8.0
- Pose Estimation : MediaPipe 0.10.21
- Visualization : Viser 1.1.1

## 3. 라이브러리 설치

저장소를 다운로드하고 압축을 해제한 후 README.md가 있는 경로에서 터미널을 실행합니다.

```bash
python -m pip install -r requirements.txt
```

## 4. 데이터셋 구성

| Class | Train | Validation | Test |
|---|---:|---:|---:|
| Walk | 4 | 1 | 1 |
| Jump | 4 | 1 | 1 |
| Crouch | 4 | 1 | 1 |
| Total | 12 | 3 | 3 |

- 관절 수 : 33개
- 입력 차원 : 99 (33 × 3)
- Sequence Length : 30
- Stride : 15
- Training Sequences : 182
- Validation Sequences : 59

학습 및 검증 데이터는 영상 단위로 분할하였습니다.
테스트 영상은 별도로 직접 촬영하였습니다.

## 5. 학습 및 실행 방법

먼저 프로젝트 폴더로 이동합니다.

```bash
cd Github
```

### Step 1. 키포인트 후처리

```bash
python scripts/p1_2_post_processing.py
```

시각화 서버 종료 시 Ctrl+C를 입력합니다.

### Step 2. 데이터셋 생성

```bash
python scripts/p2_create_dataset.py
```

### Step 3. Baseline MLP 학습

```bash
python scripts/p3_train_mlp.py
```

재학습된 모델은 checkpoints/best_mlp.pth에 저장됩니다.

## 6. 데모 실행 방법

저장소에 포함된 학습 모델과 테스트 키포인트를 활용하여 바로 예측할 수 있습니다.

Github 폴더에서 다음 명령어를 실행합니다.

```bash
python scripts/p4_predict.py
```

터미널에 출력되는 Viser 서버 주소에 접속하면 골격 움직임과 예측 결과, 신뢰도를 확인할 수 있습니다.

기본 데모 모델은 checkpoints/baseline_mlp.pth입니다.

### 테스트 영상 변경

scripts/p4_predict.py의 INPUT_PATH를 변경합니다.

```python
INPUT_PATH = ROOT / "data" / "test_keypoints" / "shift3.npz"
```

사용 가능한 테스트 파일

- walk3.npz
- jump3.npz
- shift3.npz

재학습한 모델로 예측하려면 MODEL_PATH를 다음과 같이 변경합니다.

```python
MODEL_PATH = ROOT / "checkpoints" / "best_mlp.pth"
```

## 7. 실험 결과

| Model | Validation Accuracy |
|---|---:|
| Baseline MLP | 27.1% |
| MLP + Motion | 20.3% |
| MLP + Knee Angle | 22.0% |
| MLP + Dropout | 27.1% |
| MLP + Yaw Augmentation | 22.0% |
| Temporal CNN | 66.1% |
| CNN Balanced | 22.0% |
| CNN Weighted | 18.6% |

Temporal CNN은 전체 검증 정확도가 가장 높았으나 웅크리기 클래스에 정분류가 집중되었습니다.

클래스별 균형 정확도를 고려하여 Baseline MLP를 최종 데모 모델로 선정하였습니다.

## 8. 테스트 결과

| Input | Actual | Prediction | Result |
|---|---|---|---|
| walk3 | Walk | Jump | Incorrect |
| jump3 | Jump | Jump | Correct |
| shift3 | Crouch | Crouch | Correct |

별도로 직접 촬영한 테스트 영상 3개 중 2개를 올바르게 분류하였습니다.

## 9. 참고 사항

- 원본 영상과 데모 영상은 저장소에서 제외하였습니다.
- 추출된 키포인트, 학습 모델 및 라벨을 제공합니다.
- 추가 실험 코드는 scripts 폴더에 포함되어 있습니다.
- 혼동 행렬은 results 폴더에서 확인할 수 있습니다.
