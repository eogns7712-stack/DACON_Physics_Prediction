# AI 기반 구조물 안정성 예측 (Physics Reasoning AI)
![Python](https://img.shields.io/badge/Python-3.10-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-DeepLearning-red)
![timm](https://img.shields.io/badge/timm-ConvNeXt-green)
![Competition](https://img.shields.io/badge/DACON-Physics%20Reasoning-orange)
![Metric](https://img.shields.io/badge/Metric-LogLoss-purple)

![model](images/model_overview.png)

![performance](images/performance_curve.png)

2D 이미지(front/top)만으로 구조물의 안정성(stable / unstable)을 예측하는
**멀티뷰 기반 물리 추론 AI 프로젝트**입니다.

**DACON 구조물 안정성 물리 추론 AI 경진대회**  
**Best Score: 0.02209 (LogLoss)**  
**Rank 38 / 484 (Top 7.85%)**

**Tech Stack**
PyTorch · ConvNeXt · Multi-View · PyBullet · Domain Adaptation

---

## Problem Description

본 프로젝트는 이미지로부터 물리적 상태를 추론하는 **Physics Reasoning 문제**입니다.

입력:
* front.png (정면)
* top.png (상단)

출력:
* 구조물의 안정 여부 (확률)

---

## Label Definition

샘플의 라벨은 물리 시뮬레이션 결과를 기반으로 정의됩니다.

* **Stable (안정)**
  → 시뮬레이션 시작 후 10초 동안 구조물에 의미 있는 이동이나 변형이 발생하지 않은 경우

* **Unstable (불안정)**
  → 10초 이내 누적 이동 거리 1.5cm 이상 발생하거나 구조적 붕괴가 발생한 경우

일부 샘플은 외형만으로 판단이 어려운 **경계(boundary) 사례**로 구성되어 있으며,
단순 이미지 분류가 아닌 **정밀한 구조 기반 추론**이 요구됩니다.

또한 학습 데이터에는 **10초 시뮬레이션 영상**이 함께 제공되어
구조물의 물리적 변화 과정을 참고할 수 있습니다.

---

## Dataset & Evaluation Strategy

본 대회는 **정제된 환경 → 실제 환경 일반화 성능**을 평가하는 것을 목표로 합니다.

### Train Dataset

* 1,000 samples
* 고정된 광원 및 카메라 환경 (실험실 환경)
* 기본 물리 법칙 및 구조 패턴 학습

### Dev Dataset

* 100 samples
* 광원 및 카메라가 무작위로 변하는 환경 (test와 동일)
* 실제 테스트 환경과 동일

> 모델의 **generalization 성능 평가 핵심 데이터**

### Test Dataset

* 1,000 samples
* dev와 동일한 환경
* 최종 평가 기준

---

## 핵심 문제 정의

```text
"2D 이미지 → 구조 이해 → 물리적 안정성 추론"
```

---

## Model Architecture

```text
front.png ──▶ ConvNeXt ──┐
                          ├── concat ──▶ FC ──▶ sigmoid
top.png   ──▶ ConvNeXt ──┘
```

* Dual-branch (front / top)
* Feature concat 기반 fusion
* BCEWithLogitsLoss (single logit)

---

## Input Example
| Front View | Top View |
|---|---|
| ![](images/front_example.png) | ![](images/top_example.png) |

## Key Challenge

> This is not an image classification problem, but a geometry-based reasoning problem.
> 이 문제는 단순한 이미지 분류 문제가 아니라, 구조를 이해하고 추론하는 Geometry 기반 문제이다.

-  Multi-view 정보를 이용한 구조 이해 필요
-  색상보다 구조적 정보가 중요
-  train vs test 환경 차이 (domain gap)
-  boundary case 존재 → 단순 classification으로 해결 불가

---

## Experiments
| Exp | Model | Key Change | Score |
|-----|------|------------|------:|
| exp01 | ResNet18              | single front               |     2.1468 |
| exp02 | EfficientNet-B0       | multi-view                 |     0.6877 |
| exp03 | EfficientNet-B0       | + synthetic data           |     0.4780 |
| exp07 | EfficientNet-B3 + GeM | + 5-fold                   |     0.2210 |
| exp10 | ConvNeXt-Small        | + dev weighting + ensemble |     0.0442 |
| exp11 | ConvNeXt-Small        | + weak aug + 384 + BCE     | **0.0221** |
| exp13 | ConvNeXt-Small        | + temp scaling             |     0.0271 |
| exp20 | ConvNeXt-Small        | + fusion 강화                |     0.0289 |
>  Full experiment history: [Progress.md](./Progress.md)

---

## Results
- Best Score: **0.02209 (LogLoss)**
- Multi-view + ConvNeXt + dev weighting 조합에서 최고 성능 달성
- Strong augmentation 및 복잡한 fusion은 오히려 성능 저하

---

## Key Insights

* Backbone이 성능을 결정 (ResNet → EfficientNet → ConvNeXt)
* Geometry 기반 문제 (색상보다 구조 중요)
* Weak augmentation이 더 효과적
* Resolution 384가 핵심
* dev 데이터는 test proxy 역할
* 앙상블은 분산 감소 역할
* 블록은 정육면체가 아닌 **z축이 더 짧은 직육면체 구조** → 구조 해석에 직접적 영향
* PyBullet 기반의 Synthetic 데이터는 시각적으로 유사해 보여도, 실제 환경의 물리/렌더링 조건을 완전히 재현하지 못해 성능 저하가 발생함 → 데이터 양보다 **분포 정합성**이 중요

---

## How to Run

```bash
python USE_CODE/Dacon_Create07_best_model.py
```
---

## What I Learned

* 구조 보존이 모델 성능에 결정적
* CV 성능 ≠ 실제 성능
* synthetic 데이터는 분포가 중요
* LogLoss는 확률 calibration이 핵심


---

## 🇰🇷 결론

이 프로젝트는 단순 이미지 분류가 아니라
구조를 이해하고 안정성을 추론하는 **Geometry 기반 문제**였다.

성능은 다음 요소에 의해 결정되었다:

* 구조 정보 보존
* 데이터 분포 정렬
* 예측 안정성 (LogLoss)

즉, 핵심은
**“물리를 푸는 것이 아니라 구조 패턴을 학습하는 것”**

---

## 🇺🇸 Conclusion

This project was not just an image classification task, but a geometry-based reasoning problem where performance depended on preserving structural information, matching target distribution, and stabilizing predictions.
