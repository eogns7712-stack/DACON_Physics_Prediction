# 구조물 안정성 물리 추론 AI 경진대회 - 실험 및 개선 기록 (Progress.md)

## 전체 실험 흐름 요약

본 프로젝트는 다음과 같은 단계로 성능을 개선해 나갔다.

1. 단일 이미지 → 멀티뷰(front + top) 구조로 전환
2. ResNet → EfficientNet → ConvNeXt로 backbone 개선
3. 생성 데이터(synthetic) 활용
4. dev 데이터를 활용한 분포 적응 (domain adaptation)
5. 데이터 증강 완화 + 해상도 증가 (224 → 384)
6. 앙상블 및 확률 보정(temperature scaling)

## 최종 성능

- Best Experiment: **exp11**
- Score: **LogLoss 0.02209**

---

| 실험 | 모델 | 방식 | LogLoss | Dacon 점수 |
|------|------|------|-----------|---------------|
| exp01 | resnet18 | 단일 front | - | 2.1468303616 |
| exp02 | EfficientNet-B0 | 멀티뷰 front + top + TTA + bestmodelLoad | - | 0.6877109217 |
| exp03 | EfficientNet-B0 | exp02 + 대회제공 데이터 1000 + 생성데이터 1000 (총2000) | - | 0.4780543027 |
| exp04 | EfficientNet-B0 | 단일 front | - | 0.5561030947 (감소) |
| exp05 | EfficientNet-B0 | exp02 + weight_decay=1e-4 → 1e-2, 데이터 증강(Augmentation) 강화, CFG 수정: "LEARNING_RATE": 1e-4 → 5e-5 또는 3e-5, "DROPOUT": 0.3 → 0.6 | - | 0.4248637027	 |
| exp06 | EfficientNet-B0 | exp05 + 대회제공 데이터 1000 + 생성데이터 6000 (총 7000) | - | 0.5862546715(감소) |
| exp07 | EfficientNet-B3 + GeM pooling | exp02 + 5-Fold | - | 0.2209596029 |
| exp08 | convnext_small.fb_in22k_ft_in1k | exp07 + softmax + 대회제공 데이터 1000 + 생성데이터 1000 (총2000) | - | 0.9079523167 |
| exp09 | convnext_small.fb_in22k_ft_in1k | exp07 + softmax + 데이터증강 강화 + 대회제공 데이터 1000 + epoch15 | - | 0.05762801 |
| exp10 | convnext_small.fb_in22k_ft_in1k | exp09 + dev가중학습 + fold 성능기반 weighted ensemble | - | 0.0441534571 |
| ⭐exp11 | convnext_small.fb_in22k_ft_in1k | exp10 + 데이터증강 완화 + 해상도 224 → 384 + dev 데이터 가중(WeightedRandomSampler) + 단일 확률 예측 + BCEWithLogitsLoss() | Val LogLoss: 0.000197  | **0.0220941904(현 최고점)** |
| exp12 | convnext_small.fb_in22k_ft_in1k | exp11 + fusion 강화 (강한 HorizontalFlip, ShiftScaleRotate, RandomBrightnessContrast),HueSaturationValue, GaussNoise, CoarseDropout | Val LogLoss: 0.001995 | 미제출 |
| exp13 | convnext_small.fb_in22k_ft_in1k | exp12 + Feature 정규화 후 fusion + Temperature Scaling | Val LogLoss: 0.001925 | 0.0270680363(감소) |
| exp14 | convnext_small.fb_in22k_ft_in1k | DATASET : ( train1000 + dev 100*3 + gen 500*2) / 검증에 gen파일 포함 | Val LogLoss: 0.009124 | 미제출 |
| exp15 | convnext_small.fb_in22k_ft_in1k | exp11 + (DATA_SET : train1000 + dev 100*3 + gen 500 / 검증은 train+dev로만 220개 , 학습은 남은train+dev(880) +gen500) | Val LogLoss: 0.000634, Epoch 11/15 | 0.0254667531 |
| exp16 | convnext_small.fb_in22k_ft_in1k | strong augmentation | Val Loss: 0.011276 | 0.0476802059 |
| exp17 | convnext_small.fb_in22k_ft_in1k | DATASET:train1000 + dev 100*3 + gen 500 검증은 train+dev로만 220개 , 학습은 남은train+dev(880) +gen2000 | Val LogLoss: 0.000443,Epoch 12/15 | 0.0591196766 |
| exp18 | convnext_small.fb_in22k_ft_in1k | exp11과 같은모델 사용 + 가장 상위fold 3개 모델만 사용 | - | 0.0282008872 |
| exp19 | convnext_small.fb_in22k_ft_in1k | exp11과 같은모델 사용 + no_fold_weight | - | 0.0336164835 |
| exp20 | convnext_small.fb_in22k_ft_in1k | exp11 + front/top 단순 concat을 concat + abs diff + product로 바꾸는 fusion 강화 | Val LogLoss: 0.00199 | 0.028869975 |
| exp21 | convnext_small.fb_in22k_ft_in1k | exp11 + 생성데이터TEST01 # best model 선정방식 변경 : combined_score = train_loss * 0.15) + (val_log_loss * 0.85)으로 best model 선정 / 검증셋 : (train + dev + gen)데이터 수의 20%만큼 dev+train에서 분리 / 학습셋 : 검증셋에 사용되지않는 train데이터 + gen데이터 [dev는 학습에 사용x] / 이번 실험에서는 gen 1000개만 사용 / 검증셋 : (1000 + 1000 + 100)의 20% 420개( dev100 + train 320 ) / 학습셋 : gen 1000 + train 680 | Combined Score: 0.060644,Epoch 9/15 | 미제출 |
| exp22 | convnext_small.fb_in22k_ft_in1k | exp20 + 생성데이터TEST02 | Combined Score: 0.032593,poch 9/15 | 0.1393931947 |
| exp23 | convnext_small.fb_in22k_ft_in1k | exp20 + 생성데이터TEST03 | Combined Score: 0.077580,Epoch 15/15 | 미제출 |

---

## 핵심 인사이트

1. **Backbone이 가장 큰 영향**

   * ResNet → EfficientNet → ConvNeXt
   * 단순 정확도가 아니라 feature 표현력이 중요

2. **Augmentation은 필요하지만 과하면 성능 하락**

   * HSV, Noise, Dropout → 구조 정보 훼손
   * weak augmentation이 더 효과적

3. **이 문제는 이미지 분류가 아니라 구조 추론 문제**

   * 중요한 정보: 블록 위치, 층 구조, 중심 분포
   * 불필요한 정보: 색상, 질감, 조명

4. **해상도는 매우 중요한 요소**

   * 224 → 384에서 성능 크게 향상

5. **dev 데이터는 test 분포의 힌트**

   * dev를 학습에 활용 → domain adaptation 효과

6. **복잡한 모델보다 안정적인 구조가 더 중요**

   * 과도한 fusion → 오히려 성능 저하

7. **TTA는 물리적으로 가능한 변환만 사용**

   * horizontal flip ✔
   * rotation ❌ (중력 방향 깨짐)

8. **Synthetic 데이터는 양보다 분포가 중요**

   * test와 유사한 데이터가 핵심

9. **앙상블의 역할은 성능 향상이 아니라 안정화**

   * prediction variance 감소 → LogLoss 개선

10. **LogLoss에서는 '확신 조절'이 중요**

   * 틀린 예측보다 “틀린 확신”이 더 치명적

11. **CV 성능 ≠ 실제 성능**

   * validation 설계가 매우 중요

---

## 추가 발견 및 시행착오

### 1. 블록 형태에 대한 오해

초기에는 블록이 정육면체라고 가정했으나,
실제로는 **x, y는 동일하고 z축이 더 짧은 직육면체 형태**였다.

→ 이로 인해 높이/안정성 판단 기준이 달라졌으며  
→ 구조 해석 관점에서 중요한 요소임을 확인

---

### 2. PyBullet 시뮬레이션 한계

PyBullet을 활용하여 synthetic 데이터를 생성했지만,

- 실제 대회 환경의 광원
- 카메라 위치
- 물리 파라미터
- 블록의 세세한 속성 (크기, 무게, 마찰력, 반발계수 등)

를 **완벽하게 재현하는 것은 불가능**했다.

### 3. Synthetic 데이터 한계에 대한 인사이트

생성 데이터를 활용한 모델은 학습 데이터의 양은 크게 증가했지만,
실제 DACON 평가 점수는 오히려 저하되는 경향을 보였다.

시각적으로는 대회 제공 데이터와 유사해 보였으나,
실제 환경의 물리적 조건(광원, 카메라, 블록 물성 등)을 완벽하게 재현하는 것은 불가능했다.

→ 이로 인해 모델이 synthetic 데이터 분포에 과적합되고,  
→ 실제 test 환경과의 분포 차이가 성능 저하로 이어졌다.

결론:
데이터의 양보다 **실제 환경과의 분포 일치**가 성능에 더 중요한 요소임을 확인하였다.

---
## 핵심 메세지

> 이 문제는 이미지 분류가 아니라, 구조를 이해하고 안정성을 추론하는 Geometry 기반 문제이다.

---

##  최종 결론

이 문제는 CNN으로 물리를 직접 푸는 문제가 아니라,
**구조 패턴을 학습하여 안정성을 추론하는 Geometry 기반 문제**였다.

모델 성능은 다음 요소에 의해 결정되었다:

* 구조 정보 보존
* 데이터 분포 정렬 (domain adaptation)
* 예측 안정성 (LogLoss 최적화)

결국 성능의 핵심은
**“모델 복잡도”가 아니라 “구조 이해 + 분포 적응 + 확률 안정화”였다.**

---

## 프로젝트 구조

```
DACON_Physics_Prediction/
├── PLAN.md                              # 계획서
├── Progress.md                          # 이 문서
├── README.md
├── images/                              # README에 링크된 이미지
│   ├── front_example.png
│   ├── top_example.png
│   ├── model_overview.png
│   ├── performance_curve.png
├── USE_CODE/                            # 사용한 코드
│   ├── Create01  # 대회에서 제공하는 기본코드 ResNet50
│   ├── Create02  # EfficientNet-B3, 데이터 3종 통합, Label smoothing
│   ├── Create03  # EfficientNet-B3 + GeM pooling, 데이터 3종 통합, K-Fold + 앙상블
│   ├── Create04  # EfficientNet-B3, 멀티뷰 사용데이터 확장, class imbalance 대응
│   ├── Create05  # ConvNeXt 멀티뷰 + 강한 augmentation + dev 포함
│   ├── Create06  # ConvNeXt 멀티뷰 + dev 가중 학습 + 성능 기반 weighted ensemble
│   ├── Create07  # augmentation 안정화 + dev 샘플링 가중 + early stopping + weighted ensemble 자동화(가장높은성능)
│   ├── Create08  # 단순 concat → feature interaction (diff + product) 추가한 fusion 강화
│   ├── Create09  # feature 정규화 + interaction fusion + temperature scaling
│   ├── Create10  # ConvNeXt 멀티뷰, Train + Dev + Gen 혼합 + weighted sampler
│   ├── Create11  # GEN은 학습에만 쓰고, 검증은 train+dev만 사용하는 leakage-free 구조
│   ├── Create12  # fusion + normalize + strong aug + temperature + TTA + weighted ensemble
│   ├── Create13  # leakage-free + GEN 2000 학습 + dev 가중 + 안정형
│   └── Create14  # validation 재설계 + combined score 기반 모델 선택 / 검증셋 : (1000 + 1000 + 100)의 20% 420개( dev100 + train 320 ), 학습셋 : gen 1000 + train 680
```
