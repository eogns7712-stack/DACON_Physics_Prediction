# 구조물 안정성 물리 추론 AI 경진대회 - 진행 기록

## 실험 요약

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
| exp11 | convnext_small.fb_in22k_ft_in1k | exp10 + 데이터증강 완화 + 해상도 224 → 384 + dev 데이터 가중(WeightedRandomSampler) + 단일 확률 예측 + BCEWithLogitsLoss() | Val LogLoss: 0.000197  | 0.0220941904(현 최고점) |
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

1. **Backbone이 가장 큰 영향**: ResNet → EfficientNet → ConvNeXt-Small, 단순 accuracy보다 feature 표현력이 중요
2. **Augmentation 필수, 하지만 너무 강한Augmentation는 역효과 **: 특히 HueSaturationValue(색상변화), GaussNoise(노이즈), CoarseDropout(일부 가리기)는 이미지 분류 기준으로는 좋은 세팅이지만, 물리 구조 판단 기준에서는 과함
3. **이 문제는 이미지 분류가 아니라 “geometry 추론 문제**: 이미지 분류가 아니라 geometry 추론 문제, 중요한 정보:블록 위치, 층 구조, 중심 분포 / 덜 중요한 정보:색상, 질감, 조명 / weak augmentation+ high resolution가 더 높은성능
4. **해상도(Resolution)가 backbone만큼 중요**: 224 → 384에서 성능 개선 경험 있음(블록 경계 / 층 구분 / 미세 간격 → 고해상도에서만 보임), ConvNeXt-Small + 224 < ConvNeXt-Small + 384
5. **dev 데이터는 '학습 데이터'가 아니라 'test 분포 힌트'**: dev = test와 가장 유사, 효과 있었던 방식:WeightedRandomSampler, dev weight ↑ / dev = domain adaptation 역할
6. **복잡한 구조보다 '안정적인 구조'가 더 좋은성능**: 복잡한 fusion → variance 증가 → test에서 불안정
7. **이 구조에서 TTA는 '물리적으로 valid한 변환만' 사용해야 한다**: horizontal flip사용, rotation 사용시 중력 방향 깨짐 / TTA = 물리 법칙을 깨지 않는 범위에서만
8. **Synthetic 데이터는 '양'보다 '분포 일치'가 중요**: 많은 gen 데이터 < test와 유사한 gen 데이터, 중요 요소: 카메라 각도, 블록 배치 패턴, 렌더링 스타일, 블록의 크기, 형태, 블럭의 무계, 마찰력, 반발계수 등 실험실 환경과 동일하게 세팅 불가
9. **앙상블의 본질은 성능 향상이 아니라 분산 감소**: 앙상블 = 서로 다른 실수를 평균내는 것, 효과: prediction 안정화, LogLoss 감소
10. **틀린 예측보다 '틀린 확신'이 훨씬 치명적**: BCEWithLogitsLoss(단일 확률), ensemble averaging, temperature scaling이 효과적 / 좋은 모델 = 맞추는 모델이 아니라 "확신을 적절히 조절하는 모델"
11. **CV 성능 ≠ 실제 성능**: validation이 test 분포를 제대로 반영 못함 → dev 활용, augmentation 완화, 모델 단순화
**최종 요약**
이 문제는 CNN으로 물리를 푸는 문제가 아니라
“구조 패턴 → 안정성”을 학습하는 geometry 기반 문제였고,
성능은 모델 복잡도가 아니라
"구조 정보 보존 + 분포 정렬 + 예측 안정성(LogLoss)"에서 결정되었다



## 프로젝트 구조

```
dacon/
├── PLAN.md                              # 계획서
├── Progress.md                          # 이 문서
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
