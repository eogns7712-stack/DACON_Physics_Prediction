# 구조물 안정성 물리 추론 AI 경진대회 - 진행 기록

## 실험 요약

| 실험 | 모델 | 방식 |  Dacon 점수 |
|------|------|------|-----------|
| exp01 | resnet18 | 단일 front | 2.1468303616 |
| exp02 | EfficientNet-B0 | 멀티뷰 front + top + TTA + bestmodelLoad | 0.6877109217 |
| exp03 | EfficientNet-B0 | exp02 + 대회제공 데이터 1000 + 생성데이터 1000 (총2000) | 0.4780543027 |
| exp04 | EfficientNet-B0 | 단일 front | 0.5561030947 (감소) |
| exp05 | EfficientNet-B0 | exp02 + weight_decay=1e-4 → 1e-2, 데이터 증강(Augmentation) 강화, CFG 수정: "LEARNING_RATE": 1e-4 → 5e-5 또는 3e-5, "DROPOUT": 0.3 → 0.6 | 0.4248637027	 |
| exp06 | EfficientNet-B0 | exp05 + 대회제공 데이터 1000 + 생성데이터 6000 (총 7000) | 0.5862546715(감소) |
| exp07 | EfficientNet-B3 + GeM pooling | exp02 + 5-Fold | 0.2209596029 |
| exp08 | convnext_small.fb_in22k_ft_in1k | exp07 + softmax + 대회제공 데이터 1000 + 생성데이터 1000 (총2000) | 0.9079523167 |
| exp09 | convnext_small.fb_in22k_ft_in1k | exp07 + softmax + 데이터증강 강화 + 대회제공 데이터 1000 + epoch15 | 0.05762801 |
| exp10 | convnext_small.fb_in22k_ft_in1k | exp09 + dev가중학습 + fold 성능기반 weighted ensemble | 0.0441534571 |
| exp11 | convnext_small.fb_in22k_ft_in1k | exp10 + 데이터증강 완화 + 해상도 224 → 384 + dev 데이터 가중(WeightedRandomSampler) + 단일 확률 예측 + BCEWithLogitsLoss() | 0.0220941904(현 최고점) |
| exp12 | convnext_small.fb_in22k_ft_in1k | exp11 + fusion 강화 | 미제출 |
| exp13 | convnext_small.fb_in22k_ft_in1k | exp12 + Feature 정규화 후 fusion + Temperature Scaling | 0.0270680363(감소)
 |
| exp14 | convnext_small.fb_in22k_ft_in1k | exp11 + (DATA_SET : train1000 + dev 100*3 + gen 500 / 검증은 train+dev로만 220개 , 학습은 남은train+dev(880) +gen500) | 0.0254667531 |
| exp15 | convnext_small.fb_in22k_ft_in1k | strong augmentation | 0.0476802059 |
| exp16 | convnext_small.fb_in22k_ft_in1k | (train1000 + dev 100*3 + gen 500) / 
검증은 train+dev로만 220개 , 학습은 남은train+dev(880) +gen2000 | 0.0591196766 |
| exp17 | convnext_small.fb_in22k_ft_in1k | exp11과 같은모델 사용 + 가장 상위fold 3개 모델만 사용 | 0.0282008872 |
| exp18 | convnext_small.fb_in22k_ft_in1k | exp11과 같은모델 사용 + no_fold_weight | 0.0336164835 |
| exp19 | convnext_small.fb_in22k_ft_in1k | exp11 + front/top 단순 concat을 concat + abs diff + product로 바꾸는 fusion 강화 | 0.028869975 |
| exp20 | convnext_small.fb_in22k_ft_in1k | exp11 + 생성데이터TEST01 # best model 선정방식 변경 : combined_score = (train_loss * 0.15) + (val_log_loss * 0.85)으로 best model 선정
검증셋 : (train + dev + gen)데이터 수의 20%만큼 dev+train에서 분리
학습셋 : 검증셋에 사용되지않는 train데이터 + gen데이터 ( dev는 학습에 사용 x )
이번 실험에서는 gen 1000개만 사용
검증셋 : (1000 + 1000 + 100)의 20% 420개( dev100 + train 320 )
학습셋 : gen 1000 + train 680 | 미제출 |
| exp21 | convnext_small.fb_in22k_ft_in1k | exp20 + 생성데이터TEST02 | 0.1393931947 |
| exp22 | convnext_small.fb_in22k_ft_in1k | exp20 + 생성데이터TEST03 | 미제출 |







---

## 핵심 인사이트

1. **Backbone이 가장 큰 영향**: ResNet → EfficientNet → ConvNeXt-Small
2. **Augmentation 필수, 하지만 너무 강한Augmentation는 역효과 **: 도메인 갭(고정→무작위 환경) 대응에 효과적
3. **Multi-View는 단순 결합으로는 역효과**: shared backbone + concat은 오히려 성능 하락
5. **Overfitting 주의**: 데이터 1,000개로 적어서 정규화 필수
8. **다중 아키텍처 앙상블은 성능 차이가 크면 역효과**: EfficientNet(0.0767)을 섞으면 오히려 하락
9. **듀얼 뷰(front+top)가 효과적**: side-by-side로 붙이면 단일 backbone으로 두 뷰 관계 학습 가능
10. **Pseudo-Labeling으로 도메인 갭 해결**: test 데이터 847개를 가짜 라벨로 추가 → 1,100→1,947 (77% 증가)
11. **Temperature Scaling이 LogLoss에 큰 효과**: 확률 보정만으로 Dacon 점수 대폭 개선
12. **CV와 Dacon 점수 사이에 갭 존재**: CV 0.0472 vs Dacon 0.0400 — 도메인 갭 줄이면 실제 점수가 더 좋을 수 있음
13. **대회에서 제공한 데이터와 같은환경을 알 수 없어 생성데이터의 질이 낮음**: 생성데이터를 추가하는게 좋은결과로 이어지는것은 아님

## 프로젝트 구조

```
dacon/
├── PLAN.md                              # 계획서
├── Progress.md                          # 이 문서
├── USE_CODE/                            # 사용한 코드
├── experiments/
│   ├── 
│   ├── 
│   ├── 
│   ├── 
│   ├── 
│   ├── 
│   ├── 
│   ├── 
│   ├── 
│   ├── 
│   ├── 
│   ├── 
│   ├── 
│   ├── 
│   ├── 
│   ├── 
│   └── 
└── .venv/                               # 가상환경
```
