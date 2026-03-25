# 구조물 안정성 물리 추론 AI 경진대회 - 진행 기록

## 실험 요약

| 실험 | 모델 | 방식 |  Dacon 점수 |
|------|------|------|-----------|
| exp01 | resnet18 | 단일 front | 2.1468303616 |
| exp02 | EfficientNet-B0 | 멀티뷰 front + top + TTA + bestmodelLoad | 0.6877109217 |
| exp03 | EfficientNet-B0 | test2 + 대회제공 데이터 1000 + 생성데이터 1000 (총2000) | 0.4780543027 |
| exp04 | EfficientNet-B0 | 단일 front | 0.5561030947 (감소) |
| exp05 | EfficientNet-B0 | test2 + weight_decay=1e-4 → 1e-2, 데이터 증강(Augmentation) 강화, CFG 수정: "LEARNING_RATE": 1e-4 → 5e-5 또는 3e-5, "DROPOUT": 0.3 → 0.6 | 0.4248637027	 |
| exp06 | EfficientNet-B0 | test5 + 대회제공 데이터 1000 + 생성데이터 6000 (총 7000) | 0.5862546715(감소) |
| exp07 | EfficientNet-B3 + GeM pooling | test2 + 5-Fold | 0.2209596029 |
| exp08 | convnext_small.fb_in22k_ft_in1k | test7 + softmax + 대회제공 데이터 1000 + 생성데이터 1000 (총2000) | 0.9079523167 |
| exp09 | convnext_small.fb_in22k_ft_in1k | test7 + softmax + 데이터증강 강화 + 대회제공 데이터 1000 + epoch15 | 0.05762801 |
| exp10 | convnext_small.fb_in22k_ft_in1k | test9 + dev가중학습 + fold 성능기반 weighted ensemble | 0.0441534571 |
| exp11 | convnext_small.fb_in22k_ft_in1k | text10 + 데이터증강 완화 + 해상도 224 → 384 + dev 데이터 가중(WeightedRandomSampler) + 단일 확률 예측 + BCEWithLogitsLoss() | 0.0220941904(현 최고점) |
| exp12 | convnext_small.fb_in22k_ft_in1k | test11 + fusion 강화 |  |
| exp13 | convnext_small.fb_in22k_ft_in1k | test12 + Feature 정규화 후 fusion + Temperature Scaling | |





---

## 핵심 인사이트

1. **Backbone이 가장 큰 영향**: ResNet → EfficientNet → ConvNeXt-Small
2. **강한 Augmentation 필수**: 도메인 갭(고정→무작위 환경) 대응에 효과적
3. **Multi-View는 단순 결합으로는 역효과**: shared backbone + concat은 오히려 성능 하락
4. **Label Smoothing 효과적**: 경계 케이스에 대한 과도한 확신 방지
5. **Overfitting 주의**: 데이터 1,000개로 적어서 정규화 필수
7. **큰 모델/해상도가 항상 좋진 않음**: ConvNeXt-Base(0.1963), 384px(0.0622) 모두 Small 224보다 나쁨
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
