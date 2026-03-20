# 구조물 안정성 물리 추론 AI 경진대회 - 진행 기록

## 실험 요약

| 실험 | 모델 | 방식 | CV LogLoss | Dacon 점수 |
|------|------|------|-----------|-----------|
| test1 | resnet18 | 멀티뷰 front+top | | 2.1468303616 |
| test2 | resnet18 | 

- 1등 점수: 0.01062
- **현재 최고: exp012 (Dacon 0.0400)**
- 각 실험의 상세 기록은 `experiments/exp00X/config.md` 참조.

---

## 핵심 인사이트

1. **Backbone이 가장 큰 영향**: ResNet50 → ConvNeXt-Small로 LogLoss 70% 개선
2. **강한 Augmentation 필수**: 도메인 갭(고정→무작위 환경) 대응에 효과적
3. **Multi-View는 단순 결합으로는 역효과**: shared backbone + concat은 오히려 성능 하락
4. **Label Smoothing 효과적**: 경계 케이스에 대한 과도한 확신 방지
5. **Overfitting 주의**: 데이터 1,000개로 적어서 정규화 필수
6. **K-Fold 앙상블이 큰 효과**: 단일 모델 0.1239 → 5-Fold 0.0522 (58% 개선)
7. **큰 모델/해상도가 항상 좋진 않음**: ConvNeXt-Base(0.1963), 384px(0.0622) 모두 Small 224보다 나쁨
8. **다중 아키텍처 앙상블은 성능 차이가 크면 역효과**: EfficientNet(0.0767)을 섞으면 오히려 하락
9. **듀얼 뷰(front+top)가 효과적**: side-by-side로 붙이면 단일 backbone으로 두 뷰 관계 학습 가능
10. **Pseudo-Labeling으로 도메인 갭 해결**: test 데이터 847개를 가짜 라벨로 추가 → 1,100→1,947 (77% 증가)
11. **Temperature Scaling이 LogLoss에 큰 효과**: 확률 보정만으로 Dacon 점수 대폭 개선
12. **CV와 Dacon 점수 사이에 갭 존재**: CV 0.0472 vs Dacon 0.0400 — 도메인 갭 줄이면 실제 점수가 더 좋을 수 있음

## 프로젝트 구조

```
dacon/
├── PLAN.md                              # 전략 계획서
├── PROGRESS.md                          # 이 문서
├── data/open (1)/                       # 데이터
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
