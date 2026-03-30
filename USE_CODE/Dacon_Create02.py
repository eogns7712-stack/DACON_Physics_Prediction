# =========================================================
# 1. 라이브러리 및 환경 설정
# =========================================================
import os
import copy
import random
import warnings

import pandas as pd
import numpy as np
from PIL import Image

warnings.filterwarnings("ignore", category=FutureWarning)

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from torchvision.models import EfficientNet_B0_Weights
from tqdm.auto import tqdm

# --- 데이터 경로 설정 (제공된 이미지 기반 절대 경로) ---
ORIGINAL_DATA_ROOT = "/kaggle/input/datasets/adsfqtwyr/project/project/open"
TRAIN_RAW_DIR = f"{ORIGINAL_DATA_ROOT}/train" # TRAIN_xxxx 폴더들이 있는 곳

GEN_DATA_ROOT = "/kaggle/input/datasets/adsfqtwyr/gen-seed2"
GEN_RAW_DIR = GEN_DATA_ROOT # GEN_xxxx 폴더들이 있는 곳

# 결과 저장 경로
CHECKPOINT_DIR = "/kaggle/working/checkpoints"
os.makedirs(CHECKPOINT_DIR, exist_ok=True)

CFG = {
    "IMG_SIZE": 224,
    "EPOCHS": 8,
    "LEARNING_RATE": 5e-5,
    "BATCH_SIZE": 32,
    "SEED": 42,
    "NUM_WORKERS": 0,
    "PATIENCE": 5,
    "DROPOUT": 0.5,
}

def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

seed_everything(CFG["SEED"])
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)

# =========================================================
# 2. CSV 라벨 로드 및 통합
# =========================================================
# 1) 기존 TRAIN 데이터 라벨 (TRAIN_0001 ~ TRAIN_1000 가정)
original_train_df = pd.read_csv(f"{ORIGINAL_DATA_ROOT}/train.csv")

# 2) 생성된 GEN 데이터 라벨 (GEN_0000 ~ GEN_0099 가정)
# generated_labels.csv 파일이 GEN_DATA_ROOT 바로 아래에 있다고 가정합니다.
gen_labels_path = os.path.join(GEN_DATA_ROOT, "generated_labels.csv")
gen_train_df = pd.read_csv(gen_labels_path)

# 데이터셋 통합 전 라벨 포맷 일치 확인 (필요시 수정)
# 예: original_train_df의 label 컬럼이 'stable'/'unstable' 문자열인지 확인

print(f"기존 학습 데이터 개수: {len(original_train_df)}")
print(f"생성된 학습 데이터 개수: {len(gen_train_df)}")
print(f"총 학습 데이터 개수: {len(original_train_df) + len(gen_train_df)}")

# 검증 및 테스트 데이터 (기존 데이터셋 활용)
val_df = pd.read_csv(f"{ORIGINAL_DATA_ROOT}/dev.csv")
sample_submission = pd.read_csv(f"{ORIGINAL_DATA_ROOT}/sample_submission.csv")

# =========================================================
# 3. Transform (Augmentation 완화 유지)
# =========================================================
train_transform = transforms.Compose([
    transforms.Resize((CFG["IMG_SIZE"], CFG["IMG_SIZE"])),
    # 랜덤하게 밝기, 대비, 포화도 변경 (조명 차이 극복)
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
    # 아주 약간의 회전 (블록이 미세하게 기울어진 경우 대비)
    transforms.RandomRotation(degrees=10),
    transforms.RandomHorizontalFlip(p=0.5),
    # 필요시 추가: transforms.RandomVerticalFlip(p=0.5), 
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

test_transform = transforms.Compose([
    transforms.Resize((CFG["IMG_SIZE"], CFG["IMG_SIZE"])),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

# =========================================================
# 4. 커스텀 데이터셋 (두 데이터 소스 통합)
# =========================================================
class MultiViewDataset(Dataset):
    def __init__(self, df_original, df_gen, train_dir, gen_dir, transform=None, is_test=False):
        # 학습 데이터인 경우 두 DF를 통합, 테스트/검증은 기존 DF 사용
        if not is_test and df_gen is not None:
            # 두 DF를 합치고 인덱스 초기화
            self.df = pd.concat([df_original, df_gen], ignore_index=True)
            self.num_original = len(df_original)
        else:
            self.df = df_original.reset_index(drop=True)
            self.num_original = len(self.df)
            
        self.train_dir = train_dir # .../open/train
        self.gen_dir = gen_dir     # .../gen-seed2
        self.transform = transform
        self.is_test = is_test
        self.label_map = {"stable": 0, "unstable": 1}

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        sample_id = str(self.df.iloc[idx]["id"])
        
        # 1) 데이터 소스 및 폴더 경로 결정 (수정된 로직)
        if not self.is_test and idx >= self.num_original:
            # GEN_SEED2 데이터셋 영역 (GEN_xxxx)
            folder_path = os.path.join(self.gen_dir, sample_id)
        else:
            # 기존 프로젝트 데이터셋 영역 (TRAIN_xxxx, DEV_xxxx, TEST_xxxx)
            if self.is_test:
                # 테스트셋 (TEST_xxxx)
                folder_path = os.path.join(ORIGINAL_DATA_ROOT, "test", sample_id)
            elif "DEV" in sample_id:
                # 검증셋 (DEV_xxxx) - dev 폴더로 강제 지정
                folder_path = os.path.join(ORIGINAL_DATA_ROOT, "dev", sample_id)
            else:
                # 학습셋 (TRAIN_xxxx)
                folder_path = os.path.join(ORIGINAL_DATA_ROOT, "train", sample_id)

        # 2) 이미지 로드
        views = []
        for name in ["front","top"]:
            img_path = os.path.join(folder_path, f"{name}.png")
            
            # 경로 디버깅을 위해 파일이 없을 때 실제 찍힌 경로 출력
            if not os.path.exists(img_path):
                print(f"DEBUG: Missing path -> {img_path}") # 에러 추적용
                raise FileNotFoundError(f"Image not found: {img_path}")
                
            image = Image.open(img_path).convert("RGB")
            if self.transform is not None:
                image = self.transform(image)
            views.append(image)

        # 3) 반환 로직 (기존과 동일)
        if self.is_test:
            return views, sample_id

        label_str = self.df.iloc[idx]["label"]
        label = torch.tensor(self.label_map[label_str], dtype=torch.float32)
        return views, label


# 데이터셋 인스턴스 생성
train_dataset = MultiViewDataset(original_train_df, gen_train_df, TRAIN_RAW_DIR, GEN_RAW_DIR, transform=train_transform, is_test=False)
# 검증/테스트는 기존 데이터셋 그대로 사용 (GEN 데이터셋은 학습에만 사용)
val_dataset   = MultiViewDataset(val_df, None, TRAIN_RAW_DIR, None, transform=test_transform, is_test=False)
test_dataset  = MultiViewDataset(sample_submission, None, TRAIN_RAW_DIR, None, transform=test_transform, is_test=True)

train_loader = DataLoader(
    train_dataset,
    batch_size=CFG["BATCH_SIZE"],
    shuffle=True,
    num_workers=CFG["NUM_WORKERS"],
    pin_memory=(device.type == "cuda")
)

val_loader = DataLoader(
    val_dataset,
    batch_size=CFG["BATCH_SIZE"],
    shuffle=False,
    num_workers=CFG["NUM_WORKERS"],
    pin_memory=(device.type == "cuda")
)

test_loader = DataLoader(
    test_dataset,
    batch_size=CFG["BATCH_SIZE"],
    shuffle=False,
    num_workers=CFG["NUM_WORKERS"],
    pin_memory=(device.type == "cuda")
)

# =========================================================
# 5. 모델 정의 (dropout 강화 유지)
# =========================================================
class MultiViewEfficientNet(nn.Module):
    def __init__(self, num_classes=1, dropout=0.5):
        super().__init__()

        backbone = models.efficientnet_b0(weights=EfficientNet_B0_Weights.DEFAULT)
        self.feature_extractor = backbone.features
        self.pool = nn.AdaptiveAvgPool2d(1)

        feat_dim = 1280

        self.classifier = nn.Sequential(
            nn.BatchNorm1d(feat_dim * 2),
            nn.Linear(feat_dim * 2, 512),
            nn.SiLU(),
            nn.Dropout(dropout),

            nn.Linear(512, 128),
            nn.SiLU(),
            nn.Dropout(dropout),

            nn.Linear(128, num_classes)
        )

    def extract_feature(self, x):
        x = self.feature_extractor(x)
        x = self.pool(x)
        x = x.view(x.size(0), -1)
        return x

    def forward(self, views):
        f1 = self.extract_feature(views[0])  # front
        f2 = self.extract_feature(views[1])  # top
        combined = torch.cat([f1, f2], dim=1)
        logits = self.classifier(combined)
        return logits
    
    # =========================================================
# 6. LogLoss 계산 함수
# =========================================================
def compute_logloss_from_probs(all_probs, all_labels):
    all_probs = np.array(all_probs, dtype=np.float64)
    all_labels = np.array(all_labels, dtype=np.float64)

    eps = 1e-15
    p = np.clip(all_probs, eps, 1 - eps)
    logloss_score = -np.mean(
        all_labels * np.log(p) + (1 - all_labels) * np.log(1 - p)
    )
    return logloss_score

# =========================================================
# 7. 학습 / 검증 함수
# =========================================================
def train_one_epoch(model, loader, criterion, optimizer, scaler, device):
    model.train()
    train_loss = 0.0

    for views, labels in tqdm(loader, desc="Training"):
        views = [v.to(device, non_blocking=True) for v in views]
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        with torch.cuda.amp.autocast(enabled=(device.type == "cuda")):
            outputs = model(views).view(-1)
            loss = criterion(outputs, labels)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        train_loss += loss.item()

    return train_loss / len(loader)


def validate(model, loader, criterion, device):
    model.eval()
    val_loss = 0.0
    all_probs = []
    all_labels = []

    with torch.no_grad():
        for views, labels in tqdm(loader, desc="Validation"):
            views = [v.to(device, non_blocking=True) for v in views]
            labels = labels.to(device, non_blocking=True)

            with torch.cuda.amp.autocast(enabled=(device.type == "cuda")):
                outputs = model(views).view(-1)
                loss = criterion(outputs, labels)

            probs = torch.sigmoid(outputs)

            val_loss += loss.item()
            all_probs.extend(probs.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    avg_val_loss = val_loss / len(loader)
    val_logloss = compute_logloss_from_probs(all_probs, all_labels)
    val_acc = np.mean((np.array(all_probs) > 0.5) == np.array(all_labels))

    return avg_val_loss, val_logloss, val_acc

# =========================================================
# 8. pos_weight 계산 (통합 데이터셋 기준)
# =========================================================
# 두 DF 통합 후 계산
full_train_df = pd.concat([original_train_df, gen_train_df], ignore_index=True)

num_pos = (full_train_df["label"] == "unstable").sum()
num_neg = (full_train_df["label"] == "stable").sum()

if num_pos > 0:
    pos_weight_value = num_neg / max(num_pos, 1)
else:
    pos_weight_value = 1.0

print(f"통합 pos_weight: {pos_weight_value:.4f}")
pos_weight = torch.tensor([pos_weight_value], dtype=torch.float32).to(device)

# =========================================================
# 9. 모델 / 손실 / 옵티마이저 / 스케줄러
# =========================================================
model = MultiViewEfficientNet(dropout=CFG["DROPOUT"]).to(device)

criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

optimizer = optim.AdamW(
    model.parameters(),
    lr=CFG["LEARNING_RATE"],
    weight_decay=1e-4
)

scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode="min",
    factor=0.5,
    patience=1
)

scaler = torch.cuda.amp.GradScaler(enabled=(device.type == "cuda"))

# =========================================================
# 10. 메인 학습 루프
# =========================================================
best_logloss = float("inf")
best_model_wts = copy.deepcopy(model.state_dict())
patience_counter = 0

for epoch in range(1, CFG["EPOCHS"] + 1):
    print(f"\n===== Epoch {epoch}/{CFG['EPOCHS']} =====")

    avg_train_loss = train_one_epoch(model, train_loader, criterion, optimizer, scaler, device)
    avg_val_loss, val_logloss, val_acc = validate(model, val_loader, criterion, device)

    current_lr = optimizer.param_groups[0]["lr"]

    print(f"Train Loss     : {avg_train_loss:.6f}")
    print(f"Val Loss       : {avg_val_loss:.6f}")
    print(f"Val Log-Loss   : {val_logloss:.6f}")
    print(f"Val Accuracy   : {val_acc:.4f}")
    print(f"Learning Rate  : {current_lr:.8f}")

    scheduler.step(val_logloss)

    if val_logloss < best_logloss:
        best_logloss = val_logloss
        best_model_wts = copy.deepcopy(model.state_dict())
        torch.save(best_model_wts, os.path.join(CHECKPOINT_DIR, "best_model.pth"))
        print("Best model 저장 완료")
        patience_counter = 0
    else:
        patience_counter += 1
        print(f"개선 없음: patience {patience_counter}/{CFG['PATIENCE']}")

    if patience_counter >= CFG["PATIENCE"]:
        print("Early stopping 실행")
        break
    
    # =========================================================
# 11. Best model 로드
# =========================================================
best_model_path = os.path.join(CHECKPOINT_DIR, "best_model.pth")
model.load_state_dict(torch.load(best_model_path, map_location=device))
model.eval()
print(f"Best model loaded from: {best_model_path}")

# =========================================================
# 12. TTA 추론 (원본 + 좌우반전 평균)
# =========================================================
def inference_with_tta(model, loader, device):
    model.eval()
    all_probs = []
    all_ids = []

    with torch.no_grad():
        for views, sample_ids in tqdm(loader, desc="Inference"):
            v1 = views[0].to(device, non_blocking=True)
            v2 = views[1].to(device, non_blocking=True)

            # 원본
            logits_1 = model([v1, v2]).view(-1)
            probs_1 = torch.sigmoid(logits_1)

            # 좌우반전
            v1_flip = torch.flip(v1, dims=[3])
            v2_flip = torch.flip(v2, dims=[3])

            logits_2 = model([v1_flip, v2_flip]).view(-1)
            probs_2 = torch.sigmoid(logits_2)

            probs = (probs_1 + probs_2) / 2.0

            all_probs.extend(probs.cpu().numpy())
            all_ids.extend(sample_ids)

    return all_ids, np.array(all_probs)


pred_ids, all_probs = inference_with_tta(model, test_loader, device)

# =========================================================
# 13. 제출 파일 생성
# =========================================================
# 저장할 절대 경로 설정
SAVE_PATH = "/kaggle/working/submission.csv"

# 기존 sample_submission 로드
submission = pd.read_csv(f"{ORIGINAL_DATA_ROOT}/sample_submission.csv")

# 추론 결과 반영
submission["id"] = pred_ids
submission["unstable_prob"] = all_probs
submission["stable_prob"] = 1.0 - all_probs

# 지정된 경로에 저장
submission.to_csv(SAVE_PATH, encoding="utf-8-sig", index=False)

print(f"✅ 제출 파일이 다음 경로에 저장되었습니다: {SAVE_PATH}")
print(submission.head())

# =========================================================
# 14. 로컬 검증 최고 점수 출력
# =========================================================
print(f"\nBest Validation LogLoss: {best_logloss:.6f}")