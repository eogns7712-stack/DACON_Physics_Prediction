# =========================================================
# 1. 라이브러리 및 환경 설정
# =========================================================
import os
import copy
import gc
import random
import warnings
import pandas as pd
import numpy as np
from PIL import Image
from tqdm.auto import tqdm
from sklearn.model_selection import StratifiedKFold

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms

warnings.filterwarnings("ignore")

# --- 데이터 경로 설정  ---
ORIGINAL_DATA_ROOT = "/kaggle/input/datasets/adsfqtwyr/project/project/open"
GEN_SEED2_ROOT = "/kaggle/input/datasets/adsfqtwyr/gen-seed2" # 기존 1000개
NEW_GEN_ROOT = "/kaggle/input/datasets/adsfqtwyr/generate/Generate" # 신규 5000개 폴더 위치

CFG = {
    "IMG_SIZE": 256,
    "EPOCHS": 15,            # K-Fold이므로 에폭을 적절히 조절 (시간 고려)
    "LEARNING_RATE": 3e-5,
    "BATCH_SIZE": 16,
    "SEED": 42,
    "NUM_WORKERS": 0,
    "PATIENCE": 4,
    "DROPOUT": 0.5,
    "N_FOLDS": 5,            # 성능 극대화를 위한 5-Fold
    "WEIGHT_DECAY": 1e-2
}

def seed_everything(seed):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

seed_everything(CFG["SEED"])
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# =========================================================
# 2. 데이터 로드 및 통합 (NameError 방지)
# =========================================================
# 1) 기존 원본 데이터
original_train_df = pd.read_csv(f"{ORIGINAL_DATA_ROOT}/train.csv")

# 2) 기존 생성 데이터 (2,000개)
gen_train_df = pd.read_csv(os.path.join(GEN_SEED2_ROOT, "generated_labels.csv"))

# 3) 신규 생성 데이터 (5,000개) - 사진 속 경로 반영
new_gen_df = pd.read_csv("/kaggle/input/datasets/adsfqtwyr/generate/Generate/generated_labels.csv")

# 모든 데이터 통합
full_train_df = pd.concat([original_train_df, gen_train_df, new_gen_df], ignore_index=True)
val_df = pd.read_csv(f"{ORIGINAL_DATA_ROOT}/dev.csv")
sample_submission = pd.read_csv(f"{ORIGINAL_DATA_ROOT}/sample_submission.csv")

print(f"Total Combined Training Data: {len(full_train_df)}")

# =========================================================
# 3. 커스텀 데이터셋 (경로 자동 할당)
# =========================================================
class MultiViewDataset(Dataset):
    def __init__(self, df, transform=None, is_test=False):
        self.df = df.reset_index(drop=True)
        self.transform = transform
        self.is_test = is_test
        self.label_map = {"stable": 0, "unstable": 1}

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        sample_id = str(row["id"])
        
        if self.is_test:
            folder_path = os.path.join(ORIGINAL_DATA_ROOT, "test", sample_id)
        elif "DEV" in sample_id:
            folder_path = os.path.join(ORIGINAL_DATA_ROOT, "dev", sample_id)
        elif "GEN_" in sample_id:
            # 5,000개 신규 데이터 경로 우선 확인
            new_path = os.path.join(NEW_GEN_ROOT, sample_id)
            if os.path.exists(new_path):
                folder_path = new_path
            else:
                folder_path = os.path.join(GEN_SEED2_ROOT, sample_id)
        else:
            folder_path = os.path.join(ORIGINAL_DATA_ROOT, "train", sample_id)

        views = []
        for name in ["front", "top"]:
            img_path = os.path.join(folder_path, f"{name}.png")
            image = Image.open(img_path).convert("RGB")
            if self.transform:
                image = self.transform(image)
            views.append(image)

        if self.is_test:
            return views, sample_id

        label = torch.tensor(self.label_map[row["label"]], dtype=torch.float32)
        return views, label

# 증강(Augmentation) 설정
train_transform = transforms.Compose([
    transforms.Resize((CFG["IMG_SIZE"], CFG["IMG_SIZE"])),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(degrees=15),
    transforms.ToTensor(),
    transforms.RandomErasing(p=0.2, scale=(0.02, 0.1)),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

test_transform = transforms.Compose([
    transforms.Resize((CFG["IMG_SIZE"], CFG["IMG_SIZE"])),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

# =========================================================
# 5. 모델 정의 
# =========================================================
class GeM(nn.Module):
    def __init__(self, p=3, eps=1e-6):
        super(GeM, self).__init__()
        self.p = nn.Parameter(torch.ones(1)*p)
        self.eps = eps
    def forward(self, x):
        return nn.functional.avg_pool2d(x.clamp(min=self.eps).pow(self.p), (x.size(-2), x.size(-1))).pow(1./self.p)

class MultiViewEfficientNetB3(nn.Module):
    def __init__(self, dropout=0.5):
        super().__init__()
        self.backbone_front = models.efficientnet_b3(weights=models.EfficientNet_B3_Weights.DEFAULT).features
        self.backbone_top = models.efficientnet_b3(weights=models.EfficientNet_B3_Weights.DEFAULT).features
        self.pooling = GeM()
        feat_dim = 1536
        self.classifier = nn.Sequential(
            nn.BatchNorm1d(feat_dim * 2),
            nn.Linear(feat_dim * 2, 512),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(512, 1)
        )
    def forward(self, views):
        f1 = self.pooling(self.backbone_front(views[0])).flatten(1)
        f2 = self.pooling(self.backbone_top(views[1])).flatten(1)
        combined = torch.cat([f1, f2], dim=1)
        return self.classifier(combined)
    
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
        views = [v.to(device) for v in views]
        labels = labels.to(device)
    
        # 수동 Label Smoothing (0.1 수준)
        with torch.no_grad():
            labels = labels * 0.8 + 0.1
    
        optimizer.zero_grad(set_to_none=True)
        with torch.cuda.amp.autocast():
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

# 클래스 가중치 계산
num_pos = (full_train_df["label"] == "unstable").sum()
num_neg = (full_train_df["label"] == "stable").sum()
pos_weight = torch.tensor([num_neg / max(num_pos, 1)], dtype=torch.float32).to(device)

# =========================================================
# 9. 모델 / 손실 / 옵티마이저 / 스케줄러
# =========================================================
model = MultiViewEfficientNetB3(dropout=CFG["DROPOUT"]).to(device)
criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight) # pos_weight는 기존 계산값 사용

optimizer = optim.AdamW(model.parameters(), lr=CFG["LEARNING_RATE"], weight_decay=CFG["WEIGHT_DECAY"])
scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=5, eta_min=1e-6)
scaler = torch.cuda.amp.GradScaler()

# =========================================================
# 5. K-Fold 학습 및 앙상블 실행
# =========================================================
skf = StratifiedKFold(n_splits=CFG["N_FOLDS"], shuffle=True, random_state=CFG["SEED"])
fold_models = []


skf = StratifiedKFold(n_splits=CFG["N_FOLDS"], shuffle=True, random_state=CFG["SEED"])
fold_models = []

for fold, (train_idx, val_idx) in enumerate(skf.split(full_train_df, full_train_df['label'])):
    print(f"\n##### FOLD {fold+1} Training #####")
    
    train_loader = DataLoader(MultiViewDataset(full_train_df.iloc[train_idx], train_transform), 
                              batch_size=CFG["BATCH_SIZE"], shuffle=True, num_workers=CFG["NUM_WORKERS"])
    val_loader = DataLoader(MultiViewDataset(full_train_df.iloc[val_idx], test_transform), 
                            batch_size=CFG["BATCH_SIZE"], shuffle=False, num_workers=CFG["NUM_WORKERS"])
    
    model = MultiViewEfficientNetB3(dropout=CFG["DROPOUT"]).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=CFG["LEARNING_RATE"], weight_decay=CFG["WEIGHT_DECAY"])
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    scaler = torch.cuda.amp.GradScaler()
    
    best_loss = float('inf')
    for epoch in range(1, CFG["EPOCHS"]+1):
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, scaler, device)
        _, val_logloss, val_acc = validate(model, val_loader, criterion, device)
        print(f"Fold{fold} E{epoch} | Val LogLoss: {val_logloss:.4f}")
        if val_logloss < best_loss:
            best_loss = val_logloss
            torch.save(model.state_dict(), f"best_fold{fold}.pth")
    fold_models.append(f"best_fold{fold}.pth")
    
    # =========================================================
# 최종 앙상블 추론 및 제출 파일 생성
# =========================================================
test_dataset = MultiViewDataset(sample_submission, transform=test_transform, is_test=True)
test_loader = DataLoader(test_dataset, batch_size=CFG["BATCH_SIZE"], shuffle=False, num_workers=CFG["NUM_WORKERS"])

final_probs = np.zeros(len(sample_submission))

for m_path in fold_models:
    print(f"Ensembling Model: {m_path}")
    model = MultiViewEfficientNetB3(dropout=CFG["DROPOUT"]).to(device)
    model.load_state_dict(torch.load(m_path))
    model.eval()
    
    fold_probs = []
    with torch.no_grad():
        for views, _ in tqdm(test_loader):
            # views[0]: front, views[1]: top
            v1 = views[0].to(device)
            v2 = views[1].to(device)
            
            with torch.cuda.amp.autocast():
                # 1. 원본 추론
                out_orig = torch.sigmoid(model([v1, v2])).view(-1)
                # 2. TTA (좌우 반전) 추론
                out_flip = torch.sigmoid(model([torch.flip(v1, [3]), torch.flip(v2, [3])])).view(-1)
            
            # 두 예측의 산술 평균
            avg_prob = (out_orig + out_flip) / 2.0
            fold_probs.extend(avg_prob.cpu().numpy())
            
    final_probs += np.array(fold_probs) / len(fold_models)

# 결과 저장
submission = pd.read_csv(f"{ORIGINAL_DATA_ROOT}/sample_submission.csv")
submission["unstable_prob"] = final_probs
submission["stable_prob"] = 1.0 - final_probs

submission.to_csv("ssubmission.csv", index=False)
print("✅ All Folds Ensembled & Submission File Saved!")