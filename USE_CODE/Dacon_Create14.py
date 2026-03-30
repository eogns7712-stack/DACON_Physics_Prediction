# 개선사항
# Early Stopping 제거
# best model 선정방식 변경 : combined_score = (train_loss * 0.3) + (val_log_loss * 0.7)으로 best model 선정
# 검증셋 : (train + dev + gen)데이터 수의 20%만큼 dev+train에서 분리
# 학습셋 : 검증셋에 사용되지않는 train데이터 + gen데이터 ( dev는 학습에 사용 x )
# 이번 실험에서는 gen 1000개만 사용
# 검증셋 : (1000 + 1000 + 100)의 20% 420개( dev100 + train 320 )
# 학습셋 : gen 1000 + train 680
import os
import gc
import cv2
import math
import pandas as pd
import numpy as np
import random
from tqdm.auto import tqdm
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import WeightedRandomSampler

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.cuda.amp import autocast, GradScaler

import albumentations as A
from albumentations.pytorch import ToTensorV2
import timm

import warnings
warnings.filterwarnings('ignore')

# ==========================================
# 1. Configuration
# ==========================================
class CFG:
    # Paths
    BASE_DIR = '/content/project_data/project/open'
    TRAIN_CSV = os.path.join(BASE_DIR, 'train.csv')
    SAMPLE_SUB = os.path.join(BASE_DIR, 'sample_submission.csv')

    TRAIN_DIR = os.path.join(BASE_DIR, 'train')
    TEST_DIR = os.path.join(BASE_DIR, 'test')
    DEV_CSV = os.path.join(BASE_DIR, 'dev.csv')
    DEV_DIR = os.path.join(BASE_DIR, 'dev')

    # Model
    MODEL_NAME = 'convnext_small.fb_in22k_ft_in1k'
    IMG_SIZE = 384
    NUM_CLASSES = 1

    # Training
    EPOCHS = 20
    BATCH_SIZE = 8
    LEARNING_RATE = 2e-4
    WEIGHT_DECAY = 1e-4
    N_FOLDS = 5
    SEED = 42
    NUM_WORKERS = 0

    # Weighted sampler
    USE_WEIGHTED_SAMPLER = True
    DEV_SAMPLE_WEIGHT = 2.0
    TRAIN_SAMPLE_WEIGHT = 1.0

    # Early stopping
    EARLY_STOPPING_PATIENCE = 5
    EARLY_STOPPING_MIN_DELTA = 1e-4

    # Checkpoints
    SAVE_DIR = './models'

os.makedirs(CFG.SAVE_DIR, exist_ok=True)

# ==========================================
# 2. Utils & Metric
# ==========================================
def seed_everything(seed=42):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def binary_log_loss_score(y_true, y_pred, eps=1e-7):
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)

    y_pred = np.clip(y_pred, eps, 1.0 - eps)
    loss = -(y_true * np.log(y_pred) + (1.0 - y_true) * np.log(1.0 - y_pred))
    return np.mean(loss)


# ==========================================
# 3. Dataset & Augmentation
# ==========================================
class StructuralDataset(Dataset):
    def __init__(self, df, default_img_dir=None, transform=None, is_test=False):
        self.df = df.reset_index(drop=True)
        self.default_img_dir = default_img_dir
        self.transform = transform
        self.is_test = is_test

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_id = row['id']

        # row에 img_dir이 있으면 우선 사용
        img_dir = row['img_dir'] if 'img_dir' in row.index else self.default_img_dir

        front_path = os.path.join(img_dir, img_id, 'front.png')
        top_path = os.path.join(img_dir, img_id, 'top.png')

        front_img = cv2.imread(front_path)
        top_img = cv2.imread(top_path)

        if front_img is None:
            raise FileNotFoundError(f"front image not found: {front_path}")
        if top_img is None:
            raise FileNotFoundError(f"top image not found: {top_path}")

        front_img = cv2.cvtColor(front_img, cv2.COLOR_BGR2RGB)
        top_img = cv2.cvtColor(top_img, cv2.COLOR_BGR2RGB)

        if self.transform:
            augmented = self.transform(image=front_img, top_image=top_img)
            front_img = augmented['image']
            top_img = augmented['top_image']

        if self.is_test:
            return front_img, top_img

        # stable=1, unstable=0
        label_str = row['label']
        target = 1.0 if label_str == 'stable' else 0.0
        target = np.float32(target)

        return front_img, top_img, target


def get_train_transforms():
    return A.Compose([
        A.Resize(CFG.IMG_SIZE, CFG.IMG_SIZE),
        A.HorizontalFlip(p=0.5),
        A.ShiftScaleRotate(
            shift_limit=0.03,
            scale_limit=0.05,
            rotate_limit=8,
            border_mode=cv2.BORDER_CONSTANT,
            p=0.3
        ),
        A.RandomBrightnessContrast(
            brightness_limit=0.1,
            contrast_limit=0.1,
            p=0.3
        ),
        A.Normalize(mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225]),
        ToTensorV2()
    ], additional_targets={'top_image': 'image'})


def get_valid_transforms():
    return A.Compose([
        A.Resize(CFG.IMG_SIZE, CFG.IMG_SIZE),
        A.Normalize(mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225]),
        ToTensorV2()
    ], additional_targets={'top_image': 'image'})


def get_tta_transforms():
    return A.Compose([
        A.Resize(CFG.IMG_SIZE, CFG.IMG_SIZE),
        A.HorizontalFlip(p=1.0),
        A.Normalize(mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225]),
        ToTensorV2()
    ], additional_targets={'top_image': 'image'})


# ==========================================
# 4. Model
# ==========================================
class GeM(nn.Module):
    def __init__(self, p=3.0, eps=1e-6):
        super().__init__()
        self.p = nn.Parameter(torch.ones(1) * p)
        self.eps = eps

    def forward(self, x):
        return nn.functional.avg_pool2d(
            x.clamp(min=self.eps).pow(self.p),
            kernel_size=(x.size(-2), x.size(-1))
        ).pow(1.0 / self.p)


class DualBranchModel(nn.Module):
    def __init__(self, model_name=CFG.MODEL_NAME, pretrained=True):
        super().__init__()

        self.backbone_front = timm.create_model(
            model_name,
            pretrained=pretrained,
            num_classes=0,
            global_pool=''
        )
        self.backbone_top = timm.create_model(
            model_name,
            pretrained=pretrained,
            num_classes=0,
            global_pool=''
        )

        in_features = self.backbone_front.num_features
        self.pooling = GeM()

        self.head = nn.Sequential(
            nn.Linear(in_features * 2, 1024),
            nn.BatchNorm1d(1024),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(1024, 1)
        )

    def forward(self, front_img, top_img):
        front_feat = self.pooling(self.backbone_front(front_img)).flatten(1)
        top_feat = self.pooling(self.backbone_top(top_img)).flatten(1)

        x = torch.cat([front_feat, top_feat], dim=1)
        x = self.head(x).squeeze(1)  # (B,)
        return x


# ==========================================
# 5. Train / Valid Functions
# ==========================================
def train_one_epoch(model, loader, optimizer, criterion, device, scaler):
    model.train()
    running_loss = 0.0

    pbar = tqdm(loader, total=len(loader), desc='Train', leave=False)
    for front_img, top_img, targets in pbar:
        front_img = front_img.to(device, non_blocking=True)
        top_img = top_img.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True).float()

        optimizer.zero_grad(set_to_none=True)

        with autocast():
            outputs = model(front_img, top_img)
            loss = criterion(outputs, targets)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        running_loss += loss.item() * front_img.size(0)
        pbar.set_postfix(loss=f"{loss.item():.4f}")

    epoch_loss = running_loss / len(loader.dataset)
    return epoch_loss


def valid_one_epoch(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0

    all_targets = []
    all_probs = []

    pbar = tqdm(loader, total=len(loader), desc='Valid', leave=False)
    with torch.no_grad():
        for front_img, top_img, targets in pbar:
            front_img = front_img.to(device, non_blocking=True)
            top_img = top_img.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True).float()

            with autocast():
                outputs = model(front_img, top_img)
                loss = criterion(outputs, targets)

            probs = torch.sigmoid(outputs.float())

            running_loss += loss.item() * front_img.size(0)
            all_targets.extend(targets.detach().cpu().numpy().astype(np.float64))
            all_probs.extend(probs.detach().cpu().numpy().astype(np.float64))

    val_loss = running_loss / len(loader.dataset)
    val_log_loss = binary_log_loss_score(
        np.array(all_targets, dtype=np.float64),
        np.array(all_probs, dtype=np.float64)
    )

    return val_loss, val_log_loss


def train_loop(train_df, fold_idx, valid_df):
    print(f"\n{'=' * 20} Fold: {fold_idx} {'=' * 20}")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    train_dataset = StructuralDataset(train_df, transform=get_train_transforms())
    valid_dataset = StructuralDataset(valid_df, transform=get_valid_transforms())

    if CFG.USE_WEIGHTED_SAMPLER:
        sample_weights = train_df['is_dev'].map({0: CFG.TRAIN_SAMPLE_WEIGHT, 1: CFG.DEV_SAMPLE_WEIGHT}).values
        sampler = WeightedRandomSampler(weights=torch.DoubleTensor(sample_weights), num_samples=len(sample_weights), replacement=True)
        train_loader = DataLoader(train_dataset, batch_size=CFG.BATCH_SIZE, sampler=sampler, num_workers=CFG.NUM_WORKERS, drop_last=True, pin_memory=True)
    else:
        train_loader = DataLoader(train_dataset, batch_size=CFG.BATCH_SIZE, shuffle=True, num_workers=CFG.NUM_WORKERS, drop_last=True, pin_memory=True)

    valid_loader = DataLoader(valid_dataset, batch_size=CFG.BATCH_SIZE, shuffle=False, num_workers=CFG.NUM_WORKERS, pin_memory=True)

    model = DualBranchModel(pretrained=True).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=CFG.LEARNING_RATE, weight_decay=CFG.WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=CFG.EPOCHS, T_mult=1, eta_min=1e-6)
    scaler = GradScaler()

    best_combined_score = np.inf

    for epoch in range(CFG.EPOCHS):
        print(f"\n[Fold {fold_idx}] Epoch {epoch + 1}/{CFG.EPOCHS}")

        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, device, scaler)
        val_loss, val_log_loss = valid_one_epoch(model, valid_loader, criterion, device)
        scheduler.step()

        # [요청사항 반영] Score = Train 0.3 + Val 0.7
        combined_score = (train_loss * 0.3) + (val_log_loss * 0.7)

        current_lr = optimizer.param_groups[0]['lr']
        print(f"Fold {fold_idx} | Train: {train_loss:.6f} | Val: {val_log_loss:.6f} | Score: {combined_score:.6f} | LR: {current_lr:.8f}")

        # Best Model 저장 (Early Stopping 없이 끝까지 진행하며 최적점 포착)
        if combined_score < best_combined_score:
            best_combined_score = combined_score
            save_path = os.path.join(CFG.SAVE_DIR, f'best_fold{fold_idx}.pth')
            torch.save(model.state_dict(), save_path)
            print(f"  -> ⭐ Best Score Model Saved (Score: {combined_score:.6f})")

    del model, train_loader, valid_loader; gc.collect(); torch.cuda.empty_cache()
    return best_combined_score

def main_pipeline():
    seed_everything(CFG.SEED)

    # 1. 데이터 로드 및 전처리
    train_df = pd.read_csv(CFG.TRAIN_CSV)
    train_df['img_dir'] = CFG.TRAIN_DIR
    train_df['is_dev'] = 0
    dev_df = pd.read_csv(CFG.DEV_CSV)
    dev_df['img_dir'] = CFG.DEV_DIR
    dev_df['is_dev'] = 1

    GEN_BASE_DIR = '/content/newLabel_Dataset/newLabel_Dataset'
    gen_df = pd.read_csv(os.path.join(GEN_BASE_DIR, 'physics_labels.csv')).rename(columns={'sample_id': 'id'}).head(1000)
    gen_df['img_dir'] = GEN_BASE_DIR
    gen_df['is_dev'] = 0

    # 2. 전체(T+D+G) 20% 검증셋 기준 설정
    total_all = len(train_df) + len(dev_df) + len(gen_df)
    target_val_size = int(total_all * 0.2)
    needed_train_val = target_val_size - len(dev_df)

    # 3. K-Fold 분할
    train_df['fold'] = -1
    skf = StratifiedKFold(n_splits=CFG.N_FOLDS, shuffle=True, random_state=CFG.SEED)
    for fold, (_, val_idx) in enumerate(skf.split(train_df, train_df['label'])):
        train_df.loc[val_idx, 'fold'] = fold

    fold_scores = []
    for fold in range(CFG.N_FOLDS):
        v_train_base = train_df[train_df['fold'] == fold]
        other_train = train_df[train_df['fold'] != fold]

        # 부족분 무작위 추출 (중복 방지)
        v_train_extra = other_train.sample(n=max(0, needed_train_val - len(v_train_base)), random_state=CFG.SEED)
        valid_data = pd.concat([v_train_base, v_train_extra, dev_df], ignore_index=True)

        # 학습셋 = 검증에 안 쓰인 Train + 모든 GEN
        used_ids = valid_data['id'].unique()
        t_train = train_df[~train_df['id'].isin(used_ids)]
        train_data = pd.concat([t_train, gen_df], ignore_index=True)

        print(f"\n[Fold {fold}] Valid Size: {len(valid_data)} ({len(valid_data)/total_all:.1%}) | Train Size: {len(train_data)}")

        best_score = train_loop(train_data, fold, valid_data)
        fold_scores.append(best_score)

    # 4. 앙상블 인퍼런스
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    sub_df = pd.read_csv(CFG.SAMPLE_SUB)
    test_dataset = StructuralDataset(sub_df, default_img_dir=CFG.TEST_DIR, transform=get_valid_transforms(), is_test=True)
    test_loader = DataLoader(test_dataset, batch_size=CFG.BATCH_SIZE * 2, shuffle=False)

    # fold_scores를 기반으로 가중치 계산
    weights = [1.0 / (score + 1e-8) for score in fold_scores]
    norm_weights = np.array(weights) / np.sum(weights)
    ensemble_stable_preds = np.zeros(len(sub_df), dtype=np.float32)

    for fold in range(CFG.N_FOLDS):
        model = DualBranchModel(pretrained=False).to(device)
        ckpt_path = os.path.join(CFG.SAVE_DIR, f'best_fold{fold}.pth')
        if os.path.exists(ckpt_path):
            model.load_state_dict(torch.load(ckpt_path, map_location=device))
            model.eval()
            fold_preds = predict_with_loader_simple(model, test_loader, device)
            ensemble_stable_preds += fold_preds * norm_weights[fold]
        del model; gc.collect(); torch.cuda.empty_cache()

    # 결과 저장
    ensemble_stable_preds = np.clip(ensemble_stable_preds, 1e-15, 1 - 1e-15)
    sub_df['unstable_prob'] = 1.0 - ensemble_stable_preds
    sub_df['stable_prob'] = ensemble_stable_preds
    sub_df.to_csv('submission_weighted_score.csv', index=False)
    print("\n✅ All processes finished. Submission file saved.")

def predict_with_loader_simple(model, loader, device):
    preds = []
    model.eval()
    with torch.no_grad():
        for front_img, top_img in tqdm(loader, total=len(loader), desc='Predict', leave=False):
            front_img = front_img.to(device)
            top_img = top_img.to(device)
            with autocast():
                outputs = model(front_img, top_img)
            probs = torch.sigmoid(outputs.float())
            preds.extend(probs.cpu().numpy())
    return np.array(preds, dtype=np.float32)

if __name__ == '__main__':
    main_pipeline()