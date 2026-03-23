import os
import gc
import cv2
import pandas as pd
import numpy as np
import random
from tqdm.auto import tqdm
from sklearn.model_selection import StratifiedKFold
from collections import defaultdict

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
    # Paths (Kaggle Dataset Paths as requested)
    BASE_DIR = '/content/project_data/project/open'
    TRAIN_CSV = os.path.join(BASE_DIR, 'train.csv')
    TEST_CSV = os.path.join(BASE_DIR, 'test.csv')  # usually sample_submission acts as test.csv
    SAMPLE_SUB = os.path.join(BASE_DIR, 'sample_submission.csv')
    
    TRAIN_DIR = os.path.join(BASE_DIR, 'train')
    TEST_DIR = os.path.join(BASE_DIR, 'test')
    
    # Model
    MODEL_NAME = 'convnext_small.fb_in22k_ft_in1k' # High capacity modern backbone
    IMG_SIZE = 224 # Or 384 if VRAM allows
    NUM_CLASSES = 2
    
    # Training
    EPOCHS = 15
    BATCH_SIZE = 16
    LEARNING_RATE = 2e-4
    WEIGHT_DECAY = 1e-4
    N_FOLDS = 5 # Stratified K-Fold
    SEED = 42
    NUM_WORKERS = 0
    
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

def log_loss_score(true, pred, eps=1e-15):
    pred = np.clip(pred, eps, 1-eps)
    pred = pred / np.sum(pred, axis=1).reshape(-1, 1)        
    loss = -np.sum(true * np.log(pred), axis=1)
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
        
        # Use dynamic dir if assigned to df, else fallback to default (e.g. Test set)
        img_dir = row['img_dir'] if 'img_dir' in row else self.default_img_dir
        
        front_path = os.path.join(img_dir, img_id, 'front.png')
        top_path = os.path.join(img_dir, img_id, 'top.png')
        
        # Open and CVT
        front_img = cv2.imread(front_path)
        front_img = cv2.cvtColor(front_img, cv2.COLOR_BGR2RGB)
        top_img = cv2.imread(top_path)
        top_img = cv2.cvtColor(top_img, cv2.COLOR_BGR2RGB)
        
        if self.transform:
            augmented = self.transform(image=front_img, top_image=top_img)
            front_img = augmented['image']
            top_img = augmented['top_image']
            
        if self.is_test:
            return front_img, top_img
            
        # [unstable_prob, stable_prob]
        label_str = row['label']
        target = np.array([0.0, 1.0], dtype=np.float32) if label_str == 'stable' else np.array([1.0, 0.0], dtype=np.float32)
        
        return front_img, top_img, target

# Heavy augmentation to close the Train(Fixed) -> Dev/Test(Random) gap
def get_train_transforms():
    return A.Compose([
        A.Resize(CFG.IMG_SIZE, CFG.IMG_SIZE),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5), 
        A.ShiftScaleRotate(shift_limit=0.1, scale_limit=0.15, rotate_limit=30, p=0.5),
        A.Perspective(scale=(0.05, 0.1), p=0.5),
        A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5),
        A.HueSaturationValue(hue_shift_limit=20, sat_shift_limit=30, val_shift_limit=20, p=0.5),
        A.CoarseDropout(max_holes=8, max_height=int(CFG.IMG_SIZE*0.1), max_width=int(CFG.IMG_SIZE*0.1), p=0.3),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2()
    ], additional_targets={'top_image': 'image'})

def get_valid_transforms(): # Base Transform
    return A.Compose([
        A.Resize(CFG.IMG_SIZE, CFG.IMG_SIZE),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2()
    ], additional_targets={'top_image': 'image'})

def get_tta_transforms(): # Test Time Augmentation (Flip)
    return A.Compose([
        A.Resize(CFG.IMG_SIZE, CFG.IMG_SIZE),
        A.HorizontalFlip(p=1.0),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2()
    ], additional_targets={'top_image': 'image'})

# ==========================================
# 4. Model Architecture Design
# ==========================================
class GeM(nn.Module):
    def __init__(self, p=3, eps=1e-6):
        super(GeM, self).__init__()
        self.p = nn.Parameter(torch.ones(1)*p)
        self.eps = eps

    def forward(self, x):
        return self.gem(x, p=self.p, eps=self.eps)
        
    def gem(self, x, p=3, eps=1e-6):
        return nn.functional.avg_pool2d(x.clamp(min=eps).pow(p), (x.size(-2), x.size(-1))).pow(1./p)

class DualBranchModel(nn.Module):
    def __init__(self, model_name=CFG.MODEL_NAME, pretrained=True):
        super(DualBranchModel, self).__init__()
        
        # Dual Backbone
        self.backbone_front = timm.create_model(model_name, pretrained=pretrained, num_classes=0, global_pool='')
        self.backbone_top = timm.create_model(model_name, pretrained=pretrained, num_classes=0, global_pool='')
        
        in_features = self.backbone_front.num_features
        self.pooling = GeM() # GeM pooling often excels in fine-grained tasks over AvgPool
        
        # Classifier Head
        self.head = nn.Sequential(
            nn.Linear(in_features * 2, 1024),
            nn.BatchNorm1d(1024),
            nn.GELU(),
            nn.Dropout(0.4),
            nn.Linear(1024, CFG.NUM_CLASSES)
        )
        
    def forward(self, front_img, top_img):
        # Extract features
        front_feat = self.backbone_front(front_img)
        top_feat = self.backbone_top(top_img)
        
        # Pooling
        front_pool = self.pooling(front_feat).flatten(1)
        top_pool = self.pooling(top_feat).flatten(1)
        
        # Concat & Classify
        combined = torch.cat([front_pool, top_pool], dim=1)
        logits = self.head(combined)
        return logits

# ==========================================
# 5. Training Loop (최종 수정본)
# ==========================================
def train_loop(train_df, fold_idx, valid_df): # 인자 이름에 맞춰 내부 로직 수정
    print(f"\n{'='*20} Fold: {fold_idx} {'='*20}")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 전달받은 train_df와 valid_df를 그대로 사용합니다.
    train_dataset = StructuralDataset(train_df, default_img_dir=None, transform=get_train_transforms())
    valid_dataset = StructuralDataset(valid_df, default_img_dir=None, transform=get_valid_transforms())
    
    train_loader = DataLoader(train_dataset, batch_size=CFG.BATCH_SIZE, shuffle=True, num_workers=CFG.NUM_WORKERS, drop_last=True)
    valid_loader = DataLoader(valid_dataset, batch_size=CFG.BATCH_SIZE, shuffle=False, num_workers=CFG.NUM_WORKERS)
    
    model = DualBranchModel(pretrained=True).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=CFG.LEARNING_RATE, weight_decay=CFG.WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=CFG.EPOCHS, T_mult=1, eta_min=1e-6)
    
    scaler = GradScaler()
    best_loss = np.inf
    
    for epoch in range(CFG.EPOCHS):
        model.train()
        train_loss = 0
        for front_img, top_img, targets in tqdm(train_loader, desc=f"Train Ep {epoch+1}", leave=False):
            front_img, top_img, targets = front_img.to(device), top_img.to(device), targets.to(device)
            optimizer.zero_grad()
            with autocast():
                outputs = model(front_img, top_img)
                loss = criterion(outputs, targets)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            train_loss += loss.item() * CFG.BATCH_SIZE
        train_loss /= len(train_loader.dataset)
        
        model.eval()
        valid_loss = 0
        all_preds, all_targets = [], []
        with torch.no_grad():
            for front_img, top_img, targets in tqdm(valid_loader, desc=f"Valid Ep {epoch+1}", leave=False):
                front_img, top_img, targets = front_img.to(device), top_img.to(device), targets.to(device)
                with autocast():
                    outputs = model(front_img, top_img)
                    loss = criterion(outputs, targets)
                valid_loss += loss.item() * front_img.size(0)
                preds = torch.softmax(outputs, dim=1).detach().cpu().numpy()
                all_preds.extend(preds)
                all_targets.extend(targets.cpu().numpy())
                
        valid_loss /= len(valid_loader.dataset)
        val_log_loss = log_loss_score(np.array(all_targets), np.array(all_preds))
        scheduler.step()
        
        print(f"Epoch {epoch+1} | Train Loss: {train_loss:.4f} | Valid Loss: {valid_loss:.4f} | Valid LogLoss: {val_log_loss:.4f}")
        
        if val_log_loss < best_loss:
            best_loss = val_log_loss
            torch.save(model.state_dict(), os.path.join(CFG.SAVE_DIR, f'best_fold{fold_idx}.pth'))
            
    del model, train_loader, valid_loader
    gc.collect()
    torch.cuda.empty_cache()

# ==========================================
# 6. Main Execution Pipeline
# ==========================================
def main_pipeline():
    seed_everything(CFG.SEED)
    
    # 1. Load Data
    print("Loading Data with Dev Weighting...")
    train_df_raw = pd.read_csv(CFG.TRAIN_CSV)
    train_df_raw['img_dir'] = CFG.TRAIN_DIR
    train_df_raw['is_dev'] = 0 # 원본 구분용

    try:
        dev_df_raw = pd.read_csv(os.path.join(CFG.BASE_DIR, 'dev.csv'))
        dev_df_raw['img_dir'] = os.path.join(CFG.BASE_DIR, 'dev')
        dev_df_raw['is_dev'] = 1 # 개발 데이터 구분용
        
        # 순수한 상태에서 Fold 먼저 할당 (Leakage 방지)
        full_df = pd.concat([train_df_raw, dev_df_raw], ignore_index=True)
        skf = StratifiedKFold(n_splits=CFG.N_FOLDS, shuffle=True, random_state=CFG.SEED)
        full_df['fold'] = -1
        for fold, (_, val_idx) in enumerate(skf.split(full_df, full_df['label'])):
            full_df.loc[val_idx, 'fold'] = fold
            
        print(f"Initial Merge: {len(full_df)} samples.")
    except Exception as e:
        print(f"Error merging dev.csv: {e}")
        return

    best_losses = [] # 각 폴드의 베스트 점수 기록용
    
    for fold in range(CFG.N_FOLDS):
        # 현재 Fold 데이터 분리
        train_data = full_df[full_df['fold'] != fold].reset_index(drop=True)
        valid_data = full_df[full_df['fold'] == fold].reset_index(drop=True)
        
        # [핵심] Train 세트 내의 Dev 데이터만 10배 가중치 (9번 더 복제)
        dev_in_train = train_data[train_data['is_dev'] == 1]
        train_weighted = pd.concat([train_data] + [dev_in_train] * 9, ignore_index=True)
        
        # 학습 실행 (학습 함수가 best_loss를 반환하도록 수정하거나 기록 로직 필요)
        # 여기서는 예시로 train_loop 내에서 파일로 저장된 값을 가져온다고 가정
        train_loop(train_weighted, fold, valid_data)
        
    print("\nTraining Complete! Proceeding to Inference with Ensemble and TTA...")
    
    # 4. Inference & Submission
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    sub_df = pd.read_csv(CFG.SAMPLE_SUB)
    
    test_dataset_base = StructuralDataset(sub_df, default_img_dir=CFG.TEST_DIR, transform=get_valid_transforms(), is_test=True)
    test_loader_base = DataLoader(test_dataset_base, batch_size=CFG.BATCH_SIZE*2, shuffle=False, num_workers=CFG.NUM_WORKERS)
    
    test_dataset_tta = StructuralDataset(sub_df, default_img_dir=CFG.TEST_DIR, transform=get_tta_transforms(), is_test=True)
    test_loader_tta = DataLoader(test_dataset_tta, batch_size=CFG.BATCH_SIZE*2, shuffle=False, num_workers=CFG.NUM_WORKERS)
    
    loaders = [test_loader_base, test_loader_tta]
       
    # [수정 포인트 1] 각 Fold별로 기록된 최저 Valid LogLoss 값을 입력하세요.
    # 학습 로그에서 확인한 각 Fold의 Best Valid LogLoss 수치를 아래 리스트에 넣습니다.
    # 예시 수치입니다. 실제 본인의 Fold 0~4 결과로 교체하세요!
    fold_log_losses = [0.0227, 0.0003, 0.0084, 0.0151, 0.0060] 
    
    # [수정 포인트 2] 성능 기반 가중치 계산 (Softmax 방식 또는 역수 방식)
    # Loss가 낮을수록 가중치가 커지도록 '역수'를 취합니다.
    weights = [1.0 / (loss + 1e-6) for loss in fold_log_losses]
    norm_weights = [w / sum(weights) for w in weights] # 가중치 합이 1이 되도록 정규화
    
    print(f"Applying Weighted Ensemble | Weights: {norm_weights}")

    ensemble_preds = np.zeros((len(sub_df), CFG.NUM_CLASSES))
    
    for fold in range(CFG.N_FOLDS):
        model = DualBranchModel(pretrained=False).to(device)
        model.load_state_dict(torch.load(os.path.join(CFG.SAVE_DIR, f'best_fold{fold}.pth')))
        model.eval()
        
        # Test Time Augmentation loop
        fold_preds = np.zeros((len(sub_df), CFG.NUM_CLASSES))
        with torch.no_grad():
            for loader_idx, loader in enumerate(loaders):
                tta_preds = []
                for front_img, top_img in tqdm(loader, desc=f"Fold {fold} | TTA {loader_idx}", leave=False):
                    front_img, top_img = front_img.to(device), top_img.to(device)
                    with autocast():
                        outputs = model(front_img, top_img)
                    preds = torch.softmax(outputs, dim=1).cpu().numpy()
                    tta_preds.extend(preds)
                fold_preds += np.array(tta_preds) / len(loaders) # Average TTA
                
        # [수정 포인트 3] 산술 평균(/ CFG.N_FOLDS) 대신 가중치 곱산 적용
        ensemble_preds += (fold_preds * norm_weights[fold])
        
    # Formatting
    eps = 1e-15
    pred = np.clip(ensemble_preds, eps, 1-eps)
    pred = pred / np.sum(pred, axis=1).reshape(-1, 1)
    
    sub_df['unstable_prob'] = pred[:, 0]
    sub_df['stable_prob'] = pred[:, 1]
    
    sub_df.to_csv('submission.csv', index=False)
    print("Ensemble inference finished! submission.csv saved.")

if __name__ == '__main__':
    main_pipeline()
