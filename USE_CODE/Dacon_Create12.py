# fusion(diff+product) + feature normalize + strong augmentation + temperature scaling + TTA + 5-fold weighted ensemble
# only train100 + dev 100*3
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
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.cuda.amp import autocast, GradScaler

import albumentations as A
from albumentations.pytorch import ToTensorV2
import timm

import warnings
warnings.filterwarnings("ignore")


# ==========================================
# 1. Configuration
# ==========================================
class CFG:
    # Paths
    BASE_DIR = "/content/project_data/project/open"
    TRAIN_CSV = os.path.join(BASE_DIR, "train.csv")
    SAMPLE_SUB = os.path.join(BASE_DIR, "sample_submission.csv")

    TRAIN_DIR = os.path.join(BASE_DIR, "train")
    TEST_DIR = os.path.join(BASE_DIR, "test")
    DEV_CSV = os.path.join(BASE_DIR, "dev.csv")
    DEV_DIR = os.path.join(BASE_DIR, "dev")

    # Model
    MODEL_NAME = "convnext_small.fb_in22k_ft_in1k"
    IMG_SIZE = 384
    NUM_CLASSES = 1

    # Training
    EPOCHS = 15
    BATCH_SIZE = 4
    LEARNING_RATE = 2e-4
    WEIGHT_DECAY = 1e-4
    N_FOLDS = 5
    SEED = 42
    NUM_WORKERS = 0

    # Weighted sampler
    USE_WEIGHTED_SAMPLER = True
    DEV_SAMPLE_WEIGHT = 3.0
    TRAIN_SAMPLE_WEIGHT = 1.0

    # Early stopping
    EARLY_STOPPING_PATIENCE = 5
    EARLY_STOPPING_MIN_DELTA = 1e-4

    # Checkpoints
    SAVE_DIR = "./models"


os.makedirs(CFG.SAVE_DIR, exist_ok=True)


# ==========================================
# 2. Utils
# ==========================================
def seed_everything(seed=42):
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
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


def tune_temperature(model, loader, device):
    model.eval()
    logits_list = []
    targets_list = []

    with torch.no_grad():
        for front_img, top_img, targets in loader:
            front_img = front_img.to(device, non_blocking=True)
            top_img = top_img.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True).float()

            outputs = model(front_img, top_img)
            logits_list.append(outputs)
            targets_list.append(targets)

    logits = torch.cat(logits_list)
    targets = torch.cat(targets_list)

    # temperature > 0 보장
    log_temperature = nn.Parameter(torch.zeros(1, device=device))
    optimizer = torch.optim.LBFGS([log_temperature], lr=0.01, max_iter=50)

    def closure():
        optimizer.zero_grad()
        temperature = torch.exp(log_temperature)
        loss = nn.BCEWithLogitsLoss()(logits / temperature, targets)
        loss.backward()
        return loss

    optimizer.step(closure)
    temperature = torch.exp(log_temperature).detach()

    print(f"Optimal temperature: {temperature.item():.6f}")
    return temperature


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
        img_id = str(row["id"])

        img_dir = row["img_dir"] if "img_dir" in row.index else self.default_img_dir

        front_path = os.path.join(img_dir, img_id, "front.png")
        top_path = os.path.join(img_dir, img_id, "top.png")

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
            front_img = augmented["image"]
            top_img = augmented["top_image"]

        if self.is_test:
            return front_img, top_img

        target = 1.0 if str(row["label"]).lower().strip() == "stable" else 0.0
        return front_img, top_img, np.float32(target)


def get_train_transforms():
    return A.Compose([
        A.Resize(CFG.IMG_SIZE, CFG.IMG_SIZE),

        A.HorizontalFlip(p=0.5),

        A.ShiftScaleRotate(
            shift_limit=0.05,
            scale_limit=0.10,
            rotate_limit=15,
            border_mode=cv2.BORDER_CONSTANT,
            p=0.5
        ),

        A.RandomBrightnessContrast(
            brightness_limit=0.20,
            contrast_limit=0.20,
            p=0.5
        ),

        A.HueSaturationValue(
            hue_shift_limit=10,
            sat_shift_limit=15,
            val_shift_limit=10,
            p=0.3
        ),

        A.GaussNoise(p=0.2),

        A.CoarseDropout(
            max_holes=8,
            max_height=int(CFG.IMG_SIZE * 0.08),
            max_width=int(CFG.IMG_SIZE * 0.08),
            min_holes=1,
            min_height=int(CFG.IMG_SIZE * 0.03),
            min_width=int(CFG.IMG_SIZE * 0.03),
            fill_value=0,
            p=0.2
        ),

        A.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        ),
        ToTensorV2()
    ], additional_targets={"top_image": "image"})


def get_valid_transforms():
    return A.Compose([
        A.Resize(CFG.IMG_SIZE, CFG.IMG_SIZE),
        A.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        ),
        ToTensorV2()
    ], additional_targets={"top_image": "image"})


def get_tta_transforms():
    return A.Compose([
        A.Resize(CFG.IMG_SIZE, CFG.IMG_SIZE),
        A.HorizontalFlip(p=1.0),
        A.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        ),
        ToTensorV2()
    ], additional_targets={"top_image": "image"})


# ==========================================
# 4. Model
# ==========================================
class GeM(nn.Module):
    def __init__(self, p=3.0, eps=1e-6):
        super().__init__()
        self.p = nn.Parameter(torch.ones(1) * p)
        self.eps = eps

    def forward(self, x):
        return F.avg_pool2d(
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
            global_pool=""
        )
        self.backbone_top = timm.create_model(
            model_name,
            pretrained=pretrained,
            num_classes=0,
            global_pool=""
        )

        in_features = self.backbone_front.num_features
        self.pooling = GeM()

        fusion_dim = in_features * 4

        self.head = nn.Sequential(
            nn.Linear(fusion_dim, 1024),
            nn.BatchNorm1d(1024),
            nn.GELU(),
            nn.Dropout(0.3),

            nn.Linear(1024, 256),
            nn.BatchNorm1d(256),
            nn.GELU(),
            nn.Dropout(0.2),

            nn.Linear(256, 1)
        )

    def forward(self, front_img, top_img):
        f_feat = self.pooling(self.backbone_front(front_img)).flatten(1)
        t_feat = self.pooling(self.backbone_top(top_img)).flatten(1)

        # fusion 안정화
        f_feat = F.normalize(f_feat, p=2, dim=1)
        t_feat = F.normalize(t_feat, p=2, dim=1)

        diff_feat = torch.abs(f_feat - t_feat)
        prod_feat = f_feat * t_feat

        x = torch.cat([f_feat, t_feat, diff_feat, prod_feat], dim=1)
        return self.head(x).squeeze(1)


# ==========================================
# 5. Train / Valid / Inference
# ==========================================
def train_one_epoch(model, loader, optimizer, criterion, device, scaler):
    model.train()
    running_loss = 0.0

    pbar = tqdm(loader, total=len(loader), desc="Train", leave=False)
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

    return running_loss / len(loader.dataset)


def valid_one_epoch(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    all_targets = []
    all_probs = []

    pbar = tqdm(loader, total=len(loader), desc="Valid", leave=False)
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
            all_targets.extend(targets.cpu().numpy().astype(np.float64))
            all_probs.extend(probs.cpu().numpy().astype(np.float64))

    val_loss = running_loss / len(loader.dataset)
    val_logloss = binary_log_loss_score(all_targets, all_probs)

    return val_loss, val_logloss


def predict_with_loader(model, loader, device, temperature):
    preds = []
    model.eval()

    with torch.no_grad():
        for front_img, top_img in tqdm(loader, total=len(loader), desc="Infer", leave=False):
            front_img = front_img.to(device, non_blocking=True)
            top_img = top_img.to(device, non_blocking=True)

            outputs = model(front_img, top_img) / temperature
            probs = torch.sigmoid(outputs)
            preds.extend(probs.cpu().tolist())

    return np.array(preds, dtype=np.float32)


def train_loop(train_data, valid_data, fold_idx):
    train_ds = StructuralDataset(
        train_data,
        transform=get_train_transforms(),
        is_test=False
    )
    valid_ds = StructuralDataset(
        valid_data,
        transform=get_valid_transforms(),
        is_test=False
    )

    if CFG.USE_WEIGHTED_SAMPLER:
        sample_weights = train_data["is_dev"].map({
            0: CFG.TRAIN_SAMPLE_WEIGHT,
            1: CFG.DEV_SAMPLE_WEIGHT
        }).values

        sampler = WeightedRandomSampler(
            weights=torch.DoubleTensor(sample_weights),
            num_samples=len(sample_weights),
            replacement=True
        )

        train_loader = DataLoader(
            train_ds,
            batch_size=CFG.BATCH_SIZE,
            sampler=sampler,
            num_workers=CFG.NUM_WORKERS,
            pin_memory=torch.cuda.is_available()
        )
    else:
        train_loader = DataLoader(
            train_ds,
            batch_size=CFG.BATCH_SIZE,
            shuffle=True,
            num_workers=CFG.NUM_WORKERS,
            pin_memory=torch.cuda.is_available()
        )

    valid_loader = DataLoader(
        valid_ds,
        batch_size=CFG.BATCH_SIZE,
        shuffle=False,
        num_workers=CFG.NUM_WORKERS,
        pin_memory=torch.cuda.is_available()
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = DualBranchModel(pretrained=True).to(device)

    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=CFG.LEARNING_RATE,
        weight_decay=CFG.WEIGHT_DECAY
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer,
        T_0=CFG.EPOCHS,
        eta_min=1e-6
    )
    scaler = GradScaler()

    best_loss = np.inf
    patience_counter = 0

    for epoch in range(CFG.EPOCHS):
        train_loss = train_one_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            criterion=criterion,
            device=device,
            scaler=scaler
        )

        val_loss, val_logloss = valid_one_epoch(
            model=model,
            loader=valid_loader,
            criterion=criterion,
            device=device
        )

        scheduler.step()

        print(
            f"[Fold {fold_idx}] Epoch {epoch + 1}/{CFG.EPOCHS} | "
            f"Train Loss: {train_loss:.6f} | "
            f"Val Loss: {val_loss:.6f} | "
            f"Val LogLoss: {val_logloss:.6f}"
        )

        if val_logloss < best_loss - CFG.EARLY_STOPPING_MIN_DELTA:
            best_loss = val_logloss
            patience_counter = 0

            temperature = tune_temperature(model, valid_loader, device)

            # 보정 후 logloss도 참고 출력
            calibrated_probs = []
            calibrated_targets = []
            model.eval()
            with torch.no_grad():
                for front_img, top_img, targets in valid_loader:
                    front_img = front_img.to(device, non_blocking=True)
                    top_img = top_img.to(device, non_blocking=True)
                    targets = targets.to(device, non_blocking=True).float()

                    logits = model(front_img, top_img) / temperature
                    probs = torch.sigmoid(logits)

                    calibrated_probs.extend(probs.cpu().numpy().astype(np.float64))
                    calibrated_targets.extend(targets.cpu().numpy().astype(np.float64))

            calibrated_logloss = binary_log_loss_score(calibrated_targets, calibrated_probs)

            save_path = os.path.join(CFG.SAVE_DIR, f"best_fold{fold_idx}.pth")
            torch.save(
                {
                    "model": model.state_dict(),
                    "temperature": temperature.cpu()
                },
                save_path
            )

            print(
                f"  -> Best model saved to {save_path} | "
                f"temp={temperature.item():.4f} | "
                f"calibrated_log_loss={calibrated_logloss:.6f}"
            )
        else:
            patience_counter += 1
            print(f"  -> No improvement. patience = {patience_counter}/{CFG.EARLY_STOPPING_PATIENCE}")

            if patience_counter >= CFG.EARLY_STOPPING_PATIENCE:
                print(f"  -> Early stopping triggered on fold {fold_idx}.")
                break

    del model, train_loader, valid_loader, train_ds, valid_ds
    gc.collect()
    torch.cuda.empty_cache()

    return best_loss


# ==========================================
# 6. Main Pipeline
# ==========================================
def main_pipeline():
    seed_everything(CFG.SEED)

    # Load train + dev
    train_df = pd.read_csv(CFG.TRAIN_CSV)
    train_df["img_dir"] = CFG.TRAIN_DIR
    train_df["is_dev"] = 0

    dev_df = pd.read_csv(CFG.DEV_CSV)
    dev_df["img_dir"] = CFG.DEV_DIR
    dev_df["is_dev"] = 1

    full_df = pd.concat([train_df, dev_df], ignore_index=True)
    full_df["label"] = full_df["label"].astype(str).str.lower().str.strip()
    full_df["fold"] = -1

    print(f"Dataset Loaded: Total={len(full_df)}")
    print(full_df["label"].value_counts())

    # KFold split
    skf = StratifiedKFold(
        n_splits=CFG.N_FOLDS,
        shuffle=True,
        random_state=CFG.SEED
    )

    for fold, (_, val_idx) in enumerate(skf.split(full_df, full_df["label"])):
        full_df.loc[val_idx, "fold"] = fold

    # Train folds
    fold_log_losses = []

    for fold in range(CFG.N_FOLDS):
        train_data = full_df[full_df["fold"] != fold].reset_index(drop=True)
        valid_data = full_df[full_df["fold"] == fold].reset_index(drop=True)

        print(f"\n========== Fold {fold} ==========")
        print(f"Train={len(train_data)}, Valid={len(valid_data)}")
        print("Train label dist:")
        print(train_data["label"].value_counts())
        print("Valid label dist:")
        print(valid_data["label"].value_counts())

        best_loss = train_loop(train_data, valid_data, fold)
        fold_log_losses.append(best_loss)

    print("\nfold_log_losses:", fold_log_losses)

    # Weighted ensemble weights
    weights = [1.0 / (loss + 1e-8) for loss in fold_log_losses]
    norm_weights = np.array(weights, dtype=np.float32) / np.sum(weights)
    print("Fold ensemble weights:", norm_weights)

    # Inference
    print("\nStarting inference...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sub_df = pd.read_csv(CFG.SAMPLE_SUB)

    # base loader
    test_ds_base = StructuralDataset(
        sub_df,
        default_img_dir=CFG.TEST_DIR,
        transform=get_valid_transforms(),
        is_test=True
    )
    test_loader_base = DataLoader(
        test_ds_base,
        batch_size=CFG.BATCH_SIZE * 2,
        shuffle=False,
        num_workers=CFG.NUM_WORKERS,
        pin_memory=torch.cuda.is_available()
    )

    # flip TTA loader
    test_ds_tta = StructuralDataset(
        sub_df,
        default_img_dir=CFG.TEST_DIR,
        transform=get_tta_transforms(),
        is_test=True
    )
    test_loader_tta = DataLoader(
        test_ds_tta,
        batch_size=CFG.BATCH_SIZE * 2,
        shuffle=False,
        num_workers=CFG.NUM_WORKERS,
        pin_memory=torch.cuda.is_available()
    )

    ensemble_preds = np.zeros(len(sub_df), dtype=np.float32)

    for fold in range(CFG.N_FOLDS):
        ckpt_path = os.path.join(CFG.SAVE_DIR, f"best_fold{fold}.pth")
        ckpt = torch.load(ckpt_path, map_location=device)

        model = DualBranchModel(pretrained=False).to(device)
        model.load_state_dict(ckpt["model"])
        temperature = ckpt["temperature"].to(device)
        model.eval()

        preds_base = predict_with_loader(model, test_loader_base, device, temperature)
        preds_tta = predict_with_loader(model, test_loader_tta, device, temperature)

        fold_preds = (preds_base + preds_tta) / 2.0
        ensemble_preds += fold_preds * norm_weights[fold]

        del model
        gc.collect()
        torch.cuda.empty_cache()

    ensemble_preds = np.clip(ensemble_preds, 1e-15, 1 - 1e-15)

    sub_df["unstable_prob"] = 1.0 - ensemble_preds
    sub_df["stable_prob"] = ensemble_preds

    save_name = "submission_rightbase_kfold_weighted.csv"
    sub_df.to_csv(save_name, index=False)
    print(f"Inference finished! {save_name} saved.")


if __name__ == "__main__":
    main_pipeline()