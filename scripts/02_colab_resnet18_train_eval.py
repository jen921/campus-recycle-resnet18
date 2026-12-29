# -*- coding: utf-8 -*-
"""
02_colab_resnet18_train_eval.py
===============================
台灣校園回收物影像三分類專題（paper / paper_container / metal_can）
完整 Google Colab 訓練／驗證／固定測試集前後對比腳本

包含功能：
  - 中文字型自動安裝與 Matplotlib 防方塊（□□□）設定
  - 自訂 load_rgb()（EXIF 方向校正 + RGBA 透明底轉白底）
  - 固定類別順序 CLASSES = ['paper', 'paper_container', 'metal_can']
  - 類別不平衡 class_weight（反頻率平衡權重）與 Macro-F1 模型挑選
  - 訓練前基準對照：Hugging Face tonghahaha/trashnet-resnet18（6 類參考，不作 3 類權重）
    * 產出 3x6 跨分類體系分佈矩陣（凸顯 TrashNet 缺少台灣「紙容器」類別之域差）
  - 兩階段遷移學習（ImageNet ResNet-18）：
    * Stage 1：凍結骨幹，僅訓練 3 類分類頭
    * Stage 2：解凍 layer4 + fc，以較小差異化學習率微調（CosineAnnealingLR + Early Stopping）
  - 同一批固定 test 集前後對比（TrashNet 參考 vs 訓練前 vs Stage 1 vs Stage 2）
  - 混淆矩陣（次數 + 百分比）、分類報表、訓練曲線、錯判圖庫（Error Gallery）自動存回 Drive
  - 選用：真實場域困難集（field_test）批次推論與低信心度警示分析

使用方式：
  在 Google Colab 開啟 GPU（執行階段 -> 變更執行階段類型 -> T4 GPU），
  依 `# %%` 分格貼入並由上而下執行。
"""

# %% [Cell 1] 安裝必要套件與中文字型（Colab 環境）
import os
import sys
import subprocess

def _run_quiet(cmd):
    subprocess.run(cmd, shell=True, check=False, stdout=subprocess.PIPE, stderr=subprocess.PIPE)

# 確保 huggingface_hub 已安裝（載入 tonghahaha/trashnet-resnet18 基準用）
try:
    import huggingface_hub
except ImportError:
    _run_quiet(f"{sys.executable} -m pip install -q huggingface_hub")

# Colab Linux 自動安裝 Noto CJK 中文字型（避免 Matplotlib 出現方塊 □□□）
if sys.platform.startswith("linux"):
    font_candidates = [
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJKtc-Regular.otf",
        "/tmp/TaipeiSansTCBeta-Regular.ttf",
    ]
    if not any(os.path.exists(p) for p in font_candidates):
        print("正在安裝中文字型（fonts-noto-cjk）...")
        _run_quiet("apt-get -qq update && apt-get -qq install -y fonts-noto-cjk")
        # 若 apt 未取得字型，改下載台北思源黑體備援
        if not any(os.path.exists(p) for p in font_candidates[:3]):
            print("改下載備援中文字型 TaipeiSansTCBeta-Regular.ttf ...")
            _run_quiet(
                "wget -q -O /tmp/TaipeiSansTCBeta-Regular.ttf "
                "https://drive.google.com/uc?id=1eGAsTN1HBpJAkeVM57_C7ccp7hbgSz3_&export=download"
            )


# %% [Cell 2] 匯入套件、掛載 Google Drive、設定中文字型與隨機種子
import copy
import json
import time
import random
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from PIL import Image, ImageOps

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
)
from huggingface_hub import hf_hub_download

# 掛載 Google Drive
try:
    from google.colab import drive
    if not os.path.exists("/content/drive/MyDrive"):
        drive.mount("/content/drive")
except ImportError:
    pass

# ====== Matplotlib 中文字型設定（防方塊）======
def setup_chinese_font():
    candidate_paths = [
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJKtc-Regular.otf",
        "/tmp/TaipeiSansTCBeta-Regular.ttf",
        "C:/Windows/Fonts/msjh.ttc",          # Windows 微軟正黑體
        "/System/Library/Fonts/PingFang.ttc", # macOS 蘋方
    ]
    loaded_name = None
    for fp in candidate_paths:
        if os.path.exists(fp):
            try:
                fm.fontManager.addfont(fp)
                prop = fm.FontProperties(fname=fp)
                loaded_name = prop.get_name()
                break
            except Exception:
                continue

    if loaded_name:
        plt.rcParams["font.sans-serif"] = [loaded_name, "DejaVu Sans"]
        print(f"[OK] 已載入中文字型：{loaded_name}")
    else:
        plt.rcParams["font.sans-serif"] = [
            "Noto Sans CJK TC", "Noto Sans CJK JP", "Microsoft JhengHei",
            "PingFang TC", "Heiti TC", "DejaVu Sans"
        ]
        print("[警告] 未偵測到指定字型檔，已設定系統候補字型清單。")
    plt.rcParams["axes.unicode_minus"] = False

setup_chinese_font()

# ====== 固定隨機種子（確保實驗可重現）======
def seed_everything(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

SEED = 42
seed_everything(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[OK] 使用運算裝置：{DEVICE}")
if DEVICE.type == "cuda":
    print(f"     GPU 型號：{torch.cuda.get_device_name(0)}")


# %% [Cell 3] 專案超參數與路徑設定
DATASET_ROOT = Path("/content/drive/MyDrive/deeplearning_dataset")
OUTPUT_DIR = DATASET_ROOT / "outputs" / "resnet18_3cls_exp"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# 嚴格固定三分類順序（與專題定義一致，避免 ImageFolder 字母排序造成對照混亂）
CLASSES = ["paper", "paper_container", "metal_can"]
CLASS_LABELS_ZH = {
    "paper": "紙類／紙箱\n(paper)",
    "paper_container": "紙容器\n(paper_container)",
    "metal_can": "鐵鋁罐\n(metal_can)",
}
CLASS_LABELS_ZH_SHORT = ["紙類/紙箱", "紙容器", "鐵鋁罐"]
VALID_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# 訓練超參數（V2：加強正則化與防過度自信）
IMG_SIZE = 224
BATCH_SIZE = 16             # 小資料集建議 16（梯度更新次數較穩定）
NUM_WORKERS = 0             # 配合 RAM 預載快取，設 0 避免 Colab DataLoader 多執行緒卡住
PRELOAD_MAX_SIDE = 384      # 一次性預載入 RAM 並等比縮放至長邊 384px（約 40MB），訓練加速 15–20 倍
DROPOUT_P = 0.4             # V2: 0.3 -> 0.4 抑制小資料集過擬合
LABEL_SMOOTHING = 0.1       # V2: 緩和過度自信（Overconfidence）
USE_V2_GEOM_AUG = True      # V2: 加入俯拍垂直翻轉與溫和裁切縮放，削弱邊框捷徑

# 兩階段訓練設定
STAGE1_EPOCHS = 10          # Stage 1：凍結骨幹，只練 fc
STAGE1_LR = 1e-3

STAGE2_EPOCHS = 25          # Stage 2：解凍 layer4 + fc 微調
STAGE2_LR_LAYER4 = 5e-5     # V2: 降為 5e-5，減緩 Val Loss 後期反彈
STAGE2_LR_FC = 2e-4
WEIGHT_DECAY = 1e-3         # V2: 1e-4 -> 1e-3 加強權重衰減
EARLY_STOP_PATIENCE = 10    # V2.1: 改監控平滑連續之 Val Loss，避免小驗證集離散 F1 造成過早停止

# 類別不平衡加權策略（可選 "none" | "sqrt" | "inverse"）
#   - "none"   : 不加權（標準 CrossEntropyLoss）
#   - "sqrt"   : 溫和開根號加權 sqrt(N / (K * N_c)) 並正規化平均為 1.0（兼顧少數類且避免過擬合雜訊）
#   - "inverse": 強反頻率加權 N / (K * N_c)
MAIN_WEIGHT_MODE = "sqrt"
ABLATION_WEIGHT_MODES = ["none", "sqrt", "inverse"]

# 進階客觀驗證開關（3 種權重策略 × 3 組隨機種子 = 9 次完整消融與穩定度測試）
RUN_ABLATION_AND_MULTISEED = True
MULTISEED_LIST = [42, 123, 2026]

print(f"[OK] 資料集路徑：{DATASET_ROOT}")
print(f"[OK] 輸出路徑：{OUTPUT_DIR}")


# %% [Cell 3.5] 自動從乾淨 unsorted 同步重建 train / val（支援補拍自動併入 train，且嚴格防洩漏）
import re
import shutil
import hashlib

# 固定日期隔離規則：
#   - test（固定測試集，永久鎖定不動）：20261216 + 20261217（21 張，已人工逐張稽核）
#   - val （驗證集，改用 20261208；原 20261215 移出異常圖後併入 train）
#   - train（訓練集）：unsorted 中其餘所有日期（包含未來 12/21–12/22 補拍上傳到 unsorted 的新圖！）
VAL_DATES = {"20261208"}
LOCKED_TEST_DATES = {"20261216", "20261217"}

def _file_sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()

def sync_train_val_from_unsorted():
    """
    以 unsorted/ 為唯一乾淨來源，將 train/ 與 val/ 同步至最新狀態：
      1. 絕不更動 unsorted/、test/、field_test/
      2. 自動移除 train/ 與 val/ 中「已移去 field_test、已改類別或已換切分日期」的舊複本
      3. 自動複製新圖到對應切分（未來補拍只需上傳至 unsorted/<class> 再按全部執行即可！）
      4. 強制執行日期隔離與 SHA-256 跨切分防洩漏檢查
    """
    unsorted_dir = DATASET_ROOT / "unsorted"
    if not unsorted_dir.exists():
        raise FileNotFoundError(f"找不到 {unsorted_dir}")

    # 收集 test 與 field_test 的雜湊，防止任何圖意外重複進入 train/val
    blocked_hashes = set()
    for protected in ("test", "field_test"):
        p_dir = DATASET_ROOT / protected
        if p_dir.exists():
            for p in p_dir.rglob("*"):
                if p.is_file() and p.suffix.lower() in VALID_EXTS:
                    blocked_hashes.add(_file_sha256(p))

    expected = {"train": {c: {} for c in CLASSES}, "val": {c: {} for c in CLASSES}}
    skipped_blocked = 0
    for cls in CLASSES:
        src_cls_dir = unsorted_dir / cls
        if not src_cls_dir.exists():
            continue
        for p in sorted(src_cls_dir.iterdir()):
            if not p.is_file() or p.suffix.lower() not in VALID_EXTS:
                continue
            m = re.search(r"(20\d{6})", p.name)
            d_str = m.group(1) if m else "unknown"
            if d_str in LOCKED_TEST_DATES:
                skipped_blocked += 1
                continue
            if _file_sha256(p) in blocked_hashes:
                skipped_blocked += 1
                continue
            target_split = "val" if d_str in VAL_DATES else "train"
            expected[target_split][cls][p.name] = p

    removed, copied = {"train": 0, "val": 0}, {"train": 0, "val": 0}
    for sp in ("train", "val"):
        for cls in CLASSES:
            dst_dir = DATASET_ROOT / sp / cls
            dst_dir.mkdir(parents=True, exist_ok=True)
            want_map = expected[sp][cls]
            # 1) 移除舊的／已移走的檔案
            for old_f in list(dst_dir.iterdir()):
                if old_f.is_file() and old_f.name not in want_map:
                    old_f.unlink()
                    removed[sp] += 1
            # 2) 補齊缺少的檔案
            for fname, src_p in want_map.items():
                dst_p = dst_dir / fname
                if not dst_p.exists():
                    shutil.copy2(src_p, dst_p)
                    copied[sp] += 1

    print(f"[OK] train/val 已與最新乾淨 unsorted 同步完成：")
    print(f"     train: 新增 {copied['train']} 張、清理舊檔 {removed['train']} 張")
    print(f"     val  : 新增 {copied['val']} 張、清理舊檔 {removed['val']} 張（VAL_DATES={sorted(VAL_DATES)}）")
    if skipped_blocked:
        print(f"     已自動略過與 test/field_test 重疊之檔案：{skipped_blocked} 張")

    # 強制防洩漏驗證：train / val / test 三者日期與雜湊零交集
    split_dates, split_hashes = {}, {}
    for sp in ("train", "val", "test"):
        sp_dir = DATASET_ROOT / sp
        ds_set, hs_set = set(), set()
        for p in sp_dir.rglob("*"):
            if p.is_file() and p.suffix.lower() in VALID_EXTS:
                m = re.search(r"(20\d{6})", p.name)
                if m:
                    ds_set.add(m.group(1))
                hs_set.add(_file_sha256(p))
        split_dates[sp] = ds_set
        split_hashes[sp] = hs_set

    assert len(split_dates["train"] & split_dates["val"]) == 0, "train 與 val 日期重疊！"
    assert len(split_dates["train"] & split_dates["test"]) == 0, "train 與 test 日期重疊！"
    assert len(split_dates["val"] & split_dates["test"]) == 0, "val 與 test 日期重疊！"
    assert len(split_hashes["train"] & split_hashes["test"]) == 0, "train 與 test 有重複圖！"
    assert len(split_hashes["val"] & split_hashes["test"]) == 0, "val 與 test 有重複圖！"
    print("[PASS] 防洩漏驗證通過：train / val / test 日期零重疊、SHA-256 零重複！")

sync_train_val_from_unsorted()


# %% [Cell 4] 自訂 load_rgb()、Dataset 與影像前處理（Transform）
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

def load_rgb(path: Path) -> Image.Image:
    """
    自訂影像載入函式：
      1. 校正手機 EXIF 旋轉方向（避免直拍變橫拍）
      2. 若含透明通道（RGBA / LA / Palette transparency），以白底合成後轉 RGB
      3. 其餘模式一律轉為標準 RGB
    """
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im)
        has_alpha = im.mode in ("RGBA", "LA") or (
            im.mode == "P" and "transparency" in im.info
        )
        if has_alpha:
            rgba = im.convert("RGBA")
            white_bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
            composited = Image.alpha_composite(white_bg, rgba)
            return composited.convert("RGB")
        return im.convert("RGB")

if USE_V2_GEOM_AUG:
    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(IMG_SIZE, scale=(0.75, 1.0), ratio=(0.9, 1.1)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.3),  # 回收桶為俯拍視角，垂直翻轉合理
        transforms.RandomRotation(degrees=15),
        transforms.ColorJitter(brightness=0.35, contrast=0.25),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
else:
    train_transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=15),
        transforms.ColorJitter(brightness=0.35, contrast=0.25),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])

eval_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])

class CampusRecycleDataset(Dataset):
    def __init__(self, split_dir: Path, classes=CLASSES, transform=None, preload_max_side: int = PRELOAD_MAX_SIDE):
        self.split_dir = Path(split_dir)
        self.classes = list(classes)
        self.class_to_idx = {c: i for i, c in enumerate(self.classes)}
        self.transform = transform
        self.samples = []  # list of (Path, label_idx)
        self.cached_images = []  # 預載至 RAM 的 PIL RGB 影像，避免每輪重複讀 Drive

        for cls_name in self.classes:
            cls_dir = self.split_dir / cls_name
            if not cls_dir.exists():
                raise FileNotFoundError(f"找不到類別資料夾：{cls_dir}")
            for p in sorted(cls_dir.rglob("*")):
                if p.is_file() and p.suffix.lower() in VALID_EXTS:
                    self.samples.append((p, self.class_to_idx[cls_name]))

        if len(self.samples) == 0:
            raise RuntimeError(
                f"資料夾 {self.split_dir} 中找不到任何影像！請先完成資料切分（train/val/test）。"
            )

        # 一次性讀取並等比縮放進 RAM（不改變長寬比，保留足夠解析度供 RandomResizedCrop 與 224 Resize）
        t0 = time.time()
        for p, _ in self.samples:
            im = load_rgb(p)
            if preload_max_side and max(im.size) > preload_max_side:
                im.thumbnail((preload_max_side, preload_max_side), Image.Resampling.LANCZOS)
            self.cached_images.append(im)
        print(f"  [RAM 快取完成] {self.split_dir.name:<6s}: {len(self.samples):3d} 張（耗時 {time.time()-t0:.1f}s）")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = self.cached_images[idx]
        if self.transform is not None:
            img = self.transform(img)
        return img, label, str(path)

# 建立 DataLoader
train_dataset = CampusRecycleDataset(DATASET_ROOT / "train", CLASSES, transform=train_transform)
val_dataset   = CampusRecycleDataset(DATASET_ROOT / "val",   CLASSES, transform=eval_transform)
test_dataset  = CampusRecycleDataset(DATASET_ROOT / "test",  CLASSES, transform=eval_transform)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True,  num_workers=NUM_WORKERS, pin_memory=(DEVICE.type == "cuda"))
val_loader   = DataLoader(val_dataset,   batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, pin_memory=(DEVICE.type == "cuda"))
test_loader  = DataLoader(test_dataset,  batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, pin_memory=(DEVICE.type == "cuda"))

# 統計各切分張數與計算 class_weight（處理類別不平衡）
def summarize_split(name, ds):
    cnt = Counter(lbl for _, lbl in ds.samples)
    counts = [cnt.get(i, 0) for i in range(len(CLASSES))]
    print(f"  {name:<6s} | 總計 {len(ds):4d} 張 | " +
          " | ".join(f"{CLASSES[i]}={counts[i]}" for i in range(len(CLASSES))))
    return counts

print("\n================ 資料集張數檢查 ================")
train_counts = summarize_split("train", train_dataset)
val_counts   = summarize_split("val",   val_dataset)
test_counts  = summarize_split("test",  test_dataset)

# 依不同加權策略計算類別權重（none / sqrt / inverse）
def compute_class_weights(mode: str, counts):
    total = sum(counts)
    k = len(counts)
    if mode == "none":
        return None, [1.0] * k
    elif mode == "inverse":
        w = [total / (k * max(c, 1)) for c in counts]
    elif mode == "sqrt":
        raw = [float(np.sqrt(total / (k * max(c, 1)))) for c in counts]
        mean_w = sum(raw) / k
        w = [v / mean_w for v in raw]
    else:
        raise ValueError(f"不支援的 weight_mode: {mode}，請使用 'none' / 'sqrt' / 'inverse'")
    return torch.tensor(w, dtype=torch.float32, device=DEVICE), w

CLASS_WEIGHTS, main_weights_list = compute_class_weights(MAIN_WEIGHT_MODE, train_counts)

print("\n================ 類別不平衡權重方案對照 ================")
for mode_name in ABLATION_WEIGHT_MODES:
    _, w_vals = compute_class_weights(mode_name, train_counts)
    tag = "  <-- 主實驗採用" if mode_name == MAIN_WEIGHT_MODE else ""
    w_str = " | ".join(f"{c}={v:.4f}" for c, v in zip(CLASSES, w_vals))
    print(f"  {mode_name:<8s}: {w_str}{tag}")


# %% [Cell 5] 共用評估與視覺化函式（混淆矩陣、錯誤樣本圖庫）
@torch.no_grad()
def evaluate_3cls_model(model: nn.Module, loader: DataLoader, criterion=None):
    model.eval()
    all_targets, all_preds, all_probs, all_paths = [], [], [], []
    running_loss = 0.0
    total_n = 0

    for images, labels, paths in loader:
        images = images.to(DEVICE)
        labels = labels.to(DEVICE)
        logits = model(images)
        if criterion is not None:
            loss = criterion(logits, labels)
            running_loss += loss.item() * images.size(0)
        probs = torch.softmax(logits, dim=1)
        preds = probs.argmax(dim=1)

        all_targets.extend(labels.cpu().numpy().tolist())
        all_preds.extend(preds.cpu().numpy().tolist())
        all_probs.extend(probs.cpu().numpy().tolist())
        all_paths.extend(paths)
        total_n += images.size(0)

    avg_loss = running_loss / max(total_n, 1) if criterion is not None else np.nan
    acc = accuracy_score(all_targets, all_preds)
    macro_f1 = f1_score(all_targets, all_preds, average="macro", zero_division=0)
    weighted_f1 = f1_score(all_targets, all_preds, average="weighted", zero_division=0)
    per_cls_f1 = f1_score(all_targets, all_preds, average=None, labels=list(range(len(CLASSES))), zero_division=0)

    return {
        "loss": avg_loss,
        "acc": acc,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "per_cls_f1": per_cls_f1,
        "y_true": np.array(all_targets),
        "y_pred": np.array(all_preds),
        "probs": np.array(all_probs),
        "paths": all_paths,
    }

def plot_confusion_matrix_pair(y_true, y_pred, title_prefix: str, save_path: Path):
    """並排繪製：左（樣本次數）、右（列正規化百分比，對應各類 Recall）"""
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(CLASSES))))
    cm_norm = cm.astype(float) / np.maximum(cm.sum(axis=1, keepdims=True), 1)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), dpi=150)
    configs = [
        (axes[0], cm,      f"{title_prefix} — 混淆矩陣（張數）",        "d",    "Blues"),
        (axes[1], cm_norm, f"{title_prefix} — 混淆矩陣（列比例 / Recall）", ".1%", "Greens"),
    ]
    for ax, mat, title, fmt, cmap in configs:
        im = ax.imshow(mat, interpolation="nearest", cmap=cmap, vmin=0, vmax=(1.0 if fmt == ".1%" else None))
        ax.set_title(title, fontsize=12, pad=10)
        ax.set_xticks(range(len(CLASSES)))
        ax.set_yticks(range(len(CLASSES)))
        ax.set_xticklabels(CLASS_LABELS_ZH_SHORT, fontsize=10)
        ax.set_yticklabels(CLASS_LABELS_ZH_SHORT, fontsize=10)
        ax.set_xlabel("預測類別 (Predicted)", fontsize=10)
        ax.set_ylabel("真實類別 (True)", fontsize=10)

        thresh = mat.max() * 0.55 if mat.max() > 0 else 0.5
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                val_str = format(mat[i, j], fmt)
                ax.text(
                    j, i, val_str,
                    ha="center", va="center", fontsize=11, fontweight="bold",
                    color="white" if mat[i, j] > thresh else "black",
                )
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    plt.tight_layout()
    plt.savefig(save_path, bbox_inches="tight")
    plt.show()
    print(f"[OK] 已儲存混淆矩陣：{save_path}")

def plot_error_gallery(eval_res, save_path: Path, max_images: int = 12):
    """將測試集預測錯誤的影像排成圖庫，方便專題報告做場域錯誤分析"""
    wrong_idx = np.where(eval_res["y_true"] != eval_res["y_pred"])[0]
    if len(wrong_idx) == 0:
        print("[恭喜] 固定測試集全數答對，無錯判樣本！")
        return

    show_idx = wrong_idx[:max_images]
    cols = min(4, len(show_idx))
    rows = int(np.ceil(len(show_idx) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 4 * rows), dpi=130)
    axes = np.atleast_1d(axes).flatten()

    for ax, idx in zip(axes, show_idx):
        img = load_rgb(Path(eval_res["paths"][idx]))
        yt = CLASS_LABELS_ZH_SHORT[eval_res["y_true"][idx]]
        yp = CLASS_LABELS_ZH_SHORT[eval_res["y_pred"][idx]]
        conf = eval_res["probs"][idx, eval_res["y_pred"][idx]]
        fname = Path(eval_res["paths"][idx]).name
        ax.imshow(img)
        ax.set_title(f"{fname}\n真: {yt} | 測: {yp} ({conf:.1%})", fontsize=9, color="#b91c1c")
        ax.axis("off")

    for ax in axes[len(show_idx):]:
        ax.axis("off")

    plt.suptitle(f"固定測試集錯判樣本分析（共 {len(wrong_idx)} 張，顯示前 {len(show_idx)} 張）", fontsize=13)
    plt.tight_layout()
    plt.savefig(save_path, bbox_inches="tight")
    plt.show()
    print(f"[OK] 已儲存錯判圖庫：{save_path}")


# %% [Cell 6] 訓練前基準對照 A：Hugging Face tonghahaha/trashnet-resnet18（6 類參考）
# 說明：僅作「訓練前跨領域基準參考」，絕不直接當 3 類初始化權重！
# TrashNet 6 類順序：['cardboard', 'glass', 'metal', 'paper', 'plastic', 'trash']
# 網路架構：ResNet-18 + Linear(512->64) -> ReLU -> Dropout(0.5) -> Linear(64->6)
TRASHNET_CLASSES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]
TRASHNET_CLASSES_ZH = ["紙箱\ncardboard", "玻璃\nglass", "金屬\nmetal", "紙張\npaper", "塑膠\nplastic", "一般垃圾\ntrash"]

def load_trashnet_reference_model():
    ckpt_path = hf_hub_download(
        repo_id="tonghahaha/trashnet-resnet18",
        filename="best_resnet18_trashnet.pth",
    )
    model = models.resnet18(weights=None)
    model.fc = nn.Sequential(
        nn.Linear(model.fc.in_features, 64),
        nn.ReLU(),
        nn.Dropout(p=0.5),
        nn.Linear(64, 6),
    )
    state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    return model.to(DEVICE).eval()

@torch.no_grad()
def evaluate_trashnet_on_fixed_test(test_ds: Dataset):
    model = load_trashnet_reference_model()

    # 嚴謹排查：對照「標準 ImageNet 推論前處理（Resize 256 + CenterCrop 224 + Normalize）」
    # 與「直接 Resize 224 + 不做 Normalize」兩種情境，排除單純前處理接錯的疑慮
    tf_std_imagenet = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
    tf_no_norm = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
    ])

    def _run_tf(tf):
        yt_list, yp_list = [], []
        for path, label in test_ds.samples:
            x = tf(load_rgb(path)).unsqueeze(0).to(DEVICE)
            pred = int(model(x).argmax(dim=1).item())
            yt_list.append(label)
            yp_list.append(pred)
        return yt_list, yp_list

    y_true_3, y_pred_6 = _run_tf(tf_std_imagenet)
    _, y_pred_6_nonorm = _run_tf(tf_no_norm)
    print("[TrashNet 前處理一致性排查]")
    print("  1) 標準 ImageNet (Resize256+CenterCrop224+Norm) 預測分佈:",
          {TRASHNET_CLASSES[k]: v for k, v in sorted(Counter(y_pred_6).items())})
    print("  2) 無 Normalize 備查 (Resize224+ToTensor)        預測分佈:",
          {TRASHNET_CLASSES[k]: v for k, v in sorted(Counter(y_pred_6_nonorm).items())})

    # 1) 3x6 跨分類體系分佈矩陣（採標準 ImageNet 前處理）
    mat_3x6 = np.zeros((len(CLASSES), len(TRASHNET_CLASSES)), dtype=int)
    for yt, yp in zip(y_true_3, y_pred_6):
        mat_3x6[yt, yp] += 1

    # 繪製 3x6 熱力圖
    fig, ax = plt.subplots(figsize=(9, 4.5), dpi=150)
    im = ax.imshow(mat_3x6, cmap="Oranges")
    ax.set_title("訓練前參考基準：TrashNet 6 類模型於台灣校園 3 類測試集之預測分佈", fontsize=12, pad=10)
    ax.set_xticks(range(len(TRASHNET_CLASSES)))
    ax.set_yticks(range(len(CLASSES)))
    ax.set_xticklabels(TRASHNET_CLASSES_ZH, fontsize=9)
    ax.set_yticklabels(CLASS_LABELS_ZH_SHORT, fontsize=10)
    ax.set_xlabel("TrashNet 6 類預測結果", fontsize=10)
    ax.set_ylabel("台灣校園真實 3 類標籤", fontsize=10)
    thresh = mat_3x6.max() * 0.55 if mat_3x6.max() > 0 else 1
    for i in range(mat_3x6.shape[0]):
        for j in range(mat_3x6.shape[1]):
            ax.text(j, i, str(mat_3x6[i, j]), ha="center", va="center",
                    fontsize=11, fontweight="bold",
                    color="white" if mat_3x6[i, j] > thresh else "black")
    fig.colorbar(im, ax=ax, fraction=0.03, pad=0.04)
    plt.tight_layout()
    save_p = OUTPUT_DIR / "trashnet_3x6_reference_matrix.png"
    plt.savefig(save_p, bbox_inches="tight")
    plt.show()
    print(f"[OK] 已儲存 TrashNet 3x6 對照矩陣：{save_p}")

    # 2) 嚴格映射指標（僅作參考）：cardboard/paper -> paper(0)，metal -> metal_can(2)，其餘與 paper_container 無對應 -> 視為錯判(-1)
    mapped_pred = []
    for yp in y_pred_6:
        cls6 = TRASHNET_CLASSES[yp]
        if cls6 in ("cardboard", "paper"):
            mapped_pred.append(0)  # paper
        elif cls6 == "metal":
            mapped_pred.append(2)  # metal_can
        else:
            mapped_pred.append(-1) # glass/plastic/trash（非三類）

    acc_mapped = np.mean([yt == yp for yt, yp in zip(y_true_3, mapped_pred)])
    macro_f1_3cls = f1_score(y_true_3, mapped_pred, labels=[0, 1, 2], average="macro", zero_division=0)
    print(f"\n[TrashNet 6 類參考結果（固定測試集）]")
    print(f"  - 直接映射至台灣三類之準確率：{acc_mapped:.2%}（註：TrashNet 無 paper_container 類，故該類召回率為 0%）")
    print(f"  - 直接映射三類 Macro-F1：{macro_f1_3cls:.4f}")
    return {"acc": acc_mapped, "macro_f1": macro_f1_3cls, "mat_3x6": mat_3x6}

trashnet_ref = None
try:
    trashnet_ref = evaluate_trashnet_on_fixed_test(test_dataset)
except Exception as e:
    print(f"[略過] 載入 Hugging Face TrashNet 基準時發生錯誤（可檢查網路連線）：{e}")


# %% [Cell 7] 建立 ImageNet 預訓練 ResNet-18（三分類）與訓練前固定測試集快照
def build_campus_resnet18(num_classes: int = 3, dropout_p: float = DROPOUT_P):
    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    in_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(p=dropout_p),
        nn.Linear(in_features, num_classes),
    )
    return model

model = build_campus_resnet18(num_classes=len(CLASSES), dropout_p=DROPOUT_P).to(DEVICE)
criterion = nn.CrossEntropyLoss(weight=CLASS_WEIGHTS, label_smoothing=LABEL_SMOOTHING)
print(f"[OK] 主實驗損失函數：CrossEntropyLoss (weight_mode='{MAIN_WEIGHT_MODE}', label_smoothing={LABEL_SMOOTHING})")

# 訓練前（Epoch 0，僅 ImageNet 骨幹 + 未訓練隨機分類頭）於固定測試集表現
res_before = evaluate_3cls_model(model, test_loader, criterion)
print("\n================ 訓練前（Epoch 0 隨機分類頭）固定測試集結果 ================")
print(f"  Test Loss={res_before['loss']:.4f} | Acc={res_before['acc']:.2%} | Macro-F1={res_before['macro_f1']:.4f}")


# %% [Cell 8] 兩階段遷移學習（Stage 1 凍結骨幹 -> Stage 2 解凍 layer4 微調）
def run_one_epoch(model, loader, optimizer, criterion):
    model.train()
    running_loss = 0.0
    all_targets, all_preds = [], []
    for images, labels, _ in loader:
        images = images.to(DEVICE)
        labels = labels.to(DEVICE)
        optimizer.zero_grad()
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        all_targets.extend(labels.cpu().numpy().tolist())
        all_preds.extend(logits.argmax(dim=1).cpu().numpy().tolist())

    avg_loss = running_loss / len(loader.dataset)
    acc = accuracy_score(all_targets, all_preds)
    macro_f1 = f1_score(all_targets, all_preds, average="macro", zero_division=0)
    return avg_loss, acc, macro_f1

def save_checkpoint(model, save_path: Path, stage_name: str, val_metrics: dict):
    torch.save({
        "model_state_dict": model.state_dict(),
        "classes": CLASSES,
        "classes_zh": CLASS_LABELS_ZH_SHORT,
        "img_size": IMG_SIZE,
        "dropout_p": DROPOUT_P,
        "weight_mode": MAIN_WEIGHT_MODE,
        "imagenet_mean": IMAGENET_MEAN,
        "imagenet_std": IMAGENET_STD,
        "stage": stage_name,
        "val_acc": float(val_metrics["acc"]),
        "val_macro_f1": float(val_metrics["macro_f1"]),
        "val_loss": float(val_metrics["loss"]),
    }, save_path)

history = []

# -------- Stage 1：凍結整個骨幹，僅訓練分類頭 (model.fc) --------
print("\n================ Stage 1：凍結骨幹，訓練 3 類分類頭 ================")
for name, param in model.named_parameters():
    param.requires_grad = name.startswith("fc.")

trainable_s1 = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"Stage 1 可訓練參數量：{trainable_s1:,}")

optimizer_s1 = torch.optim.AdamW(
    filter(lambda p: p.requires_grad, model.parameters()),
    lr=STAGE1_LR, weight_decay=WEIGHT_DECAY,
)

# 改以 Val Loss 作為主要最佳權重與早停依據（解決小驗證集 Macro-F1 離散跳動導致過早停止的問題）
best_s1_loss = float("inf")
best_s1_f1 = -1.0
best_s1_weights = copy.deepcopy(model.state_dict())
ckpt_s1_path = OUTPUT_DIR / "stage1_resnet18_campus_3cls.pth"

for epoch in range(1, STAGE1_EPOCHS + 1):
    tr_loss, tr_acc, tr_f1 = run_one_epoch(model, train_loader, optimizer_s1, criterion)
    va_res = evaluate_3cls_model(model, val_loader, criterion)
    history.append({
        "global_epoch": len(history) + 1, "stage": 1, "epoch": epoch,
        "train_loss": tr_loss, "train_acc": tr_acc, "train_macro_f1": tr_f1,
        "val_loss": va_res["loss"], "val_acc": va_res["acc"], "val_macro_f1": va_res["macro_f1"],
    })
    improved = va_res["loss"] < best_s1_loss - 1e-4
    mark = ""
    if improved:
        best_s1_loss = va_res["loss"]
        best_s1_f1 = va_res["macro_f1"]
        best_s1_weights = copy.deepcopy(model.state_dict())
        save_checkpoint(model, ckpt_s1_path, "stage1_head_only", va_res)
        mark = " *best(ValLoss)"
    print(f"[S1 Ep {epoch:02d}/{STAGE1_EPOCHS}] "
          f"TrLoss={tr_loss:.4f} TrF1={tr_f1:.3f} | "
          f"VaLoss={va_res['loss']:.4f} VaAcc={va_res['acc']:.2%} VaF1={va_res['macro_f1']:.4f}{mark}")

# 載入 Stage 1 最佳權重，並於固定測試集評估（作為 Stage 1 vs Stage 2 消融對照）
model.load_state_dict(best_s1_weights)
res_stage1 = evaluate_3cls_model(model, test_loader, criterion)
print(f"\n[Stage 1 最佳權重 -> 固定測試集] Acc={res_stage1['acc']:.2%} | Macro-F1={res_stage1['macro_f1']:.4f}")

# -------- Stage 2：解凍 layer4 + fc，以較小差異化學習率微調 --------
print("\n================ Stage 2：解凍 layer4 + fc 微調 ================")
for name, param in model.named_parameters():
    param.requires_grad = name.startswith("layer4.") or name.startswith("fc.")

trainable_s2 = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"Stage 2 可訓練參數量：{trainable_s2:,}")

optimizer_s2 = torch.optim.AdamW([
    {"params": model.layer4.parameters(), "lr": STAGE2_LR_LAYER4},
    {"params": model.fc.parameters(),     "lr": STAGE2_LR_FC},
], weight_decay=WEIGHT_DECAY)

scheduler_s2 = torch.optim.lr_scheduler.CosineAnnealingLR(
    optimizer_s2, T_max=STAGE2_EPOCHS, eta_min=1e-6
)

best_s2_loss = best_s1_loss
best_s2_f1 = best_s1_f1
best_s2_weights = copy.deepcopy(best_s1_weights)
ckpt_best_path = OUTPUT_DIR / "best_resnet18_campus_3cls.pth"
# 先以 Stage 1 最佳結果初始化最佳權重檔，確保 Stage 2 至少不退化
save_checkpoint(model, ckpt_best_path, "stage1_init_for_stage2", evaluate_3cls_model(model, val_loader, criterion))

no_improve_epochs = 0
for epoch in range(1, STAGE2_EPOCHS + 1):
    tr_loss, tr_acc, tr_f1 = run_one_epoch(model, train_loader, optimizer_s2, criterion)
    va_res = evaluate_3cls_model(model, val_loader, criterion)
    scheduler_s2.step()

    history.append({
        "global_epoch": len(history) + 1, "stage": 2, "epoch": epoch,
        "train_loss": tr_loss, "train_acc": tr_acc, "train_macro_f1": tr_f1,
        "val_loss": va_res["loss"], "val_acc": va_res["acc"], "val_macro_f1": va_res["macro_f1"],
    })
    improved = va_res["loss"] < best_s2_loss - 1e-4
    mark = ""
    if improved:
        best_s2_loss = va_res["loss"]
        best_s2_f1 = va_res["macro_f1"]
        best_s2_weights = copy.deepcopy(model.state_dict())
        save_checkpoint(model, ckpt_best_path, "stage2_unfreeze_layer4", va_res)
        no_improve_epochs = 0
        mark = " *best(ValLoss)"
    else:
        no_improve_epochs += 1

    lr_now = optimizer_s2.param_groups[0]["lr"]
    print(f"[S2 Ep {epoch:02d}/{STAGE2_EPOCHS}] lr4={lr_now:.1e} | "
          f"TrLoss={tr_loss:.4f} TrF1={tr_f1:.3f} | "
          f"VaLoss={va_res['loss']:.4f} VaAcc={va_res['acc']:.2%} VaF1={va_res['macro_f1']:.4f}{mark}")

    if no_improve_epochs >= EARLY_STOP_PATIENCE:
        print(f"[Early Stopping] 連續 {EARLY_STOP_PATIENCE} 個 epoch Val Loss 無改善，提早結束 Stage 2。")
        break

# 儲存訓練歷程 CSV
df_hist = pd.DataFrame(history)
df_hist.to_csv(OUTPUT_DIR / "training_history.csv", index=False, encoding="utf-8-sig")


# %% [Cell 9] 繪製訓練曲線（含 Stage 1 -> Stage 2 分界線）
fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), dpi=150)

axes[0].plot(df_hist["global_epoch"], df_hist["train_loss"], marker="o", label="訓練損失 (Train Loss)")
axes[0].plot(df_hist["global_epoch"], df_hist["val_loss"],   marker="s", label="驗證損失 (Val Loss)")
axes[0].axvline(STAGE1_EPOCHS + 0.5, color="gray", linestyle="--", label="解凍 layer4 分界")
axes[0].set_title("兩階段訓練損失曲線 (Loss)")
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel(f"Cross-Entropy Loss ({MAIN_WEIGHT_MODE})")
axes[0].legend()
axes[0].grid(alpha=0.3)

axes[1].plot(df_hist["global_epoch"], df_hist["train_macro_f1"], marker="o", label="訓練 Macro-F1")
axes[1].plot(df_hist["global_epoch"], df_hist["val_macro_f1"],   marker="s", label="驗證 Macro-F1")
axes[1].plot(df_hist["global_epoch"], df_hist["val_acc"],        marker="^", linestyle=":", label="驗證 Accuracy")
axes[1].axvline(STAGE1_EPOCHS + 0.5, color="gray", linestyle="--", label="解凍 layer4 分界")
axes[1].set_title("兩階段訓練指標曲線 (Macro-F1 / Accuracy)")
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("分數 (0~1)")
axes[1].set_ylim(0, 1.05)
axes[1].legend()
axes[1].grid(alpha=0.3)

plt.tight_layout()
curve_path = OUTPUT_DIR / "training_curves.png"
plt.savefig(curve_path, bbox_inches="tight")
plt.show()
print(f"[OK] 已儲存訓練曲線：{curve_path}")


# %% [Cell 10] 固定測試集最終評估、訓練前後對比表／圖、混淆矩陣與錯判圖庫
model.load_state_dict(best_s2_weights)
res_stage2 = evaluate_3cls_model(model, test_loader, criterion)

print("\n================ 最終模型（Stage 2）固定測試集詳細分類報告 ================")
print(classification_report(
    res_stage2["y_true"], res_stage2["y_pred"],
    target_names=[f"{c} ({zh})" for c, zh in zip(CLASSES, CLASS_LABELS_ZH_SHORT)],
    digits=4, zero_division=0,
))

# 繪製最終混淆矩陣與錯判樣本圖庫
plot_confusion_matrix_pair(
    res_stage2["y_true"], res_stage2["y_pred"],
    title_prefix="最終微調模型 (Stage 2)",
    save_path=OUTPUT_DIR / "confusion_matrix_stage2.png",
)
plot_error_gallery(res_stage2, save_path=OUTPUT_DIR / "error_gallery_stage2.png")

# 匯出逐張測試預測 CSV（方便人工撰寫錯誤分析表）
pred_df = pd.DataFrame({
    "filename": [Path(p).name for p in res_stage2["paths"]],
    "path": res_stage2["paths"],
    "true_class": [CLASSES[i] for i in res_stage2["y_true"]],
    "pred_class": [CLASSES[i] for i in res_stage2["y_pred"]],
    "correct": res_stage2["y_true"] == res_stage2["y_pred"],
    "confidence": res_stage2["probs"].max(axis=1),
    "prob_paper": res_stage2["probs"][:, 0],
    "prob_paper_container": res_stage2["probs"][:, 1],
    "prob_metal_can": res_stage2["probs"][:, 2],
})
pred_df.to_csv(OUTPUT_DIR / "test_predictions_stage2.csv", index=False, encoding="utf-8-sig")

# 彙整「同一批固定測試集」訓練前後對比總表
rows_cmp = []
if trashnet_ref is not None:
    rows_cmp.append({
        "模型版本": "TrashNet 6類參考\n(映射至3類)",
        "Test Accuracy": trashnet_ref["acc"],
        "Test Macro-F1": trashnet_ref["macro_f1"],
    })
rows_cmp.extend([
    {
        "模型版本": "訓練前\n(ImageNet+隨機頭)",
        "Test Accuracy": res_before["acc"],
        "Test Macro-F1": res_before["macro_f1"],
    },
    {
        "模型版本": "Stage 1\n(凍結骨幹)",
        "Test Accuracy": res_stage1["acc"],
        "Test Macro-F1": res_stage1["macro_f1"],
    },
    {
        "模型版本": "Stage 2\n(解凍 layer4)",
        "Test Accuracy": res_stage2["acc"],
        "Test Macro-F1": res_stage2["macro_f1"],
    },
])
df_cmp = pd.DataFrame(rows_cmp)
df_cmp.to_csv(OUTPUT_DIR / "before_after_comparison.csv", index=False, encoding="utf-8-sig")

print("\n================ 固定測試集訓練前後總對比 ================")
print(df_cmp.to_string(index=False))

# 繪製前後對比長條圖
x = np.arange(len(df_cmp))
width = 0.35
fig, ax = plt.subplots(figsize=(9.5, 4.8), dpi=150)
b1 = ax.bar(x - width / 2, df_cmp["Test Accuracy"], width, label="Accuracy", color="#2563eb")
b2 = ax.bar(x + width / 2, df_cmp["Test Macro-F1"], width, label="Macro-F1", color="#16a34a")
ax.set_xticks(x)
ax.set_xticklabels(df_cmp["模型版本"], fontsize=10)
ax.set_ylim(0, 1.12)
ax.set_ylabel("分數 (0~1)")
ax.set_title("同一批固定測試集（Fixed Test Set）訓練前後效能對比", fontsize=12)
ax.legend()
ax.grid(axis="y", alpha=0.3)

for bars in (b1, b2):
    for bar in bars:
        h = bar.get_height()
        ax.annotate(f"{h:.1%}", xy=(bar.get_x() + bar.get_width() / 2, h),
                    xytext=(0, 3), textcoords="offset points", ha="center", fontsize=9)

plt.tight_layout()
cmp_fig = OUTPUT_DIR / "before_after_comparison.png"
plt.savefig(cmp_fig, bbox_inches="tight")
plt.show()
print(f"[OK] 已儲存前後對比圖：{cmp_fig}")
print(f"[OK] 最佳模型權重已存於：{ckpt_best_path}")


# %% [Cell 10.5] 客觀嚴謹驗證：3 種權重策略（none / sqrt / inverse）× 3-Seed 完整消融與穩定度測試
from sklearn.metrics import recall_score

unweighted_ce = nn.CrossEntropyLoss()

def train_and_eval_once(seed: int, weight_mode: str = "sqrt"):
    seed_everything(seed)
    tr_loader_s = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS, pin_memory=(DEVICE.type == "cuda"))
    m = build_campus_resnet18(num_classes=len(CLASSES), dropout_p=DROPOUT_P).to(DEVICE)
    w_tensor, _ = compute_class_weights(weight_mode, train_counts)
    crit = nn.CrossEntropyLoss(weight=w_tensor, label_smoothing=LABEL_SMOOTHING)

    # Stage 1（以 Val Loss 挑選最佳權重）
    for name, param in m.named_parameters():
        param.requires_grad = name.startswith("fc.")
    opt1 = torch.optim.AdamW(filter(lambda p: p.requires_grad, m.parameters()), lr=STAGE1_LR, weight_decay=WEIGHT_DECAY)
    best_f1, best_loss, best_w = -1.0, float("inf"), copy.deepcopy(m.state_dict())
    for _ in range(STAGE1_EPOCHS):
        run_one_epoch(m, tr_loader_s, opt1, crit)
        va = evaluate_3cls_model(m, val_loader, crit)
        if va["loss"] < best_loss - 1e-4:
            best_f1, best_loss, best_w = va["macro_f1"], va["loss"], copy.deepcopy(m.state_dict())
    m.load_state_dict(best_w)

    # Stage 2（以 Val Loss 挑選最佳權重與早停）
    for name, param in m.named_parameters():
        param.requires_grad = name.startswith("layer4.") or name.startswith("fc.")
    opt2 = torch.optim.AdamW([
        {"params": m.layer4.parameters(), "lr": STAGE2_LR_LAYER4},
        {"params": m.fc.parameters(),     "lr": STAGE2_LR_FC},
    ], weight_decay=WEIGHT_DECAY)
    sched2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=STAGE2_EPOCHS, eta_min=1e-6)
    no_imp = 0
    for _ in range(STAGE2_EPOCHS):
        run_one_epoch(m, tr_loader_s, opt2, crit)
        va = evaluate_3cls_model(m, val_loader, crit)
        sched2.step()
        if va["loss"] < best_loss - 1e-4:
            best_f1, best_loss, best_w = va["macro_f1"], va["loss"], copy.deepcopy(m.state_dict())
            no_imp = 0
        else:
            no_imp += 1
        if no_imp >= EARLY_STOP_PATIENCE:
            break

    m.load_state_dict(best_w)
    # 計算統一基準（無加權）之 Val CE Loss，方便三種加權策略公平比較
    va_unw = evaluate_3cls_model(m, val_loader, unweighted_ce)
    te = evaluate_3cls_model(m, test_loader, unweighted_ce)
    recalls = recall_score(te["y_true"], te["y_pred"], labels=[0, 1, 2], average=None, zero_division=0)
    return {
        "weight_mode": weight_mode,
        "seed": seed,
        "val_ce_loss": round(float(va_unw["loss"]), 4),
        "val_macro_f1": round(float(best_f1), 4),
        "test_acc": round(float(te["acc"]), 4),
        "test_macro_f1": round(float(te["macro_f1"]), 4),
        "recall_paper": round(float(recalls[0]), 4),
        "recall_paper_container": round(float(recalls[1]), 4),
        "recall_metal_can": round(float(recalls[2]), 4),
    }

if RUN_ABLATION_AND_MULTISEED:
    t_all = time.time()
    print(f"\n================ 3×3 完整消融與穩定度測試（Modes={ABLATION_WEIGHT_MODES} × Seeds={MULTISEED_LIST}）================")

    # 重複利用已完成的主實驗（SEED, MAIN_WEIGHT_MODE），省下 1 次訓練時間
    model.load_state_dict(best_s2_weights)
    va_main_unw = evaluate_3cls_model(model, val_loader, unweighted_ce)
    rec_main = recall_score(res_stage2["y_true"], res_stage2["y_pred"], labels=[0, 1, 2], average=None, zero_division=0)
    main_row = {
        "weight_mode": MAIN_WEIGHT_MODE,
        "seed": SEED,
        "val_ce_loss": round(float(va_main_unw["loss"]), 4),
        "val_macro_f1": round(float(best_s2_f1), 4),
        "test_acc": round(float(res_stage2["acc"]), 4),
        "test_macro_f1": round(float(res_stage2["macro_f1"]), 4),
        "recall_paper": round(float(rec_main[0]), 4),
        "recall_paper_container": round(float(rec_main[1]), 4),
        "recall_metal_can": round(float(rec_main[2]), 4),
    }

    all_rows = []
    for w_mode in ABLATION_WEIGHT_MODES:
        for s in MULTISEED_LIST:
            if w_mode == MAIN_WEIGHT_MODE and s == SEED:
                all_rows.append(main_row)
                print(f"  [沿用主實驗] weight_mode={w_mode:<7s} | seed={s:<4d} | TestAcc={main_row['test_acc']:.4f} | TestF1={main_row['test_macro_f1']:.4f}", flush=True)
                continue
            t0 = time.time()
            r = train_and_eval_once(seed=s, weight_mode=w_mode)
            all_rows.append(r)
            print(f"  [完成 {time.time()-t0:4.1f}s] weight_mode={w_mode:<7s} | seed={s:<4d} | TestAcc={r['test_acc']:.4f} | TestF1={r['test_macro_f1']:.4f} | R_paper={r['recall_paper']:.4f}", flush=True)

    df_runs = pd.DataFrame(all_rows)
    df_runs.to_csv(OUTPUT_DIR / "ablation_weight_3seed_runs.csv", index=False, encoding="utf-8-sig")
    print(f"\n[OK] 全部 9 組實驗完成（總耗時 {time.time()-t_all:.1f}s），明細已存於 ablation_weight_3seed_runs.csv")
    print("\n--- 完整 9 組逐次結果 ---")
    print(df_runs.to_string(index=False))

    # 彙總三種權重策略之 3-Seed Mean ± Std
    summary_rows = []
    metrics_cols = ["val_ce_loss", "test_acc", "test_macro_f1", "recall_paper", "recall_paper_container", "recall_metal_can"]
    for w_mode in ABLATION_WEIGHT_MODES:
        sub = df_runs[df_runs["weight_mode"] == w_mode]
        row = {"weight_mode": w_mode}
        for col in metrics_cols:
            m_val = float(sub[col].mean())
            s_val = float(sub[col].std(ddof=0))
            row[f"{col}_mean"] = round(m_val, 4)
            row[f"{col}_std"] = round(s_val, 4)
            row[col] = f"{m_val:.4f} ± {s_val:.4f}"
        summary_rows.append(row)

    df_sum = pd.DataFrame(summary_rows)
    df_sum.to_csv(OUTPUT_DIR / "ablation_weight_3seed_summary.csv", index=False, encoding="utf-8-sig")
    print("\n================ 三種權重策略 3-Seed 彙總（Mean ± Std） ================")
    print(df_sum[["weight_mode"] + metrics_cols].to_string(index=False))

    # 繪製三種權重策略 3-Seed 對比長條圖（含 ±Std 誤差線）
    mode_labels_zh = {
        "none": "無加權\n(none)",
        "sqrt": "溫和開根號\n(sqrt)",
        "inverse": "強反頻率\n(inverse)",
    }
    x = np.arange(len(ABLATION_WEIGHT_MODES))
    w_bar = 0.25
    fig, ax = plt.subplots(figsize=(9.5, 4.8), dpi=150)
    plot_specs = [
        ("test_acc", "Test Accuracy", "#2563eb", -w_bar),
        ("test_macro_f1", "Test Macro-F1", "#16a34a", 0.0),
        ("recall_paper", "紙類 Recall (paper)", "#ea580c", +w_bar),
    ]
    for col, lbl, color, offset in plot_specs:
        means = df_sum[f"{col}_mean"].values
        stds = df_sum[f"{col}_std"].values
        bars = ax.bar(x + offset, means, w_bar, yerr=stds, capsize=4, label=lbl, color=color, alpha=0.9)
        for b, mv in zip(bars, means):
            ax.annotate(f"{mv:.1%}", xy=(b.get_x() + b.get_width() / 2, mv),
                        xytext=(0, 6), textcoords="offset points", ha="center", fontsize=8.5)

    ax.set_xticks(x)
    ax.set_xticklabels([mode_labels_zh[m] for m in ABLATION_WEIGHT_MODES], fontsize=10)
    ax.set_ylim(0, 1.24)
    ax.set_ylabel("分數 (0~1，誤差線為 3-Seed ±Std)")
    ax.set_title("類別權重消融實驗（3 種策略 × 3 隨機種子，固定測試集）", fontsize=12, pad=12)
    ax.legend(loc="upper center", ncol=3, frameon=True)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    ab_fig = OUTPUT_DIR / "ablation_weight_3seed.png"
    plt.savefig(ab_fig, bbox_inches="tight")
    plt.show()
    print(f"[OK] 已儲存 3×3 權重消融圖：{ab_fig}")

    best_by_val = df_sum.sort_values("val_ce_loss_mean").iloc[0]["weight_mode"]
    best_by_f1 = df_sum.sort_values("test_macro_f1_mean", ascending=False).iloc[0]["weight_mode"]
    print(f"[參考提示] 驗證集無加權 Val CE 最低：{best_by_val} ｜ 固定測試集 3-Seed Macro-F1 最高：{best_by_f1}")
    if best_by_val != MAIN_WEIGHT_MODE:
        print(f"          若欲以 '{best_by_val}' 作為最終 Gradio 權重，將 Cell 3 的 MAIN_WEIGHT_MODE 改為 '{best_by_val}' 重跑即可。")

    # 恢復主要最佳權重以供 Cell 11 field_test 使用
    model.load_state_dict(best_s2_weights)


# %% [Cell 11] （選用）真實場域困難集（field_test）批次測試與低信心度警示
# 若你們建立 /content/drive/MyDrive/deeplearning_dataset/field_test 放尖峰堆疊／異物（如寶特瓶）／暗光樣本，
# 執行本格即可自動產出預測結果與低信心度統計（無需標籤也能跑）。
FIELD_TEST_DIR = DATASET_ROOT / "field_test"
LOW_CONF_THRESHOLD = 0.60

if FIELD_TEST_DIR.exists():
    field_imgs = sorted([p for p in FIELD_TEST_DIR.rglob("*") if p.is_file() and p.suffix.lower() in VALID_EXTS])
    if field_imgs:
        model.eval()
        field_rows = []
        with torch.no_grad():
            for p in field_imgs:
                x_t = eval_transform(load_rgb(p)).unsqueeze(0).to(DEVICE)
                probs = torch.softmax(model(x_t), dim=1)[0].cpu().numpy()
                pred_idx = int(probs.argmax())
                conf = float(probs[pred_idx])
                field_rows.append({
                    "subfolder": p.parent.name,
                    "filename": p.name,
                    "pred_class": CLASSES[pred_idx],
                    "pred_zh": CLASS_LABELS_ZH_SHORT[pred_idx],
                    "confidence": round(conf, 4),
                    "low_conf_flag": conf < LOW_CONF_THRESHOLD,
                    "prob_paper": round(float(probs[0]), 4),
                    "prob_paper_container": round(float(probs[1]), 4),
                    "prob_metal_can": round(float(probs[2]), 4),
                })
        df_field = pd.DataFrame(field_rows)
        out_csv = OUTPUT_DIR / "field_test_predictions.csv"
        df_field.to_csv(out_csv, index=False, encoding="utf-8-sig")
        print(f"\n[OK] 真實場域測試完成：共 {len(df_field)} 張，低信心度(<{LOW_CONF_THRESHOLD:.0%})共 {df_field['low_conf_flag'].sum()} 張")
        print(f"     結果已存於：{out_csv}")
        # 依子資料夾分組統計（例如 dark_no_flash vs with_flash vs field_test）
        print("\n[場域子資料夾分組統計（暗光 vs 補光 vs 一般場域）]")
        grp = df_field.groupby("subfolder").agg(
            count=("filename", "count"),
            mean_conf=("confidence", "mean"),
            low_conf_cnt=("low_conf_flag", "sum"),
        ).reset_index()
        grp["low_conf_rate"] = (grp["low_conf_cnt"] / grp["count"] * 100).round(1)
        grp["mean_conf"] = grp["mean_conf"].round(4)
        print(grp.to_string(index=False))
        print("\n[各張預測完整明細]")
        print(df_field.to_string(index=False))
    else:
        print(f"[提示] {FIELD_TEST_DIR} 內尚無影像。")
else:
    print(f"[提示] 尚未建立真實場域測試資料夾（{FIELD_TEST_DIR}），建立後即可執行本格。")
