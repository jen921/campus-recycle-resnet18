# -*- coding: utf-8 -*-
"""
01_dataset_inventory_and_split_check.py
=======================================
台灣校園回收物三分類專題（paper / paper_container / metal_can）
功能：
  1. 盤點 raw / unsorted 與 train / val / test 各類別張數、格式與壞檔檢查
  2. 檢查「同類重複檔」與「跨類標籤衝突檔」（SHA-256 精確雜湊 + 同檔名檢查）
  3. 檢查「連拍／高度相似圖」防洩漏（檔名時間戳 IMG_YYYYMMDD_HHMMSS / EXIF 時間差 + dHash 感知雜湊）
  4. 提供「依日期隔離（Date-Isolated）」自動最佳分層切分建議，並可一鍵安全複製至 train/val/test
  5. 切分後執行「跨切分資料洩漏驗證」（零重複、零近重複、零跨切分同日連拍）

使用方式：
  直接貼到 Google Colab 分格（以 `# %%` 區分 Cell）執行。
"""

# %% [Cell 1] 掛載 Google Drive 與基本設定
import os
import re
import shutil
import hashlib
import itertools
from pathlib import Path
from datetime import datetime
from collections import defaultdict, Counter

import numpy as np
import pandas as pd
from PIL import Image, ImageOps, ExifTags

# 若在 Google Colab 執行則自動掛載 Drive
try:
    from google.colab import drive
    if not os.path.exists("/content/drive/MyDrive"):
        drive.mount("/content/drive")
except ImportError:
    pass

# ====== 路徑與參數設定（依你的 Drive 結構調整）======
DATASET_ROOT = Path("/content/drive/MyDrive/deeplearning_dataset")
RAW_DIR_CANDIDATES = ["unsorted", "raw"]  # 自動偵測 unsorted 或 raw
CLASSES = ["paper", "paper_container", "metal_can"]
VALID_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}

# 連拍與近重複偵測門檻
BURST_SECONDS_THRESHOLD = 15   # 同類別相鄰拍攝時間 <= 15 秒視為連拍群組
DHASH_HAMMING_THRESHOLD = 6    # 64-bit dHash 漢明距離 <= 6 視為高度相似／近重複

# 目標切分比例（train / val / test）
TARGET_RATIOS = {"train": 0.70, "val": 0.15, "test": 0.15}

# 自動定位 raw / unsorted 資料夾
RAW_DIR = None
for cand in RAW_DIR_CANDIDATES:
    p = DATASET_ROOT / cand
    if p.exists():
        RAW_DIR = p
        break

if RAW_DIR is None:
    raise FileNotFoundError(
        f"在 {DATASET_ROOT} 底下找不到 {RAW_DIR_CANDIDATES}，請確認資料夾路徑。"
    )

OUTPUT_DIR = DATASET_ROOT / "audit_reports"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
print(f"[OK] 資料集根目錄：{DATASET_ROOT}")
print(f"[OK] 原始資料資料夾：{RAW_DIR}")
print(f"[OK] 稽核報表輸出：{OUTPUT_DIR}")


# %% [Cell 2] 影像輔助工具：SHA-256、時間戳解析、EXIF 檢查、dHash 感知雜湊
EXIF_DATETIME_TAGS = {
    k for k, v in ExifTags.TAGS.items()
    if v in ("DateTimeOriginal", "DateTimeDigitized", "DateTime")
}
EXIF_ORIENTATION_TAG = next(
    (k for k, v in ExifTags.TAGS.items() if v == "Orientation"), None
)

def compute_sha256(filepath: Path, chunk_size: int = 65536) -> str:
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()

def parse_timestamp_from_name(filename: str):
    """支援常見手機命名：IMG_20261217_202248.jpg / 20261217_202248 / PXL_..."""
    m = re.search(r"(20\d{6})[_-]?(\d{6})", filename)
    if m:
        try:
            dt = datetime.strptime(m.group(1) + m.group(2), "%Y%m%d%H%M%S")
            return dt, m.group(1)
        except ValueError:
            pass
    m_date = re.search(r"(20\d{6})", filename)
    if m_date:
        try:
            dt = datetime.strptime(m_date.group(1), "%Y%m%d")
            return dt, m_date.group(1)
        except ValueError:
            pass
    return None, "unknown"

def compute_dhash(img: Image.Image, hash_size: int = 8) -> int:
    """純 Pillow + NumPy 實作 64-bit Difference Hash（無須額外安裝套件）"""
    gray = img.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.LANCZOS)
    pixels = np.asarray(gray, dtype=np.int16)
    diff = pixels[:, 1:] > pixels[:, :-1]
    bits = diff.flatten()
    val = 0
    for b in bits:
        val = (val << 1) | int(b)
    return val

def hamming_distance(h1: int, h2: int) -> int:
    return (h1 ^ h2).bit_count()

def inspect_image(filepath: Path):
    """讀取影像基本資訊、壞檔狀態、模式、尺寸、EXIF 旋轉與拍攝時間、dHash"""
    info = {
        "corrupt": False,
        "error": "",
        "mode": "",
        "width": 0,
        "height": 0,
        "has_alpha": False,
        "exif_orientation": 1,
        "exif_dt": None,
        "dhash": None,
    }
    try:
        with Image.open(filepath) as im:
            info["mode"] = im.mode
            info["has_alpha"] = im.mode in ("RGBA", "LA") or (
                im.mode == "P" and "transparency" in im.info
            )
            exif = im.getexif()
            if exif:
                if EXIF_ORIENTATION_TAG and EXIF_ORIENTATION_TAG in exif:
                    info["exif_orientation"] = int(exif[EXIF_ORIENTATION_TAG])
                for tag_id in EXIF_DATETIME_TAGS:
                    if tag_id in exif and isinstance(exif[tag_id], str):
                        try:
                            info["exif_dt"] = datetime.strptime(
                                exif[tag_id].strip(), "%Y:%m:%d %H:%M:%S"
                            )
                            break
                        except ValueError:
                            pass
            im_fixed = ImageOps.exif_transpose(im)
            info["width"], info["height"] = im_fixed.size
            info["dhash"] = compute_dhash(im_fixed)
    except Exception as e:
        info["corrupt"] = True
        info["error"] = str(e)
    return info


# %% [Cell 3] 盤點 raw/unsorted 並掃描重複檔、跨類衝突、壞檔與日期分佈
def scan_folder(base_dir: Path, split_name: str = "unsorted") -> pd.DataFrame:
    rows = []
    for cls in CLASSES:
        cls_dir = base_dir / cls
        if not cls_dir.exists():
            print(f"[警告] 找不到資料夾：{cls_dir}")
            continue
        for p in sorted(cls_dir.rglob("*")):
            if not p.is_file():
                continue
            ext = p.suffix.lower()
            is_img = ext in VALID_EXTS
            name_dt, date_str = parse_timestamp_from_name(p.name)
            sha256 = compute_sha256(p)
            img_info = inspect_image(p) if is_img else {
                "corrupt": True, "error": f"非影像副檔名: {ext}",
                "mode": "", "width": 0, "height": 0, "has_alpha": False,
                "exif_orientation": 1, "exif_dt": None, "dhash": None,
            }
            # 優先採用檔名時間戳，若無則退回 EXIF 時間
            capture_dt = name_dt or img_info["exif_dt"]
            if date_str == "unknown" and capture_dt is not None:
                date_str = capture_dt.strftime("%Y%m%d")

            rows.append({
                "split": split_name,
                "class": cls,
                "filename": p.name,
                "path": str(p),
                "ext": ext,
                "size_bytes": p.stat().st_size,
                "sha256": sha256,
                "capture_date": date_str,
                "capture_dt": capture_dt,
                "corrupt": img_info["corrupt"],
                "error": img_info["error"],
                "mode": img_info["mode"],
                "width": img_info["width"],
                "height": img_info["height"],
                "has_alpha": img_info["has_alpha"],
                "exif_orientation": img_info["exif_orientation"],
                "dhash": img_info["dhash"],
            })
    return pd.DataFrame(rows)

print("正在掃描 raw/unsorted 影像（含 SHA-256 與 dHash，約需數十秒）...")
df_raw = scan_folder(RAW_DIR, split_name=RAW_DIR.name)
df_raw.to_csv(OUTPUT_DIR / "raw_inventory.csv", index=False, encoding="utf-8-sig")

print("\n================ 1. 各類別總張數盤點 ================")
cls_counts = df_raw["class"].value_counts().reindex(CLASSES, fill_value=0)
for c, n in cls_counts.items():
    print(f"  {c:<18s}: {n:4d} 張")
print(f"  {'TOTAL':<18s}: {len(df_raw):4d} 張")
if cls_counts.min() > 0:
    imbalance_ratio = cls_counts.max() / cls_counts.min()
    print(f"  類別不平衡倍率 (max/min): {imbalance_ratio:.2f}x")

print("\n================ 2. 壞檔 / 透明底 / EXIF 旋轉檢查 ================")
corrupt_df = df_raw[df_raw["corrupt"]]
alpha_df = df_raw[df_raw["has_alpha"]]
rot_df = df_raw[df_raw["exif_orientation"] != 1]
print(f"  壞檔或非影像檔: {len(corrupt_df)} 張")
print(f"  RGBA/透明底影像: {len(alpha_df)} 張")
print(f"  含 EXIF 旋轉標記(Orientation!=1): {len(rot_df)} 張（訓練時務必做 ImageOps.exif_transpose）")
if len(corrupt_df) > 0:
    print(corrupt_df[["class", "filename", "error"]])

print("\n================ 3. 精確重複檔與跨類標籤衝突（SHA-256） ================")
dup_groups = df_raw.groupby("sha256").filter(lambda g: len(g) > 1)
within_dups = []
cross_conflicts = []
for h, g in dup_groups.groupby("sha256"):
    uniq_classes = sorted(g["class"].unique())
    if len(uniq_classes) == 1:
        within_dups.append(g)
        print(f"  [同類重複] class={uniq_classes[0]} | files={g['filename'].tolist()}")
    else:
        cross_conflicts.append(g)
        pairs = list(zip(g["class"], g["filename"]))
        print(f"  [!! 跨類標籤衝突 !!] {pairs}  <-- 必須人工複核刪除錯誤類別的那張！")

if not within_dups and not cross_conflicts:
    print("  [OK] 無 SHA-256 完全重複檔。")

print("\n================ 4. 依拍攝日期分佈（YYYYMMDD） ================")
pivot_date = pd.pivot_table(
    df_raw, index="capture_date", columns="class",
    values="filename", aggfunc="count", fill_value=0
).reindex(columns=CLASSES, fill_value=0)
pivot_date["TOTAL"] = pivot_date.sum(axis=1)
print(pivot_date)

print(f"\n================ 5. 同類緊密連拍偵測（<= {BURST_SECONDS_THRESHOLD}s） ================")
burst_rows = []
for cls, g in df_raw[df_raw["capture_dt"].notna()].groupby("class"):
    g = g.sort_values("capture_dt").reset_index(drop=True)
    for i in range(len(g) - 1):
        diff_s = (g.loc[i + 1, "capture_dt"] - g.loc[i, "capture_dt"]).total_seconds()
        if 0 < diff_s <= BURST_SECONDS_THRESHOLD:
            burst_rows.append({
                "class": cls,
                "file_a": g.loc[i, "filename"],
                "file_b": g.loc[i + 1, "filename"],
                "delta_sec": int(diff_s),
                "date": g.loc[i, "capture_date"],
            })
df_bursts = pd.DataFrame(burst_rows)
print(f"  偵測到 {len(df_bursts)} 組緊密連拍（同日隔離切分可天然避免連拍跨切分洩漏）：")
if len(df_bursts) > 0:
    print(df_bursts.to_string(index=False))

print(f"\n================ 6. 視覺高度相似圖偵測（dHash Hamming <= {DHASH_HAMMING_THRESHOLD}） ================")
valid_hash_df = df_raw[df_raw["dhash"].notna()].reset_index(drop=True)
near_dup_rows = []
for i in range(len(valid_hash_df)):
    hi = int(valid_hash_df.loc[i, "dhash"])
    for j in range(i + 1, len(valid_hash_df)):
        if valid_hash_df.loc[i, "sha256"] == valid_hash_df.loc[j, "sha256"]:
            continue  # 精確重複已在前面列出
        hj = int(valid_hash_df.loc[j, "dhash"])
        dist = hamming_distance(hi, hj)
        if dist <= DHASH_HAMMING_THRESHOLD:
            near_dup_rows.append({
                "hamming": dist,
                "class_a": valid_hash_df.loc[i, "class"],
                "file_a": valid_hash_df.loc[i, "filename"],
                "class_b": valid_hash_df.loc[j, "class"],
                "file_b": valid_hash_df.loc[j, "filename"],
            })
df_near = pd.DataFrame(near_dup_rows)
print(f"  偵測到 {len(df_near)} 組高度相似圖：")
if len(df_near) > 0:
    print(df_near.head(30).to_string(index=False))


# %% [Cell 4] 自動搜尋最佳「依日期隔離（Date-Isolated）」切分方案 + 產生切分清單
# 先過濾掉壞檔、跨類衝突檔與同類重複檔（保留第一筆）
conflict_hashes = {
    h for h, g in df_raw.groupby("sha256") if g["class"].nunique() > 1
}
df_clean = df_raw[
    (~df_raw["corrupt"]) & (~df_raw["sha256"].isin(conflict_hashes))
].drop_duplicates(subset=["sha256"], keep="first").reset_index(drop=True)

print(f"\n清理後可用唯一影像：{len(df_clean)} 張"
      f"（排除壞檔 {len(corrupt_df)}、跨類衝突雜湊 {len(conflict_hashes)} 組、"
      f"同類重複 {len(df_raw) - len(corrupt_df) - len(df_clean) - df_raw['sha256'].isin(conflict_hashes).sum()} 張）")
if len(conflict_hashes) > 0:
    print("[注意] 上述跨類標籤衝突檔已暫時排除於自動切分之外，請人工確認正確類別後刪掉錯誤副本再重跑！")

def find_best_date_isolated_split(df: pd.DataFrame, target_ratios=TARGET_RATIOS):
    """
    將每個拍攝日期 (capture_date) 視為不可拆分的群組，
    窮舉（或啟發式搜尋）最佳的 (train_dates, val_dates, test_dates) 分配，
    確保：
      1. 每個 split 的三個類別至少各有 1 張（避免空類別）
      2. 各類別在 train / val / test 的比例盡可能貼近 70% / 15% / 15%
      3. 同一天拍攝的所有照片絕不跨切分（徹底防止同批連拍與背景洩漏）
    """
    dates = sorted(df["capture_date"].unique())
    if len(dates) < 3:
        raise ValueError("日期數少於 3 天，無法做三切分日期隔離，請改用連拍群組 (session) 隔離。")

    # 預先計算每日各類張數
    date_vecs = {}
    for d in dates:
        sub = df[df["capture_date"] == d]
        date_vecs[d] = np.array([(sub["class"] == c).sum() for c in CLASSES], dtype=float)
    total_vec = sum(date_vecs.values())

    best_score = float("inf")
    best_assign = None

    # 若日期數 <= 12，精確窮舉所有 (val, test) 日期子集（val/test 各取 1~3 天）
    max_holdout_days = min(3, max(1, len(dates) // 3))
    for n_test in range(1, max_holdout_days + 1):
        for test_dates in itertools.combinations(dates, n_test):
            test_set = set(test_dates)
            rem1 = [d for d in dates if d not in test_set]
            for n_val in range(1, min(max_holdout_days, len(rem1) - 1) + 1):
                for val_dates in itertools.combinations(rem1, n_val):
                    val_set = set(val_dates)
                    train_dates = [d for d in rem1 if d not in val_set]

                    v_tr = sum(date_vecs[d] for d in train_dates)
                    v_va = sum(date_vecs[d] for d in val_dates)
                    v_te = sum(date_vecs[d] for d in test_dates)

                    # 硬條件：每個 split 的每個類別都要 >= 2（若總量極少則退回 >= 1）
                    min_req = 2 if total_vec.min() >= 15 else 1
                    if (v_tr < min_req).any() or (v_va < min_req).any() or (v_te < min_req).any():
                        continue

                    # 計算整體與逐類比例偏差 (L2 誤差)
                    r_tr = v_tr / np.maximum(total_vec, 1)
                    r_va = v_va / np.maximum(total_vec, 1)
                    r_te = v_te / np.maximum(total_vec, 1)

                    cls_err = (
                        np.mean((r_tr - target_ratios["train"]) ** 2)
                        + np.mean((r_va - target_ratios["val"]) ** 2)
                        + np.mean((r_te - target_ratios["test"]) ** 2)
                    )
                    tot_err = (
                        (v_tr.sum() / total_vec.sum() - target_ratios["train"]) ** 2
                        + (v_va.sum() / total_vec.sum() - target_ratios["val"]) ** 2
                        + (v_te.sum() / total_vec.sum() - target_ratios["test"]) ** 2
                    )
                    # 偏好將較新的日期放在 test（模擬真實時間外推）
                    recency_bonus = -0.002 * sum(dates.index(d) for d in test_dates) / len(dates)
                    score = cls_err + tot_err + recency_bonus
                    if score < best_score:
                        best_score = score
                        best_assign = (train_dates, list(val_dates), list(test_dates))

    return best_assign

best_assign = find_best_date_isolated_split(df_clean)
if best_assign is None:
    print("[警告] 無法找到滿足每類 >= 2 張的純日期隔離方案，請補拍少數類別或放寬 min_req。")
else:
    train_dates, val_dates, test_dates = best_assign
    date_to_split = {}
    for d in train_dates: date_to_split[d] = "train"
    for d in val_dates:   date_to_split[d] = "val"
    for d in test_dates:  date_to_split[d] = "test"

    df_clean["proposed_split"] = df_clean["capture_date"].map(date_to_split)
    manifest_path = OUTPUT_DIR / "proposed_split_manifest.csv"
    df_clean.to_csv(manifest_path, index=False, encoding="utf-8-sig")

    print("\n================ 建議之「日期隔離」切分方案 ================")
    print(f"  train 日期 ({len(train_dates)} 天): {train_dates}")
    print(f"  val   日期 ({len(val_dates)} 天): {val_dates}")
    print(f"  test  日期 ({len(test_dates)} 天): {test_dates}")
    summary = pd.pivot_table(
        df_clean, index="proposed_split", columns="class",
        values="filename", aggfunc="count", fill_value=0
    ).reindex(index=["train", "val", "test"], columns=CLASSES, fill_value=0)
    summary["TOTAL"] = summary.sum(axis=1)
    summary["RATIO(%)"] = (summary["TOTAL"] / summary["TOTAL"].sum() * 100).round(1)
    print(summary)
    print(f"\n[OK] 已輸出切分建議清單：{manifest_path}")


# %% [Cell 5] （選用）依切分清單複製檔案到 train / val / test
# 預設 DRY_RUN = True，只預覽不實際複製！確認沒問題且已處理完跨類衝突後，再改成 False 執行。
DRY_RUN = True

def execute_split_copy(manifest_df: pd.DataFrame, dry_run: bool = True):
    if "proposed_split" not in manifest_df.columns:
        raise ValueError("manifest_df 缺少 proposed_split 欄位")
    for split in ["train", "val", "test"]:
        for cls in CLASSES:
            target_dir = DATASET_ROOT / split / cls
            if not dry_run:
                target_dir.mkdir(parents=True, exist_ok=True)

    copied = 0
    for _, row in manifest_df.iterrows():
        src = Path(row["path"])
        dst = DATASET_ROOT / row["proposed_split"] / row["class"] / src.name
        if dry_run:
            copied += 1
        else:
            if not dst.exists():
                shutil.copy2(src, dst)
                copied += 1
    mode_str = "【預覽 DRY_RUN】" if dry_run else "【實際複製完成】"
    print(f"{mode_str} 共計 {copied} 張影像對應至 {DATASET_ROOT}/{{train,val,test}}/")

if best_assign is not None:
    execute_split_copy(df_clean, dry_run=DRY_RUN)


# %% [Cell 6] 切分後「防連拍洩漏」獨立稽核工具（無論手動切分或程式切分皆可跑）
def audit_split_leakage():
    dfs = []
    for sp in ["train", "val", "test"]:
        sp_dir = DATASET_ROOT / sp
        if sp_dir.exists():
            d = scan_folder(sp_dir, split_name=sp)
            if len(d) > 0:
                dfs.append(d)

    if not dfs:
        print("\n[提示] 目前 train / val / test 資料夾尚為空，待切分完成後重跑本格即可執行防洩漏稽核。")
        return

    df_all = pd.concat(dfs, ignore_index=True)
    print("\n================ 切分後資料集盤點 ================")
    tbl = pd.pivot_table(
        df_all, index="split", columns="class",
        values="filename", aggfunc="count", fill_value=0
    ).reindex(index=["train", "val", "test"], columns=CLASSES, fill_value=0)
    tbl["TOTAL"] = tbl.sum(axis=1)
    print(tbl)

    # 檢查 1：跨 split 精確重複 (SHA-256)
    leak_exact = df_all.groupby("sha256").filter(lambda g: g["split"].nunique() > 1)
    print(f"\n[稽核 1] 跨切分精確重複（SHA-256）：{leak_exact['sha256'].nunique()} 組")
    if len(leak_exact) > 0:
        print(leak_exact[["split", "class", "filename", "sha256"]])

    # 檢查 2：跨 split 同日期重疊
    date_splits = df_all[df_all["capture_date"] != "unknown"].groupby("capture_date")["split"].nunique()
    overlap_dates = date_splits[date_splits > 1].index.tolist()
    print(f"[稽核 2] 跨切分同日期重疊：{len(overlap_dates)} 天 {overlap_dates}")

    # 檢查 3：跨 split 高度相似圖 (dHash <= DHASH_HAMMING_THRESHOLD)
    valid = df_all[df_all["dhash"].notna()].reset_index(drop=True)
    cross_near = []
    for i in range(len(valid)):
        for j in range(i + 1, len(valid)):
            if valid.loc[i, "split"] == valid.loc[j, "split"]:
                continue
            if valid.loc[i, "sha256"] == valid.loc[j, "sha256"]:
                continue
            dist = hamming_distance(int(valid.loc[i, "dhash"]), int(valid.loc[j, "dhash"]))
            if dist <= DHASH_HAMMING_THRESHOLD:
                cross_near.append({
                    "hamming": dist,
                    "split_a": valid.loc[i, "split"], "file_a": valid.loc[i, "filename"],
                    "split_b": valid.loc[j, "split"], "file_b": valid.loc[j, "filename"],
                })
    print(f"[稽核 3] 跨切分高度相似圖（dHash <= {DHASH_HAMMING_THRESHOLD}）：{len(cross_near)} 組")
    if cross_near:
        print(pd.DataFrame(cross_near).head(20).to_string(index=False))

    # 檢查 4：跨 split 緊密連拍時間差（<= 30 秒）
    dt_valid = df_all[df_all["capture_dt"].notna()].sort_values("capture_dt").reset_index(drop=True)
    cross_burst = []
    for i in range(len(dt_valid) - 1):
        if dt_valid.loc[i, "split"] != dt_valid.loc[i + 1, "split"]:
            diff_s = (dt_valid.loc[i + 1, "capture_dt"] - dt_valid.loc[i, "capture_dt"]).total_seconds()
            if diff_s <= 30:
                cross_burst.append({
                    "delta_sec": int(diff_s),
                    "split_a": dt_valid.loc[i, "split"], "file_a": dt_valid.loc[i, "filename"],
                    "split_b": dt_valid.loc[i + 1, "split"], "file_b": dt_valid.loc[i + 1, "filename"],
                })
    print(f"[稽核 4] 跨切分緊密連拍（<= 30s）：{len(cross_burst)} 組")
    if cross_burst:
        print(pd.DataFrame(cross_burst).to_string(index=False))

    if len(leak_exact) == 0 and len(overlap_dates) == 0 and len(cross_near) == 0 and len(cross_burst) == 0:
        print("\n[PASS] 所有防洩漏稽核項目全數通過！可安心進入訓練。")

    # 額外檢查：field_test 是否存在且與 train/val/test 無 SHA-256 重複
    ft_dir = DATASET_ROOT / "field_test"
    if ft_dir.exists():
        ft_files = [p for p in sorted(ft_dir.rglob("*")) if p.is_file() and p.suffix.lower() in VALID_EXTS]
        ft_hashes = {compute_sha256(p): p.name for p in ft_files}
        overlap_ft = df_all[df_all["sha256"].isin(ft_hashes.keys())]
        print(f"\n[加驗] field_test 真實場域困難集：{len(ft_files)} 張 | 與 train/val/test 重複：{len(overlap_ft)} 張")
        if len(overlap_ft) > 0:
            print(overlap_ft[["split", "class", "filename"]])

audit_split_leakage()
