# -*- coding: utf-8 -*-
"""
03_gradio_demo_colab.py
=======================
台灣校園回收物影像三分類 — 期末發表用 Gradio 互動辨識 Demo（Colab 版）
特點：
  1. 直接載入 02_colab_resnet18_train_eval.py 產出的 best_resnet18_campus_3cls.pth
  2. 沿用相同 load_rgb()（EXIF 旋轉校正 + RGBA 轉白底）與前處理，避免訓練／推論不一致
  3. 顯示三類別機率條、台灣校園回收建議，並內建雙重場域防呆機制：
     - 「前端暗光亮度偵測（平均亮度 < 40）」：針對夜間無補光環境主動提醒開啟補光燈重拍
     - 「低信心度警示（< 60%）」：應對場域異物（如塑膠／寶特瓶）、嚴重堆疊或模糊情境
  4. 支援 Colab 產生公開分享連結（share=True），現場手機拍照或筆電傳圖即可即時 Demo
"""

# %% [Cell 1] 安裝 Gradio 並掛載 Google Drive
import os
import sys
import subprocess

try:
    import gradio as gr
except ImportError:
    subprocess.run(f"{sys.executable} -m pip install -q gradio", shell=True, check=True)
    import gradio as gr

try:
    from google.colab import drive
    if not os.path.exists("/content/drive/MyDrive"):
        drive.mount("/content/drive")
except ImportError:
    pass


# %% [Cell 2] 載入模型權重與定義推論函式
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image, ImageOps

CKPT_PATH = Path(
    "/content/drive/MyDrive/deeplearning_dataset/outputs/resnet18_3cls_exp/best_resnet18_campus_3cls.pth"
)
LOW_CONF_THRESHOLD = 0.60
LOW_LUMA_THRESHOLD = 40.0   # 實測夜間無補光平均亮度約 6~29，低於 40 主動提醒補光
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

if not CKPT_PATH.exists():
    raise FileNotFoundError(
        f"找不到模型權重檔：{CKPT_PATH}\n請先執行 02_colab_resnet18_train_eval.py 完成訓練。"
    )

ckpt = torch.load(CKPT_PATH, map_location=DEVICE, weights_only=False)
CLASSES = ckpt["classes"]
CLASSES_ZH = ckpt.get("classes_zh", ["紙類/紙箱", "紙容器", "鐵鋁罐"])
IMG_SIZE = ckpt.get("img_size", 224)
DROPOUT_P = ckpt.get("dropout_p", 0.3)
MEAN = ckpt.get("imagenet_mean", [0.485, 0.456, 0.406])
STD = ckpt.get("imagenet_std", [0.229, 0.224, 0.225])

DISPLAY_NAMES = {
    "paper": "紙類／紙箱 (paper)",
    "paper_container": "紙容器 (paper_container)",
    "metal_can": "鐵鋁罐 (metal_can)",
}

RECYCLE_TIPS = {
    "paper": "請投入【一般紙類／紙箱】回收桶（保持乾燥、勿混入沾油紙盒或塑膠膜）。",
    "paper_container": "請投入【紙容器／鋁箔包】專用桶（台灣規範與一般紙類分開處理，建議略沖洗壓扁）。",
    "metal_can": "請投入【鐵鋁罐／金屬類】回收桶（倒空殘液、簡單沖洗後壓扁更省空間）。",
}

def load_rgb_pil(img: Image.Image) -> Image.Image:
    im = ImageOps.exif_transpose(img)
    has_alpha = im.mode in ("RGBA", "LA") or (
        im.mode == "P" and "transparency" in im.info
    )
    if has_alpha:
        rgba = im.convert("RGBA")
        white_bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        return Image.alpha_composite(white_bg, rgba).convert("RGB")
    return im.convert("RGB")

infer_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=MEAN, std=STD),
])

model = models.resnet18(weights=None)
model.fc = nn.Sequential(
    nn.Dropout(p=DROPOUT_P),
    nn.Linear(model.fc.in_features, len(CLASSES)),
)
model.load_state_dict(ckpt["model_state_dict"])
model.to(DEVICE).eval()
print(f"[OK] 成功載入模型：{CKPT_PATH.name} (Val Macro-F1={ckpt.get('val_macro_f1', 0):.4f})")

@torch.no_grad()
def predict_recycle(image: Image.Image):
    if image is None:
        return {}, "請先上傳或拍攝一張回收物影像。"

    rgb_img = load_rgb_pil(image)
    # 前端平均亮度檢查（0~255 灰階均值，針對夜間暗光場域防呆）
    mean_luma = float(np.asarray(rgb_img.convert("L"), dtype=np.float32).mean())

    x = infer_transform(rgb_img).unsqueeze(0).to(DEVICE)
    probs = torch.softmax(model(x), dim=1)[0].cpu().numpy()

    prob_dict = {
        DISPLAY_NAMES.get(c, c): float(p)
        for c, p in zip(CLASSES, probs)
    }

    best_idx = int(probs.argmax())
    best_cls = CLASSES[best_idx]
    best_conf = float(probs[best_idx])

    if mean_luma < LOW_LUMA_THRESHOLD:
        advice = (
            f"🔦 **畫面過暗警示（平均亮度 {mean_luma:.1f} < {LOW_LUMA_THRESHOLD:.0f}）**\n\n"
            f"夜間無補光環境下模型容易受到桶內陰影干擾而誤判（目前參考輸出：**{DISPLAY_NAMES[best_cls]}**，{best_conf:.1%}）。\n"
            f"👉 **建議**：請開啟手機閃光燈或補光燈後重新拍攝，即可大幅恢復辨識準確率！"
        )
    elif best_conf < LOW_CONF_THRESHOLD:
        advice = (
            f"⚠️ **低信心度警示（最高僅 {best_conf:.1%}｜亮度 {mean_luma:.1f}）**\n\n"
            f"模型最傾向判斷為：**{DISPLAY_NAMES[best_cls]}**，但信心不足。\n"
            f"可能原因：畫面包含**非三類異物（如塑膠／寶特瓶）**、**跨類重疊遮擋**、或**模糊失焦**。\n"
            f"👉 建議：單獨拍攝主體或人工確認後再投入對應回收桶。"
        )
    else:
        advice = (
            f"✅ **辨識結果：{DISPLAY_NAMES[best_cls]}（信心度 {best_conf:.1%}｜亮度 {mean_luma:.1f}）**\n\n"
            f"♻️ **分類建議**：{RECYCLE_TIPS[best_cls]}"
        )

    return prob_dict, advice


# %% [Cell 3] 啟動 Gradio 互動介面（Colab 公開連結 share=True）
demo = gr.Interface(
    fn=predict_recycle,
    inputs=gr.Image(type="pil", label="上傳或拍攝回收物影像（單主體效果最佳）"),
    outputs=[
        gr.Label(num_top_classes=3, label="三分類預測機率"),
        gr.Markdown(label="校園回收建議與場域信心判讀"),
    ],
    title="♻️ 台灣校園回收物影像辨識系統（ResNet-18 三分類）",
    description=(
        "支援辨識台灣校園最常見之三類回收物：**紙類／紙箱 (paper)**、**紙容器 (paper_container)**、"
        "**鐵鋁罐 (metal_can)**。\n"
        "※ 內建雙重場域防呆：前端暗光偵測（平均亮度 < 40 提醒補光）與低信心度機制（< 60% 提示人工複核）。"
    ),
    allow_flagging="never",
)

demo.launch(share=True, debug=False)
