# ♻️ 基於 ResNet-18 之台灣校園回收物影像辨識與真實場域測試

> **深度學習課程專題（2026/12）**  
> 以台灣校園（工學院＋宿舍公共回收區）實拍影像建立無資料洩漏三分類資料集，透過兩階段遷移學習（ResNet-18）、Data-Centric 資料品管與 3×3 權重消融驗證，搭配夜間無補光／補光成對實測與雙重防呆 Gradio 互動系統。

---

## 1. 專題定位與分類定義

台灣校園資源回收制度與常見國外公開資料集（如 TrashNet 6 類）存在顯著域差：台灣明確區分 **一般紙類／紙箱** 與 **紙容器（便當盒、飲料紙杯、鋁箔包）**，且校園回收桶內普遍套有灰白色半透明塑膠垃圾袋。本專題第一階段聚焦台灣校園最常見之三類單主體辨識：

| 類別代碼 | 中文名稱 | 涵蓋常見品項 |
| :--- | :--- | :--- |
| `paper` | 紙類／紙箱 | 瓦楞紙箱、彩色餅乾盒／禮盒、報紙、影印講義紙、廢紙 |
| `paper_container` | 紙容器 | 淋膜紙便當盒、紙碗、飲料紙杯、鋁箔包／利樂包 |
| `metal_can` | 鐵鋁罐 | 汽水／咖啡／茶飲鋁罐與鐵罐 |

> ※ 玻璃（現場出現率極低）與塑膠（品項繁雜、反光變異大）於第一階段不列入封閉分類，誤丟之寶特瓶、塑膠水壺、跨類堆疊與夜間極暗影像改列為 **`field_test`（真實場域困難測試集）** 進行系統邊界實證。

---

## 2. 資料集規模與防洩漏切分（V3-Clean 最終凍結版）

橫跨 **12 個獨立拍攝日（2026/11/30–2026/12/22）**，經程式 SHA-256／dHash 去重與人工逐張視覺品管（移除重複、誤標修正、排除帶手寫標籤／鞋子或異物圖），嚴格執行**拍攝日期隔離（跨切分零重疊）**：

| 切分 | 拍攝日期隔離規則 | `paper` | `paper_container` | `metal_can` | 合計 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`train`** | 9 個獨立日（不含 `val` / `test` 日期） | 20 | 54 | 20 | **94 張** |
| **`val`** | `20261208`（1 個獨立日） | 3 | 7 | 3 | **13 張** |
| **`test`**（固定鎖定） | `20261216` + `20261217`（2 個獨立日） | 6 | 11 | 4 | **21 張** |
| **`field_test`** | 夜間無補光 (9) + 補光後 (8) + 跨類／異物混丟 (23) | — | — | — | **40 張** |
| **總計** | **零重複、零日期洩漏** | — | — | — | **168 張** |

---

## 3. 核心實驗成果（同一批固定測試集 `N = 21`）

### 3.1 訓練前後與外部基準對比
| 模型版本 | Test Accuracy | Test Macro-F1 | 說明 |
| :--- | :---: | :---: | :--- |
| Hugging Face `tonghahaha/trashnet-resnet18`（6 類映射） | 19.0% | 0.107 | 標準 ImageNet Norm 全猜 `metal`；無 Norm 亦無 `paper_container` 類且 `metal` 歸零 |
| 訓練前（ImageNet ResNet-18 + 隨機 3 類頭） | 33.3% | 0.273 | 隨機分類基準 |
| Stage 1（凍結骨幹，僅訓分類頭） | 71.4% | 0.673 | 1,539 可訓練參數即遠超 TrashNet 基準 |
| **V3-Clean Stage 2 主實驗（`sqrt`, Seed=42）** | **85.7%** | **0.866** | 僅錯 3 張，2 張彩色紙盒錯誤信心度 <60% 觸發警示 |
| **V3-Clean 最佳權重（`inverse`, 3-Seed 均值）** | **88.9% ± 2.3%** | **0.895 ± 0.021** | Seed=123 最高達 **90.5% / Macro-F1 0.914**（`paper` 83.3%, `metal_can` 100%） |

![訓練前後效能對比](figures/before_after_comparison.png)

### 3.2 3×3 類別權重消融實驗（3 策略 × 3 隨機種子）
| 權重策略 (`weight_mode`) | 無加權 Val CE Loss | 3-Seed Test Acc | 3-Seed Test Macro-F1 | `paper` Recall | `paper_container` Recall | `metal_can` Recall |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `none`（無加權） | `0.541 ± 0.041` | `85.7% ± 0.0%` | `0.859 ± 0.009` | `66.7%` | `93.9%` | `91.7%` |
| `sqrt`（溫和開根號） | `0.495 ± 0.049` | `87.3% ± 2.3%` | `0.879 ± 0.019` | `66.7%` | `93.9%` | **`100.0%`** |
| **`inverse`（反頻率平衡）** | **`0.494 ± 0.038`** | **`88.9% ± 2.3%`** | **`0.895 ± 0.021`** | **`72.2%`** | `93.9%` | **`100.0%`** |

![3x3 類別權重消融實驗](figures/ablation_weight_3seed.png)

> **Data-Centric 關鍵發現**：當少數類僅 12–13 張或混入未清洗雜訊時，強加權會放大雜訊反而表現更差；當少數類清洗並擴充至零重複的 20/20 張後，`none → sqrt → inverse` 在驗證損失與測試 Macro-F1 上全面呈單調正向提升。

### 3.3 訓練收斂曲線、混淆矩陣與錯判分析
| 訓練曲線 | 混淆矩陣 |
| :---: | :---: |
| ![訓練曲線](figures/training_curves.png) | ![混淆矩陣](figures/confusion_matrix_stage2.png) |

![錯判樣本圖庫](figures/error_gallery_stage2.png)

### 3.4 夜間暗光實測與雙重防呆機制
* **8 組夜間同桶「無補光 vs. 補光後」實測**：極暗環境（`luma 6–29`）下純單類 **0/3 全錯**且系統性偏向猜 `metal_can`；開啟補光（`luma 128–155`）後純單類 **3/3（100%）全數翻正**（平均信心度 `60.9% → 74.5%`）。
* **Gradio 雙重場域防呆**：於 `03_gradio_demo_colab.py` 實作 **前端亮度檢查（`mean_luma < 40` 主動提醒開啟補光燈）** ＋ **低信心度警示（`< 60%` 提醒人工複核）**。

---

## 4. 儲存庫目錄結構

```text
campus-recycle-resnet18/
├── README.md
├── requirements.txt
├── .gitignore
├── scripts/
│   ├── 01_dataset_inventory_and_split_check.py   # 資料盤點、SHA-256/dHash 去重與日期隔離稽核
│   ├── 02_colab_resnet18_train_eval.py           # 兩階段 ResNet-18 訓練、TrashNet 對照、3×3 消融與場域推論
│   └── 03_gradio_demo_colab.py                   # 含暗光 (<40) 與低信心度 (<60%) 雙防呆之 Gradio Demo
├── notebooks/
│   ├── 01_dataset_inventory_and_split_check.ipynb
│   ├── 02_colab_resnet18_train_eval.ipynb
│   └── 03_gradio_demo_colab.ipynb
├── results/                                      # V3-Clean 完整實驗 CSV 原始輸出
│   ├── before_after_comparison.csv
│   ├── ablation_weight_3seed_summary.csv
│   ├── ablation_weight_3seed_runs.csv
│   ├── test_predictions_stage2.csv
│   └── field_test_predictions.csv
└── figures/                                      # 專題報告用繁體中文高解析圖表
    ├── trashnet_3x6_reference_matrix.png
    ├── training_curves.png
    ├── before_after_comparison.png
    ├── confusion_matrix_stage2.png
    ├── error_gallery_stage2.png
    └── ablation_weight_3seed.png
```

---

## 5. 快速復現步驟（Google Colab T4 GPU）

* 📦 **完整資料集與最佳權重（`best_resnet18_campus_3cls.pth`）公開雲端**：[Google Drive `deeplearning_dataset`](https://drive.google.com/drive/folders/1qbEWXnQgOZNwuiswE0dYVfpMByRxzh60?usp=sharing)
* 🎬 **53 秒 Gradio 雙防呆實機操作影片**：[`demo.mp4`](https://drive.google.com/file/d/1Z9M1ywZzKXw1z9BfY8ZQlAYId36a9nWa/view?usp=sharing)

1. 點開上方 Google Drive 共用資料夾，選擇 **「新增捷徑至雲端硬碟 → 我的雲端硬碟」**（或下載後放置於 `/content/drive/MyDrive/deeplearning_dataset/`），即可完全對應程式預設路徑、免修改程式碼。
2. 開啟 `notebooks/02_colab_resnet18_train_eval.ipynb`（執行階段選 **T4 GPU**），按「全部執行」即可自動完成日期隔離同步、防洩漏檢查、RAM 預載快取、兩階段訓練、3×3 權重消融與場域推論（全程約 2.5–3 分鐘）。
3. 開啟 `notebooks/03_gradio_demo_colab.ipynb` 載入 `outputs/resnet18_3cls_exp/best_resnet18_campus_3cls.pth`，即可取得公開 Gradio 互動辨識網址。
---

## 6. 已知限制與未來改進方向

1. **測試集規模**：固定測試集 `N=21`（每張約 ±4.8%），已透過 3-Seed Mean ± Std 降低單次評估偏差，未來可持續累積跨週／跨建物樣本。
2. **跨類混丟與異物過度自信（OOD）**：單標籤封閉三分類器在畫面同時含大型塑膠水壺／寶特瓶與清晰回收物時，仍可能輸出高信心度單類標籤；未來第二階段建議升級為 **物件偵測模型（YOLO）** 搭配固定硬體補光與單件投入口。
