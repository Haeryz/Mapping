# 致遠樓 1F 室內定位與智慧導覽

上傳一張照片 → 判斷你在 14 個位置中的哪一個 → 選目的地 → 在一樓平面圖上畫出路線。

## 照片編號要注意
照片資料夾的編號**和地圖編號不同**：資料夾 1–11 拍的是地圖 2–12 號，資料夾 13–15 才與地圖相同（資料夾 12 是空的）。
對照表在 `data/photo_map.json`，是照門牌與場景逐一核對的。`Day/pos 3` 的後 7 張其實拍的是 11 號，也在這裡更正，原檔沒有移動。
新增照片時請照同樣的編號放，或直接改這個檔案。

## 第一次使用（Windows）
1. 把整個 `indoor_nav` 資料夾解壓縮到桌面。
2. 照片放在專案裡的 `Day/pos 1` … `Day/pos 15` 與 `Night/pos 1` … `Night/pos 15`。
   （也支援舊的 `position_2/day` 格式：放在專案內的 `photos`，或桌面的 `致遠樓1樓`。）
3. 依序雙擊：
   - `1_install.bat`：安裝 uv、Python 與套件（只需一次，要連網路；不必先裝 Python 或 Anaconda）
   - `2_build_and_evaluate.bat`：建立資料庫並計算準確率（第一次會下載模型）
   - `3_start_web.bat`：開啟網頁，要關閉就關掉黑色視窗

## 用指令執行（Mac／Linux／Windows）
先安裝 [uv](https://docs.astral.sh/uv/getting-started/installation/)，再於專案資料夾執行：

```
uv sync                         # 建立 .venv 並安裝套件
uv run test_core.py             # 測試
uv run evaluate.py              # 建立資料庫並計算準確率
uv run streamlit run app.py     # 開啟網頁
```

- 增減套件：`uv add 套件名`、`uv remove 套件名`；更新版本：`uv lock --upgrade`。
- `pyproject.toml` 和 `uv.lock` 要一起保留，才能裝出相同的版本。
- 把專案複製到別台電腦時，不要複製 `.venv`，到那邊重新安裝即可。

## 結果在哪裡
`results` 資料夾：`report.md`（可直接整理進期末報告）、`confusion_matrix.png`、`model_comparison.png`，以及 CSV 明細。

## Demo 建議
- **用新拍的照片**，不要用資料庫裡的照片，否則相似度會是 1.00，看不出真本事。
- 示範「無法可靠定位」：上傳 `data/unknown` 裡的南側電梯口照片，並先確認目前的門檻會拒絕它。
- 手機使用：手機和電腦連同一個 Wi-Fi，開啟黑色視窗顯示的 Network URL。學校網路可能會擋，請先試過。

## 做法
| 步驟 | 作法 |
|---|---|
| 特徵 | 預訓練 DINOv2-Small，不微調；取整張圖的特徵加上各區塊平均，正規化成 768 維 |
| 檢索 | FAISS 內積（等於 cosine similarity），取最像的 5 張 |
| 重新排序 | 最像的 20 張再用 LightGlue 逐點比對，剔除不合幾何的配對後，吻合點越多排越前面 |
| 決策 | 前 5 張加權投票；吻合點數低於門檻就回答「無法可靠定位」 |
| 路線 | NetworkX A*，節點與走道在 `data/map.json` |
| 文字描述 | 使用者可補一句描述；門牌號碼直接比對，其餘用多語句向量比對 `data/landmarks.json` |
| 比較 | 整張圖：ResNet50、CLIP、EigenPlaces、DINOv2-Base、DINOv2；局部比對：ORB、SIFT、EfficientLoFTR、LightGlue |
| 評估 | 同場次、不同時間、方向未收錄三種測試，另外看容易認錯的走廊；附信賴區間、成對檢定與所需樣本數 |

## 可以調整的地方
- 距離：`data/map.json` 的 `meters_per_px` 是**估計值**。量一段走廊的實際公尺數，除以網頁顯示的公尺數，再乘上原本的值。
- 文字描述：把 `data/descriptions.csv` 的 `description` 換成同學寫的句子（`source` 改成來源），重跑評估。目前的描述是模擬的。
- 評估第一次約 20 分鐘；`uv run evaluate.py --fast` 會略過最慢的 EfficientLoFTR。比對結果存在 `data/cache`，新增照片時只算新的。
- 其他樓層的照片放進 `data/unknown`，評估時會檢查系統能不能正確拒絕。
- 增減照片後，重跑 `2_build_and_evaluate.bat`。
- 地點名稱：改 `data/map.json` 的 `name`。

## 檔案
`core.py` 核心、`rerank.py` ORB／LightGlue 比對、`language.py` 文字描述、`methods.py` 其他比較方法、`significance.py` 統計檢定、`build_db.py` 建資料庫、`evaluate.py` 評估、`app.py` 網頁、`test_core.py` 路線與定位邏輯測試、`pyproject.toml` 與 `uv.lock` 套件清單與鎖定版本。
