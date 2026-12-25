# 同學的完整資料與結果

來自同學的 `indoor_nav_changes`，內容未修改。

- `data/`：237 張照片（14 個位置，白天＋晚上）的 DINOv2、ResNet50 特徵。沒有照片原檔。
- `results/`：同學的評估結果，包括 81 張獨立測試照片，以及 LightGlue 的逐張結果。
- `code/`：產生這些結果的程式，只供查閱。它要搭配原始的 `indoor_nav` 與 `lightglue` 套件，不能直接在這個專案執行。

`uv run train_compare.py` 會讀取這裡的資料。
