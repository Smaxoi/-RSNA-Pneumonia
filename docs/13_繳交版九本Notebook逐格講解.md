# RSNA G3 九本 Notebook 逐格講解

依據 `Checkpoint3-0 程式碼 ZIP` 內的實際版本。打開解壓後的 `notebooks/` 目錄，先用下表的「畫面標題」或「搜尋文字」定位，再讀後面的講解。Cell 編號僅供對照檔案順序，Kaggle 左邊的 `In [n]` 會隨執行順序改變。

## 先找到程式再讀

在 Kaggle 右側 **Table of contents** 點對應的標題，程式就在標題下面。如果要找某一行，複製下表的搜尋文字，在開啟 Notebook 的頁面按 **Ctrl+F**。若瀏覽器沒有找到摺疊內容，先在右側點標題或展開那一段。兩本林明和的 Notebook 以搜尋程式文字定位。

### Round 0、B 組、古晏慈全量 s、施柏丞 640、楊鑫 CLAHE 共用位置

| 要看什麼 | Kaggle 右側找這個標題 | 也可搜尋 |
|---|---|---|
| 模型、影像大小、訓練設定 | 第一個程式框，標在 `CONFIG` 下 | `SUBSET_PATIENTS` |
| 安裝與載入共用評分 | 安裝與下載共用的 metric.py | `WANDB_DISABLED` |
| 切訓練／驗證、算 checksum | 讀標註並切 train / val，印出 checksum | `.agg(n_boxes=` |
| DICOM 轉 PNG、寫 YOLO 標註 | DICOM → PNG，並寫出 YOLO 格式標註 | `def process(row):` |
| 開始訓練、取得權重 | 訓練 | `model.train(` |
| 推論、座標還原與固定門檻 | 在驗證集上用「官方 metric」算分 | `SCALE = ORIG / IMG_SIZE` |
| 掃 confidence 和 shrink | 掃門檻，然後產生回報行 | `SWEEP = np.concatenate` |
| 畫掃描曲線 | 門檻掃描曲線圖 | `plt.figure(figsize=(7, 5))` |
| 畫人工框、預測框範例 | 預測範例圖 | `check_id =` |

### 各本的差異位置

| Notebook | 要看什麼 | 在程式碼裡搜尋 |
|---|---|---|
| Round 0 基準 | 一影像一列，再切 8,000 張 | `.agg(n_boxes=`、`train_size=SUBSET_PATIENTS` |
| A 組原始權重匯出 | 搜尋權重、載入權重、輸出 JSONL | `A_round0_best.pt`、`best = WEIGHTS_PATH`、`round0_val_predictions.jsonl` |
| B 組擴大訓練 | 先存全資料，再從全資料扣掉原驗證集 | `all_images = per_image.copy()`、`per_image = all_images` |
| B 組、全量 s、640 | 匯出逐圖預測 | `pred_path = Path(WORK)` |
| 古晏慈全量 s | 確認選用的模型 | `"yolov8s.pt"`，看最上方設定區那一筆 |
| 施柏丞 640 | 確認解析度與 Mosaic | `IMG_SIZE`、`MOSAIC`，看最上方設定區 |
| 楊鑫 CLAHE | 增強函式、資料匯出、三張錯誤圖 | `cv2.createCLAHE`、`export_dir = Path(`、`output_dir = Path(` |
| 林明和原始掃描 | 依序找 confidence × shrink、NMS、錯誤拆解、bootstrap、額外篩框、回報 | `CONF_FINE =`、`NMS_LIST =`、`conf_cap_err =`、`conf_cap_boot =`、`def apply_extra_filter`、`line_r0 =` |
| 林明和 B 權重 | 找載入的權重及最後固定點複驗 | `B_full_train_best.pt`、`EVAL_CONF = 0.08` |
| 提交 Kaggle | 找驗證最佳設定、讀測試 ID、組 CSV、自檢 | `BEST_SHRINK, (BEST_CONF`、`sample_sub = pd.read_csv`、`test_files =`、`ok = True` |

完整流程是標註 CSV 和 DICOM → 固定資料切分 → PNG、YOLO 標註和 `data.yaml` → 訓練得到 `best.pt` → 驗證推論 → RSNA 評分、找錯誤、選參數 → 對測試集推論 → 寫出 `submission.csv`。第 1 本先完整讀一遍。其餘同模板的 Notebook 遇到相同 Cell 可對照第 1 本，重點讀各自改動處。

## 1. `round0_kaggle_baseline.ipynb`｜共同基準

| Cell | 實際程式在做什麼 | 讀完要能指出的東西 |
|---:|---|---|
| 2 | 集中設定 `SEED`、`SUBSET_PATIENTS`、`VAL_RATIO`、模型大小、影像尺寸、epochs、batch、Mosaic 和評分門檻，並找原始資料的掛載路徑。 | 8,000 張是子集總量，0.2 是切給驗證的比例。訓練 batch 16 與推論每批讀 64 張是兩個設定。 |
| 4 | 準備套件與共用 `metric.py`，設定資料和輸出路徑、讀取 NumPy／Pandas／OpenCV／pydicom 等依賴。 | 同一支 `metric.py` 負責驗證競賽分數。重新執行前要知道目前 Python 實際從哪裡 import。 |
| 6 | `labels.groupby("patientId")` 把多列框資料聚合為一張影像一列，合併三類標註，按 ID 排序。先分層取 8,000，再分層切 80／20。排序驗證 ID 以管線符號串接，取 MD5 前 12 位。 | 6,400 train、1,600 val、checksum `2f22fdec3b1c`。影像層級表拿來切分，原始 `labels` 仍保留每個框。 |
| 8 | 清理 `OUT` 裡上次產生的資料，建立 `images/train`、`images/val` 與對應 `labels`。`boxes_by_pid` 保留每張圖所有人工框。`process(row)` 讀 DICOM 像素、縮放、存 PNG，將框轉成 `0 cx cy w h`，無框則寫空文字檔。Thread pool 併行轉檔，最後核對張數。 | 這格執行時會刪掉既有 `OUT`，先在 Kaggle 確認指向本次衍生資料目錄。標籤的 `0` 是唯一物件類別 opacity，無框影像用空檔。 |
| 10 | `data.yaml` 告訴 Ultralytics 資料位置和類別名稱。載入初始模型，嘗試移除 Ray Tune 回呼，呼叫 `model.train(...)` 並把訓練器挑出的權重路徑存為 `best`。 | `best.pt` 後面還要拿去算 RSNA AP。訓練器挑權重的依據與競賽掃描分數分開。實際 Mosaic 啟停、optimizer、LR 以執行紀錄核對。 |
| 12 | `YOLO(best)` 批次驗證推論。先用 conf 0.01、NMS IoU 0.45 留候選框，再把 PNG 尺度 `xyxy` 乘 `1024 / IMG_SIZE` 轉回原圖尺度 `xywh`。每張圖候選依信心排序，做第二層 confidence 篩選和選用的 shrink，最後將 `gt`、`pred` 餵給共用評分。 | `raw_pred` 已經過推論時的 NMS。從這份候選可重掃較高 conf 或框縮放，對照不同 NMS 要重新推論。 |
| 14 | 對三個 shrink 值各跑一次 confidence grid，收集 `(conf, AP)`，印固定門檻分數、掃描最高、最佳設定、最高信心和 checksum。 | 固定 AP 是公平對照用。最佳 AP 取自同一驗證集上的探索，仍需要留意驗證集調參。 |
| 16 | 把 Cell 14 算完的 `curves` 畫成 confidence 對 RSNA AP 的三條線，標出最高信心參考線。 | 這格消費已算好的數字。改折線顏色或圖名不會改分數。 |
| 18 | 取範例影像、讀人工框和候選框、用展示門檻篩選、畫疊框，另查投影片用的 CSV 範例列。 | 圖片是逐圖質性案例。相同影像出兩個紅框時，用框匹配才能判斷多出的框是否為 FP。 |

### 跟著變數走一次

人工框 `(264, 152, 213, 379)` 是原圖的左上角、寬和高。Cell 8 算中心點 `(370.5, 341.5)`，四個量除以 1024 得到 YOLO 標籤 `0 0.361816 0.333496 0.208008 0.370117`。若 512 影像上的預測 `xyxy` 為 `[132, 76, 238.5, 265.5]`，Cell 12 乘 2 後再做右下減左上，就回到原圖 `[264, 152, 213, 379]`。座標必須在同一尺度才能算 IoU。

## 2. `round0_kaggle_export_val_predictions.ipynb`｜A 組只推論

- **Cell 2、4**。找 `A_round0_best.pt`。空的字串觸發路徑搜尋，程式要求唯一候選且檔案存在，再準備套件和共用評分。這份的目標是載入指定權重。
- **Cell 6、8、10**。重建 Round 0 切分，保留同一批驗證 ID，只轉驗證影像。Cell 10 把現成路徑交給後面的 `YOLO(best)`，只做推論。
- **Cell 12**。批次推論，還原 1024 尺度並排序，算固定 conf AP，把每張圖的 `patientId`、`gt_xywh`、`pred_xywh`、`scores` 寫成 `round0_val_predictions.jsonl`。逐圖檔應含陰性和沒出框的影像，才能保留完整的分母。
- **練習**。比較同一份逐圖候選在 conf 0.35 與 0.10 的保留框數。在這份實際匯出中最高信心約 0.2328，所以 0.35 留 0 框，0.10 留 329 框、AP 0.1585。P14 的 0.1592 是施柏丞另一個同權重除錯紀錄。

## 3. `round1_kaggle_full_train_fixed_val.ipynb`｜B 組擴大訓練

- **Cell 2、4**。保留 `SUBSET_PATIENTS=8000`、seed 42；模型為 YOLOv8n、512、10 epochs、batch 16。安裝與共用評分同基準。
- **Cell 6**。先 `all_images = per_image.copy()`，照 Round 0 抽 8,000 並取出 1,600 張驗證 ID。再把 `per_image` 指回 `all_images`，用 `~per_image.patientId.isin(val_set)` 選出 25,084 張訓練 ID。接著檢查總數、兩邊互斥與 checksum。
- **Cell 8、10、12、14、16、18**。沿用第 1 本的資料產生、訓練、驗證推論、掃參、繪圖和範例疊框。驗證集維持固定，訓練集擴大。
- **Cell 19**。將 1,600 張的低門檻候選框匯出為 `full_train_val_predictions.jsonl`。這使同組能只靠匯出結果重新計算 A／B、影像混淆矩陣和 confidence 取捨。
- **練習**。解釋為什麼設定 8,000，輸出印 26,684。前者讓程式找回舊的驗證 ID，後者是這輪 train 加 val。若改用全資料直接做 80／20，原本的驗證對照基準就會改變。

## 4. `E1_古晏慈_yolov8s_全量固定驗證_ep10.ipynb`｜全量模型大小

- **Cell 2**。`MODEL_NAME="yolov8s.pt"`，其餘主要設定是 512、10 epochs、batch 16、seed 42。依實際程式，`SUBSET_PATIENTS=8000`。
- **Cell 4、6、8、10**。沿用 B 組的共用評分、固定驗證切分、資料前處理、訓練。第 6 格應核對 25,084／1,600 和 checksum。
- **Cell 12、14、16、18、19**。算固定 AP、掃描最高、畫曲線、畫範例和輸出 JSONL。該 Notebook 和 B 組模板會使用同名的 `full_train_val_predictions.jsonl`，收件時檔名要附模型或跑次。
- **讀結果**。此 s 跑次固定 AP 0.2065，掃描最高 0.2201。P21 的 n／s／m 30 輪是 6,400 張訓練的另一批回報。這本對應全量 s 的 10 輪設定。

## 5. `E2_施柏丞_yolov8n_640_mosaic0_ep10.ipynb`｜全量 640

- **Cell 2**。`IMG_SIZE=640`、`MOSAIC=0.0`，YOLOv8n、10 epochs、batch 16、seed 42。
- **Cell 4、6、8、10**。和 B 組同樣準備套件、對齊切分、生成標註、訓練。Cell 8 的 PNG 實際變成 640×640，YOLO 的標準化標註仍表示原圖相對位置。
- **Cell 12、14、16、18、19**。以 640 設定推論、掃描及匯出。還原比例是 `1024 / 640 = 1.6`。其餘讀法同第 3 本。
- **讀結果**。P23 對照組為 512 且也設 Mosaic 0.0。640 固定 AP 0.2132，掃描最高 0.2145。這個對照回答固定 Mosaic 下尺寸改變的觀察結果。

## 6. `E4_楊鑫_yolov8n_CLAHE_ep10.ipynb`｜局部對比與錯誤案例

- **Cell 2、4、6**。設定 YOLOv8n、512、10 輪、batch 16、seed 42。切回原 6,400／1,600，準備共用評分。
- **Cell 8**。在 `process(row)` 裡，縮圖後、存 PNG 前套用 CLAHE，`clipLimit=2.0`、`tileGridSize=(8, 8)`。train 和 val 走相同處理。框座標的轉換維持原流程。
- **Cell 10、12、14、16、18**。訓練、推論、評分、畫掃描與疊框範例。讀楊鑫自己的固定 AP 0.1722 → 0.1705 與掃描最高 0.1902 → 0.1816。
- **Cell 19**。讀一張有標註的影像，用相同灰階顯示範圍畫 CLAHE 前後對照，方便比較影像變化。
- **Cell 20**。把權重、訓練設定、訓練曲線紀錄和驗證逐圖預測匯出，再壓縮。若下載的 ZIP 很小，先檢查裡面是否真的有檔案，再核對該格是否執行成功。
- **Cell 21**。以已從 B 組挑出的三個案例和其框座標讀原圖、疊框並打包。這格示範的是錯誤案例的呈現流程。P30 的三張圖是 B 組案例，CLAHE 訓練結果在 P8。

## 7. `lin_minghe_threshold_sweep.ipynb`｜後處理實驗

| Cell | 讀法 |
|---:|---|
| 2–6 | 設定、安裝、固定驗證集、轉檔和訓練／載入權重。原版本的 `WEIGHTS_PATH=None` 走訓練分支。 |
| 7 | `predict_val(model_obj, nms_iou=0.45)` 把 NMS IoU 變為參數，產出按信心排序的 1024 尺度候選框，再算基準分數。 |
| 8 | 對不同 confidence 和 shrink 組合掃描。固定候選框後重評，找同一驗證集上的峰值。 |
| 9 | 外層迴圈換 NMS IoU，對每種 NMS **重新推論**，內層再掃 confidence。讀「固定 conf」和「每個 NMS 各自最佳」兩欄時要先確認比較條件。 |
| 10 | 比較影像判定與 IoU 匹配後的框級錯誤。先追 `patientId` 是否有人工框與保留框，再追框配對。 |
| 11 | Bootstrap 在既有驗證樣本上有放回重抽，觀察分數和候選參數的變化。它會重用本次驗證資料，不能替代新資料複驗。 |
| 12 | `apply_extra_filter` 對候選框試每張最多保留幾框、最小面積等額外限制，再重算分數。它改的是後處理。 |
| 13 | 整理回報行及 JSON／文字摘要。回報時連同權重、checksum、門檻與結果來源一起看。 |

**練習**。P24 只改 NMS，因此「少 70 個框級誤框」可以用同門檻對照說明。P25 同時改 conf 與 NMS，「多 32 張陰性誤出框」是兩套設定的差異。

## 8. `threshold_sweep_with_B_weight.ipynb`｜B 權重的 NMS 複驗

- **Cell 2–6**。從指定的 Kaggle Input 載入 `B_full_train_best.pt`。第 4 格重建共同驗證 ID，這批的權重是從 B 的擴大資料訓練取得。第 5 格準備推論資料，第 6 格走現成權重分支。
- **Cell 7–13**。大致沿用前一本的基準推論、掃描、診斷、bootstrap、額外過濾和匯出。先用 `WEIGHTS_PATH` 查實際來源，基準模板的文字只能當歷史註解參考。
- **Cell 14**。鎖定 conf 0.08、shrink 1.0、同一權重與驗證集，針對 NMS 0.45 和 0.30 各自取得推論結果，再算影像 TP／FP、框級命中／誤框與 RSNA AP。P31 的 0.2184 → 0.2296 對應這個固定點。
- **練習**。為何總框少 55、誤框少 50？因為 55 個減少的框裡，50 個屬於框級 FP 淨減量，5 個屬於框級命中淨減量。影像有沒有留下至少一框是另外一個統計。

## 9. `submission_kaggle.ipynb`｜從模型到 Kaggle CSV

- **Cell 2、4、6、8、10**。設定權重、推論門檻和 NMS，重建驗證切分與資料。權重路徑留 `None` 走訓練，填可用權重走直接載入。準備提交前先核對這份設定是否就是目標跑次。
- **Cell 12**。用同一推論函式取得驗證候選框，在既定 NMS 下掃 confidence 和 shrink，挑出 `BEST_CONF`、`BEST_SHRINK`。這是通用範本的選參方式。
- **Cell 14**。從 sample submission 取測試 ID 及排序，把測試 DICOM 轉成 PNG。
- **Cell 16**。做測試推論、套上選定設定、把框還原成原圖尺度，再用 `boxes_to_prediction_string` 組出每張圖的一列。無保留框時 PredictionString 是空字串。
- **Cell 18**。檢查列數和 ID 是否吻合、每個預測框是否按照五個值一組、數值與框是否合法。輸出 CSV 與 Kaggle 提交記錄要配對保存。
- **練習**。輸入 `boxes=[[264,152,213,379]], scores=[0.18]`，共用工具會輸出 `0.1800 264.0 152.0 213.0 379.0`。P32 記錄的第二次提交參數是 conf 0.08、NMS 0.30、shrink 1.0，通用範本的預設 `NMS_IOU=0.45` 仍應在使用時核對。

## 九本共用的 Python 程式

| 程式 | 先看哪個責任 |
|---|---|
| [metric.py](../src/metric.py) | `iou` 算交集除聯集。`map_iou` 逐 IoU 門檻匹配，同一預測框最多被配對一次。雙空回傳 `None`，只有一邊空回 0。`mean_average_precision` 對計入的影像平均。`sweep_confidence` 反覆篩候選並計分。`shrink_box` 固定框中心縮放。`boxes_to_prediction_string` 和解析函式處理 CSV 格式。 |
| [prepare_data.py](../src/prepare_data.py)、[val_checksum.py](../src/val_checksum.py) | 先找腳本入口，跟著影像及標註怎麼讀、怎麼切分、怎麼輸出。Notebook 內也有相應流程，讀到相似片段可比較切分是否採 B 組固定驗證策略。 |
| [eda.py](../src/eda.py) | 追標註如何聚合、類別和框大小如何統計、分布圖與範例圖如何輸出。對應投影片 P7 與附錄 EDA。 |
| [collect_reports.py](../src/collect_reports.py) | 負責回報整理。可對照 Notebook 印出的回報行，辨識固定門檻 AP、掃描最高、最高信心和驗證 checksum。 |
| [config.py](../src/config.py)、[check_env.py](../src/check_env.py)、[download_data.py](../src/download_data.py) | 分別看共用參數、環境檢查、資料下載入口。它們支援工作流程，模型的訓練入口在各 Notebook 的 `model.train`。 |

## 實際逐圖資料重算

用本機三份已存在的 JSONL，逐張核對人工框與驗證 ID 一致，然後直接用共用 `metric.py` 重算。以下列數據來自匯出候選框的計分，不涉及重新訓練。

| 資料 | conf | NMS IoU | 保留框 | 計分／略過張數 | RSNA AP |
|---|---:|---:|---:|---:|---:|
| A | 0.35 | 0.45 | 0 | 360／1,240 | 0.0000 |
| A | 0.10 | 0.45 | 329 | 425／1,175 | 0.1585 |
| B | 0.10 | 0.45 | 391 | 426／1,174 | 0.1995 |
| B | 0.08 | 0.45 | 490 | 449／1,151 | 0.2184 |
| B | 0.08 | 0.30 | 435 | 449／1,151 | 0.2296 |

讀表時先問每一對數字固定了什麼。A 0.35／0.10 只換 confidence，A／B 0.10 比擴大訓練資料，B 0.10／0.08 看 confidence 取捨，最後兩列只比較 NMS。能用這張表說明四種比較，就能把 P14、P27、P29 和 P31 接成一個完整口頭報告。
