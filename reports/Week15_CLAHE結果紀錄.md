# Week 15 楊鑫 Round 1 CLAHE 結果

| 項目 | 回報 |
|---|---|
| 模型與訓練 | YOLOv8n、512×512、10 輪、batch 16、seed 42、Mosaic 參數 1.0 |
| 資料切分 | 6,400 train／1,600 val，checksum 2f22fdec3b1c |
| CLAHE | clipLimit=2.0，tileGridSize=(8,8)，訓練與驗證均套用 |
| 驗證後處理 | 固定 conf 0.10、NMS IoU 0.45、shrink 1.0 |
| 耗時 | 單張 Tesla T4，0.145 小時，約 8 分 42 秒 |

| RSNA AP | 楊鑫的 Round 0 | 加入 CLAHE | 差值 |
|---|---:|---:|---:|
| 固定 conf 0.10 | 0.1722 | 0.1705 | −0.0017 |
| 各自掃描最高 | 0.1902 | 0.1816 | −0.0086 |

CLAHE 跑次的掃描最佳設定為 conf 0.06、shrink 1.0，maxconf 0.214。依組員回報，除 CLAHE 外沿用 Round 0 設定。本次固定及掃描分數均下降。

已取得並核對實際執行的 `CLAHE Notebook`（程式繳交包內的檔名）。由第一個 Markdown 格起算，第 8 格的 process(row) 在 Resize 後、PNG 儲存前套用 CLAHE；第 12 格確認固定 AP，第 14 格是完整回報與掃描比較，第 19 格含前後對照程式。args.yaml、results.csv、best.pt 及本跑次逐圖 JSONL 尚未另外收到。B 組錯誤案例使用另一份權重與逐圖輸出。
