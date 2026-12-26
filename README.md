# K 線型態與三日漲跌預測

[下載 Word 書面報告](<deliverables/K線型態與三日漲跌預測_期末報告.docx>) · [實作規劃與接手紀錄](實作規劃.md) · [實驗產物](results/runs/2026-12-24-v1/)

本專題使用十檔台股日行情，預測同一檔股票第三個交易日收盤時屬於大漲、盤整或大跌。三法使用相同的 2,187 筆分類測試樣本，訊號日期為 2026-01-02 至 2026-12-21。回測模擬至 2026-12-24。

| 方法 | Accuracy | Macro-F1 | 完成交易 | 扣成本累積報酬 | 最大回撤 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 相似度基準法 | 75.31% | 0.299 | 33 | −1.54% | 3.17% |
| A 關聯規則（FP-Growth） | 76.68% | 0.289 | 0 | 0.00% | 0.00% |
| D 異常偵測（LOF＋邏輯斯迴歸） | 62.28% | 0.422 | 246 | −16.51% | 24.13% |

D 辨識大漲與大跌的 F1 最高，但依本次做多規則回測，扣成本後的報酬最低。A 對共同測試樣本全數預測為盤整，回測期間也未發出大漲訊號。

## 從乾淨 checkout 執行

需要 Python 3.12、pip，以及執行行情抓取時可連線到 Yahoo Finance 和 TWSE。預設種子為 42。起訖日、股票、成本及選參網格位於 `config/experiment.toml`。從 repo 根目錄執行以下指令。Windows 請使用 `.venv\Scripts\activate`。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m unittest discover -v
python -m src.download
python -m src.run --output results/runs/reproduction
python -m src.report --run results/runs/reproduction --output /tmp/taiwan_stock_report.docx
python -m src.verify --run results/runs/reproduction --report /tmp/taiwan_stock_report.docx
```

抓取只在重建資料快照時需要網路。若已持有本次快照，可跳過下載，將完整的行情 CSV、日曆和 `manifest.csv` 放入 `data/raw/`，或用 `--raw` 指定其他資料夾。重抓前先備份現有原檔。程式會核對每個資料檔的 SHA-256 以及查詢範圍。資料商可能修訂歷史資料，`data/manifest.csv` 保存本次正式執行的來源、原檔校驗、期間與筆數。完整依賴與字型不同時，Word 的呈現可能略有差異。報告文字使用新細明體（PMingLiU）。請用已安裝新細明體的 Word 開啟以取得指定版面。

如果沿用本次正式快照，可驗證計算結果與正式執行一致。

```bash
python -m src.verify --run results/runs/reproduction --against results/runs/2026-12-24-v1
```

## 結果檔案

| 位置 | 用途 |
| --- | --- |
| `deliverables/K線型態與三日漲跌預測_期末報告.docx` | 可編輯的書面報告，含三張混淆矩陣與回測圖 |
| `results/runs/2026-12-24-v1/*_confusion.csv`、`*_class_metrics.csv` | 每種方法的混淆矩陣與各類 Precision、Recall、F1 |
| 同目錄的 `classification_comparison.csv`、`test_predictions.csv` | 三法比較以及以股票和日期對齊的預測與真實類別 |
| 同目錄的 `*_validation.csv`、`fixed_settings.json`、`*_prediction_detail.csv` | 驗證期候選結果、固定參數和測試判斷依據 |
| 同目錄的 `association_rules.csv`、`association_rule_examples.csv` | 規則庫、代表規則的訓練與測試統計 |
| 同目錄的 `backtest_comparison.csv`、`*_trade_events.csv`、`*_nav.csv` | 模擬結果、逐日交易事件與淨值 |
| `data/raw/`、`data/processed/`、各次執行的 `private/` | 本地抓取的原始行情、逐筆特徵與報酬、含成交價的交易明細 |

公開 repo 保存程式、查詢資訊、日曆及分析結果。Yahoo 原始行情和可直接還原價格的明細留在本地快照，重跑時由同一來源取得。公司行動和交易日缺漏按實際日期定位，三日標籤與交易執行是獨立流程。截至 t 可產生的 2,258 筆訊號用於共同回測。績效評估以 2,187 筆事後標籤有效的共同樣本為準。Yahoo 的未按股利調整 OHLC 仍可包含拆股換算。本次測試窗沒有拆股。日後擴充資料期間遇到拆股時，需先驗證成交價格與股數的口徑，回測才會繼續。

## 資料來源

- 課程的個人期末專題說明書與課程簡報置於 repo 根目錄。
- [Yahoo Finance](https://finance.yahoo.com/) 歷史日行情與公司行動，透過 [yfinance](https://ranaroussi.github.io/yfinance/) 擷取。
- [臺灣證券交易所市場成交資訊](https://www.twse.com.tw/zh/trading/historical/fmtqik.html) 的實際市場交易日。
