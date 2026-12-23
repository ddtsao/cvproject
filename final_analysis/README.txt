CSE327 Group 2 | 逐張比較和視覺分析

解壓縮後用瀏覽器開啟 index.html。圖庫可展開，點圖片查看原始大小。
summary.csv 包含兩種指標的各自統計，both_win 是兩項同升的張數。
paired.csv 包含每張圖兩種方法的分數和差值。regions.csv 為局部 PSNR、座標及 D 權重。
audit.csv 是重新計分與 log 核對後的平均值。alpha.csv 為從 checkpoint 讀取的 sigmoid 係數。

重建方式
保留 final_analysis/scripts 目錄結構。若從壓縮檔還原，請解壓至原專案的 final_analysis 資料夾。
在原專案根目錄使用原本 CUDA 虛擬環境依序執行
python final_analysis/scripts/finish_analysis.py scan
python final_analysis/scripts/replay_analysis.py C E
python final_analysis/scripts/compare_analysis.py
python final_analysis/scripts/analysis_figures.py
python final_analysis/scripts/analysis_report.py
python final_analysis/scripts/package_analysis.py

需要原專案程式、測試 YAML、資料集、experiments_logs/test、results 及 experiments 的 D/E 和 Synthetic C 權重。
Synthetic E 使用 experiments/LOLv2_synthetic_E_ft_archived_261128-225422/models/500_G.pth。
圖中文字使用 Windows Arial。輸出寫入 final_analysis。根目錄的 JSON 是現存圖片重算的暫存值，
Synthetic C/E 僅使用 _replay.json。簡報引用請使用 CSV 和 PNG。壓縮包不含模型、原始資料或重跑快取。
analysis_text.html 是針對這次實驗撰寫的解讀，若替換實驗須重新審核文字。
