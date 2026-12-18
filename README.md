# blur-face — AI 人臉自動打碼工具

自動偵測照片、影片中的人臉並打上馬賽克或高斯模糊。**全程在本機離線處理**，檔案不會上傳到任何地方，也不消耗任何 AI token。

> **English summary.** BlurFace is a desktop app and command-line tool (Windows, macOS) that detects faces and heads in photos and videos and covers them with a mosaic or Gaussian blur. All processing runs offline on the local machine: media files are never uploaded. The rest of this README is in Traditional Chinese. See [License](#授權-license), [Code signing policy](#code-signing-policy) and [Privacy policy](#privacy-policy) at the end.

人臉偵測預設使用 **SCRFD-10G**（InsightFace，WIDER FACE hard 集約 83% AP），對**側臉、小臉、遮擋臉**都有高召回率；另內建輕量的 YuNet 可選。

進階遮蔽能力：

- **頭部偵測**（`--head` / GUI 勾選）：加掛 CrowdHuman YOLOv5m 頭部模型，**背對鏡頭、極端角度的人也會被遮蔽**（從「遮臉」升級為「遮頭」）。門檻 `--head-conf` 與人臉獨立，室內門把、燈罩、椅背被誤當成頭時調高到 0.6。**縮小重掃**：整幀沒有達門檻的頭框、且追蹤開著時，會把畫面縮到 1/3 置中再掃一次——特寫時整顆頭佔滿大半個 640 畫布已超出 CrowdHuman 見過的尺度（低頭只剩頭頂的畫面實測原尺度 0.1-0.2 分、縮小後 0.24-0.52），重掃結果只當弱框用來延續軌跡、不開新框
- **影片追蹤補洞**（預設開啟，`--no-track` 停用）：邊偵測邊把同一個人串成時間軸軌跡，短暫漏偵測的幀用前後幀線性內插補齊，並向軌跡前後延伸，消除馬賽克閃爍與漏幀；線上演算法只需暫存二十幾幀，影片只解碼一遍。**只出現一幀的框視為誤判不輸出**（`--min-hits`，預設 2），避免單幀誤判被延伸成 13 幀的馬賽克塊。**弱框延續**（`--track-conf`，預設 0.15）：各模型把分數在此之上、未達正式門檻的框也交給追蹤器，只用來接續既有軌跡（先用達門檻框配對，沒配到的軌跡再用弱框接）、不能開新軌跡也不計入 min-hits——頭低到只剩頭頂、轉到極端角度時模型分數會掉到 0.2-0.3 而斷軌，有前後幀高分軌跡作保就能接住，弱框單獨出現時不產生任何打碼。**框平滑**（`--smooth`，預設 ±6 幀）：輸出框取同一軌跡前後幀偵測框「位移補償後」的聯集（先算每幀平滑中心，把窗內各框平移對齊再取聯集），再加一層逐邊死區（向外只擴到剛好蓋住當幀偵測框、向內只縮到離平滑框 5% 以內）。偵測框每幀 1-2% 的抖動、臉框／頭框某些幀只剩其一，都不再讓打碼區域忽大忽小；頭靜止時區域完全不動，移動時不拖影。**馬賽克格子對齊畫面絕對座標**：格子邊長取「短邊 ÷ 格數」不大於它的 2 的冪，格線落在畫面固定位置上，框挪動一兩個像素只影響邊緣格，中間的格子顏色與位置不變（v1.3.3 以前格線以框左上角為基準，框差 1px 整片格子就重新切分而閃動）
- **多尺度偵測**（預設開啟，`--no-multiscale` 停用）：det-size 高於 640 時自動多跑一道 640 掃描取聯集。SCRFD 的訓練畫布是 640，特寫大臉在高解析度掃描下會超出模型見過的尺度而漏掉，640 那道把它補回來；GPU 每幀只多約 14 ms
- **旋轉補救**（預設關閉，`--rescue` / GUI 勾選啟用）：整幀沒抓到臉時，把畫面轉 90 / 270 度再用**臉部模型**重跑（不含頭部模型——它對旋轉畫面上的圓弧皮膚、關節、物體易誤判，且頭部偵測本就耐旋轉），救回橫躺、大角度歪斜的臉（躺姿影片、手機橫著拍），誤框率為 SCRFD 本身的水準；命中過的方向會優先嘗試、一中就停，連續橫躺片段每幀只多一次偵測；兩個方向都落空時進入冷卻（每 3 個觸發幀試 1 次，追蹤補洞蓋住空隙），空景長片段的補救成本降到 1/3。（v1.2.7 以前為「特寫／旋轉補救」，用低門檻 YuNet 掃縮小畫布，可救特寫大臉但誤框偏多，已改版）
- **GPU 加速**（預設自動，`--device` 控制）：偵測在 macOS 走 CoreML、Windows 走 DirectML（NVIDIA / AMD / Intel 內顯皆可，不需裝 CUDA），M4 實測偵測快 4 倍、整體快 3.4 倍，結果與 CPU 完全相同；沒有可用 GPU 自動退回 CPU。Windows 上同時有獨顯、內顯與虛擬顯示卡（Virtual Desktop）時，DirectML 預設的 device 0 是「主螢幕接的那張」，不一定是最快的；本工具會列舉 DXGI 顯示卡、挑專用顯示記憶體最大的硬體卡並在紀錄列出（`DirectML 顯示卡：[0] … [1] …（選用）`）
- **硬體編碼**（預設自動，`--encoder` 控制）：影片畫面直接串流進 ffmpeg 一次完成編碼與音軌合併，不再經過中間檔重複壓縮；可用時改用 VideoToolbox / NVENC / QSV / AMF 硬體編碼器
- **管線並行與硬體解碼**：解碼、AI 偵測、打碼＋編碼分屬三個執行緒重疊執行（原本串行時各階段互等，CPU/GPU 都吃不滿）；多個偵測模型全走 CPU 時以執行緒池同時送算（DirectML 跨執行緒並行送算會在原生層卡死，GPU 模式一律串行）；影片解碼優先使用 FFmpeg 硬體加速（NVDEC / D3D11 / QSV，不支援自動退回軟解）。多偵測器聯集時原始幀只縮圖一次共用
- **重疊框自動合併**：臉框＋頭框、追蹤軌跡交接產生的高度重疊框，以「交集佔較小框面積 > 50%」的包含關係合併成外接矩形（多模型聯集與打碼前都用同一套規則），不再出現馬賽克格子錯開的接縫。v1.3.1 以前聯集用 IoU 0.5 的 NMS 去重，臉框與頭框的 IoU 恰好常在 0.5 上下徘徊，逐幀在「只剩臉框」與「合併大框」間跳動，這是開頭部偵測後頭一動打碼區域忽大忽小的根因；遮蔽範圍（偵測框外擴比例）可在 GUI 滑桿或 `--pad` 調整
- **輸出與執行可靠性**（v1.3.3）：輸出先寫到 `x_blurred.part.mp4` 暫存名、完成才改名，中途閃退不會留下看起來完整的半成品；影片輸出逐級回退「硬體編碼器 → libx264 → OpenCV（無音軌）」，硬體編碼器失敗過一次本次執行後續影片直接用軟體編碼；硬體解碼在中途無聲停止（幀數明顯少於容器宣告）時自動改軟體解碼整支重跑，軟解仍提前結束會在紀錄標出；來源時間戳與固定幀率相差超過 0.5 秒（可變幀率影片）會警告音畫可能漂移；來源音軌已是 AAC 時直接複製不重壓；不同資料夾的同名檔輸出到同一資料夾會自動加 `_2`、`_3` 序號；ffmpeg 收尾（faststart 重寫檔案）期間可取消、超過 10 分鐘強制結束；偵測器在某個檔案上出錯（GPU 裝置遺失等）時，GUI 會在下一個檔案前重建偵測器、本輪結束不沿用；iPhone 的 HEIC/HEIF 與 AVIF 照片交給內建 ffmpeg 解碼（輸出存 .jpg）；照片路徑含中文也能讀寫；`blurface.log` 超過 5MB 自動輪替

提供三種使用方式：**桌面 App（GUI）**、**命令列（CLI）**、Python 模組。

## 桌面 App

```bash
# 開發模式直接執行
.venv/bin/python gui.py
```

拖放檔案或資料夾 → 調整設定 → 開始處理。支援批次、即時進度、中途取消。「GPU 加速偵測」與「硬體編碼影片」預設開啟，開始處理後狀態列會顯示實際使用的裝置與編碼器。

下方「處理紀錄」面板會記錄執行環境（onnxruntime provider、顯示卡型號與驅動）、每輪的完整設定（打碼方式與強度、偵測器、門檻、裝置、編碼）、每個模型實際落在 GPU 或 CPU 與失敗原因、每支影片開始處理時的解析度 / fps / 幀數、每個檔案完整的階段忙碌佔比（解碼 / 偵測 / 追蹤 / 打碼 / 轉bytes / 送編碼 / 收尾；管線並行執行，各階段獨立計時、總和可超過 100%，最高者即瓶頸，**中途取消也會列出**）。處理影片時每隔約 15 秒回報一次即時進度、fps、當前瓶頸階段（由管線佇列狀態判斷）、遮蔽框數與最大框尺寸、累計階段佔比與記憶體用量；**若長時間沒有進展，會標出「已 N 秒沒有進展，可能卡在【某階段】」與佇列狀態，一眼看出是解碼、偵測還是編碼卡住。處理變慢或懷疑沒用到 GPU 時，按「複製紀錄」貼出來就能判斷。** 處理紀錄同步寫入 `%LOCALAPPDATA%\BlurFace\blurface.log`（macOS 為家目錄下 `BlurFace/`）；若程式閃退（原生層崩潰），各執行緒的堆疊會留在同目錄的 `crash.log`，回報問題時請附上這兩個檔案。 在虛擬桌面 / 串流環境（如 Virtual Desktop）中，OpenCV 的 OpenCL 會被導向虛擬顯示卡而讓影像運算極慢，本工具已一律停用（環境列顯示「OpenCL 關」）。 偵測設定沒變時會沿用同一個偵測器，不會每輪重建 GPU session。

### 打包成應用程式

PyInstaller 無法跨平台編譯，macOS 版要在 Mac 上建、Windows 版要在 Windows 上建：

```bash
# 本機打包（在 macOS 上產出 dist/BlurFace.app；Windows 上把 : 換成 ; 產出 dist/BlurFace/BlurFace.exe）
.venv/bin/pip install pyinstaller
.venv/bin/pyinstaller --noconfirm --windowed --name BlurFace \
  --icon assets/icon.icns --add-data "models:models" gui.py
```

或推上 GitHub 用附的 CI 自動建雙平台：`.github/workflows/build.yml` 會在打 `v*` tag（或手動觸發 workflow_dispatch）時同時產出 `BlurFace-macos.zip` 和 `BlurFace-windows.zip`（在 Actions 的 artifacts 下載）。

打包版啟動後會在背景向 GitHub 查一次最新 Release（匿名 API，不送任何個人資料），有新版就在視窗頂端顯示提示列，可一鍵前往下載或「略過此版本」。離線或逾時會靜默略過。本機從原始碼執行時版本為 `dev`，不會檢查；打包版也可用 `--no-update-check` 參數或環境變數 `BLURFACE_NO_UPDATE_CHECK=1` 關閉。版本號由 CI 從 tag 寫進 `_version.py`，發版流程仍只需推 `v*` tag。

目前的發行檔尚未簽章（簽章申請進度見文末 [Code signing policy](#code-signing-policy)），開啟時的注意事項：

- **macOS**：第一次開啟要對 app 右鍵 →「打開」，或執行 `xattr -cr BlurFace.app` 解除隔離
- **Windows（SmartScreen）**：出現藍色的「Windows 已保護您的電腦」時，點「其他資訊」→「仍要執行」
- **Windows 11（智慧型應用程式控制）**：若出現「智慧型應用程式控制已封鎖可能不安全的應用程式」，代表那台電腦開著 Smart App Control，未簽章的程式會被直接擋下、沒有「仍要執行」可選，Windows 也不提供單一程式的例外。在簽章版推出前，只能到「Windows 安全性 → 應用程式與瀏覽器控制 → 智慧型應用程式控制設定」把它關閉才能執行；關閉會降低整台電腦的防護，請自行評估

## 環境需求（開發模式）

- Python 3.10+（已在 3.14 測試）
- ffmpeg 不用另外裝（內建 imageio-ffmpeg 靜態版；系統有裝會優先用系統版）
- GPU 加速不用另外裝：macOS 用系統內建 CoreML；Windows 由 `requirements.txt` 依平台自動改裝 `onnxruntime-directml`，任何支援 DirectX 12 的顯示卡（含內顯）都能用

## 安裝

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.lock   # 鎖定版本（與 CI 打包一致）；requirements.txt 是寬鬆範圍
```

跑測試（stub 偵測器＋合成影片走完整管線、追蹤器、失敗回退，加一個 CPU 真實模型冒煙；CI 打包前也會跑）：

```bash
.venv/bin/pip install pytest
.venv/bin/python -m pytest -q tests
```

模型檔已放在 `models/`。若需要重新下載：

```bash
# SCRFD-10G（預設，高準確度）
curl -L -o models/det_10g.onnx \
  "https://huggingface.co/deepghs/insightface/resolve/main/buffalo_l/det_10g.onnx"

# YuNet（輕量備用）
curl -L -o models/face_detection_yunet_2023mar.onnx \
  "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx"
```

`models/crowdhuman_yolov5m.onnx`（頭部偵測）沒有現成下載點：它是從
[MK-CUPIST/crowdhuman_yolov5m](https://huggingface.co/MK-CUPIST/crowdhuman_yolov5m) 的 `.pt`
用 yolov5 v5.0 的 `models/export.py --grid` 轉出的（本 repo 已內含轉好的檔案）。

## 使用方式

```bash
# 照片（預設馬賽克，輸出到 photo_blurred.jpg）
.venv/bin/python blur_faces.py photo.jpg

# 影片（自動保留音軌，輸出 H.264 mp4）
.venv/bin/python blur_faces.py video.mp4

# 整個資料夾批次處理（輸出到 <資料夾>/blurred/）
.venv/bin/python blur_faces.py ~/Pictures/trip/

# 高斯模糊 + 橢圓遮罩，強度 8
.venv/bin/python blur_faces.py photo.jpg --mode blur --ellipse --strength 8

# 極端場景追求最高召回：雙偵測器聯集 + 頭部偵測 + 低門檻 + 高偵測解析度
.venv/bin/python blur_faces.py photo.jpg --detector both --head --conf 0.3 --det-size 1920

# 強制只用 CPU 偵測、libx264 軟體編碼（例如要排除 GPU 因素，或追求最高畫質）
.venv/bin/python blur_faces.py video.mp4 --device cpu --encoder software
```

## 參數

| 參數 | 預設 | 說明 |
|---|---|---|
| `-o, --output` | 原檔旁加 `_blurred` | 輸出檔案或資料夾 |
| `--mode` | `mosaic` | `mosaic` 馬賽克 / `blur` 高斯模糊 |
| `--strength` | `5` | 打碼強度 1–10，越大越模糊 |
| `--detector` | `scrfd` | `scrfd` 高準確度 / `yunet` 輕量快速 / `both` 聯集（最高召回） |
| `--det-size` | `1280` | SCRFD 偵測解析度；小臉多可調到 1920，追求速度用 640 |
| `--conf` | `0.4` | 偵測信心門檻；漏抓調低（如 0.3）、誤抓調高 |
| `--pad` | `0.15` | 偵測框向外擴張比例（GUI 對應「遮蔽範圍」滑桿 0–50%） |
| `--head` | 關 | 加上頭部偵測（含背對鏡頭），遮蔽範圍從臉擴大到整顆頭 |
| `--head-conf` | `0.5` | 頭部偵測門檻，與 `--conf` 獨立；室內圓弧物體被誤當成頭時調到 0.6 |
| `--no-track` | （追蹤預設開） | 停用影片追蹤補洞，改回逐幀即時處理 |
| `--min-hits` | `2` | 影片中一條軌跡至少要被偵測到幾幀才輸出；設 1 停用（保留單幀框） |
| `--track-conf` | `0.15` | 追蹤延續門檻：分數在此之上、未達 `--conf`/`--head-conf` 的弱框只用來延續既有軌跡，單獨不打碼；設成與 `--conf` 相同即停用 |
| `--smooth` | `6` | 追蹤框平滑：前後 N 幀偵測框位移補償後的聯集＋逐邊死區，消除偵測抖動與臉框／頭框交替造成的忽大忽小；0 停用 |
| `--no-multiscale` | （預設開） | 停用多尺度：預設 det-size 高於 640 時再加一道 640 掃描，補特寫大臉 |
| `--rescue` | 關 | 啟用旋轉補救：整幀沒抓到時把畫面轉 90/270 度用臉部模型（不含頭部）重跑，救橫躺、大角度歪斜的臉 |
| `--device` | `auto` | 偵測運算裝置：`auto` 有 GPU 就用、不行退回 CPU / `cpu` / `gpu`（不可用時報錯） |
| `--encoder` | `auto` | 影片編碼器：`auto` 有硬體編碼器就用、否則 libx264 / `software` 一律 libx264 / `hardware`（不可用時報錯） |
| `--keep` | `4` | 逐幀模式下偵測框延續幀數（追蹤模式不使用） |
| `--ellipse` | 關 | 橢圓形遮罩（預設矩形） |

## 準確度實測（29 人合照，M 系列 Mac）

| 情境 | YuNet | SCRFD（預設） |
|---|---|---|
| 原圖 3000px | 29/29 | 29/29 |
| 小臉（縮到 700px，臉約 25px） | 29/29 + 1 誤報 | 29/29 |
| 遮擋（下半臉全遮） | 28/29 | 29/29 |
| 旋轉 25 度 | 25/29 | 29/29 |
| 側臉（2 張真實側臉照） | — | 全中 |
| 背對鏡頭人群（GT 15+ 顆頭） | 2（純臉部） | **21**（開 `--head`） |

### 側臉與特寫實測

9 張 Wikimedia Commons 側臉照片、3 張使用者提供的極端特寫（臉比畫面大、橫躺 90 度、部分裁切、動態模糊）、6 張無人照片，以及把 3 張特寫合成的 90 幀影片：

| 設定 | 側臉 9 張 | 極端特寫 3 張 | 特寫影片 90 幀 | 無人照片誤報 |
|---|---|---|---|---|
| SCRFD 1280 + 頭部（v1.2.1 預設） | 5 | 0 | 0 | — |
| 加多尺度 | 8 | 0 | 0 | 不變 |
| 加多尺度 + 舊版特寫補救 | 8 | 3 | 90 | 補救 0 框 |

還漏的一張是第一人稱只看到耳朵與太陽眼鏡側面的極端照。中等尺寸的側臉 SCRFD 本來就抓得到（分數 0.5 到 0.8），漏的多是特寫大臉，這是尺度問題不是角度問題。

誤框方面，17 張無人照片在門檻 0.5 下 SCRFD 框出的 18 個「臉」有 16 個是牆上相框裡的真人臉，頭部模型框到的 4 個有 2 個是遠處登山客的頭；真正的誤框是教堂長椅的圓弧椅端（頭部 0.61 / 0.54）、一塊帆布與一片屋頂（SCRFD 0.51 / 0.52）。

> 註：上表的「特寫補救」是 v1.2.7 以前的舊實作（YuNet 低門檻掃縮小畫布）。它能救回特寫大臉，但在「有人但那一瞬間臉和頭都沒抓到」的幀約四成會把頭髮、衣服框成臉，且這類誤框跨幀穩定、能通過追蹤器的最少命中數過濾。現版 `--rescue` 改為旋轉重偵測（把畫面轉 90/270 度用主偵測器覆核），只針對橫躺／歪斜的臉，誤框率與一般偵測相同；特寫大臉場景不再由補救涵蓋。

### 速度（Apple M4）

單幀偵測（含前處理，1080p 輸入）：

| 模型 | CPU | GPU（CoreML） |
|---|---|---|
| SCRFD `--det-size 1280` | 234 ms | 60 ms |
| SCRFD `--det-size 640` | 64 ms | 14 ms |
| 頭部 YOLOv5m（`--head`） | 105 ms | 30 ms |
| YuNet | 18 ms | —（OpenCV DNN 只跑 CPU） |

12 秒 720p 影片端對端（`--head`，預設 1280）：

| 設定 | 耗時 |
|---|---|
| 舊版（CPU、影片解碼兩遍、mp4v + libx264 雙重編碼） | 128 s |
| `--device cpu --encoder software` | 126 s |
| `--device auto --encoder software` | 42 s |
| `--device auto --encoder auto`（預設） | 37 s |

四種設定的偵測次數與遮蔽次數完全相同。偵測仍是主要瓶頸，硬體編碼在 720p 差異不大，4K 才明顯。

## 注意事項

- 嚴重模糊、極小的臉仍可能漏偵測。機敏內容建議開啟 `--head`（連背對鏡頭的頭都遮），並用 `--detector both --conf 0.3` 拉滿召回率，**發布前抽查輸出結果**。
- 馬賽克 / 模糊在理論上有被還原的風險，對機敏內容可搭配較高 `--strength`。
- 硬體編碼器（預設 `auto`）速度快，但同檔案大小下畫質略低於 libx264，且各家畫質參數不完全對齊；對畫質有要求可用 `--encoder software`。

## 授權 License

本專案自己撰寫的程式碼以 [MIT License](LICENSE) 釋出。

`models/` 內的模型檔與發行包內含的第三方軟體**不在 MIT 授權範圍內**，各有自己的條款，完整清單見 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。其中要特別留意：

- `det_10g.onnx`（SCRFD，預設人臉偵測器）：InsightFace 註明預訓練模型**僅限非商業研究用途**
- `crowdhuman_yolov5m.onnx`（頭部偵測）：權重發布者**未聲明授權**，訓練資料集 CrowdHuman 限非商業研究與教育用途
- `face_detection_yunet_2023mar.onnx`（YuNet）：MIT。只用 `--detector yunet`、不開 `--head` 時，用到的模型全為開源授權

商業使用前請自行確認上述模型的條款。

The source code of this project is released under the [MIT License](LICENSE). The bundled model files and third-party software are **not** covered by it and keep their own terms. Two of the models are not open source. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Code signing policy

> **Status:** release binaries are **not code signed yet**. An application to the SignPath Foundation open source program is being prepared; the policy below describes how signing will work once it is approved and enabled. This note will be updated when the first signed release is published.

Free code signing provided by [SignPath.io](https://about.signpath.io/), certificate by [SignPath Foundation](https://signpath.org/).

- Only `BlurFace.exe` is submitted for signing. It is built from the source code in this repository by the GitHub Actions workflow [`.github/workflows/build.yml`](.github/workflows/build.yml) on GitHub-hosted runners, triggered by a `v*` tag.
- Third-party binaries bundled in the release package are never signed with this certificate. They are shipped exactly as published by their upstream projects (see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)).
- Every signing request is approved manually before a release is published.

Team roles:

- Committers and reviewers: [freewifi-TW](https://github.com/freewifi-TW)
- Approvers: [freewifi-TW](https://github.com/freewifi-TW)

Changes proposed by anyone else (pull requests) are reviewed by a committer before they are merged.

## Privacy policy

BlurFace processes photos and videos entirely on the local machine. Media files, detection results and logs are never uploaded anywhere. Logs are written only to the local folder `%LOCALAPPDATA%\BlurFace\` (macOS: `~/BlurFace/`).

The program makes exactly one network connection on its own:

- **Update check.** Packaged builds send one anonymous HTTPS `GET` request to the GitHub API (`https://api.github.com/repos/freewifi-TW/blur-face/releases/latest`) at startup, to see whether a newer release exists. The request carries no user data and no identifier; besides what any HTTPS request reveals to the server (your IP address), it sends only a `User-Agent: BlurFace/<version>` header. GitHub handles the request under the [GitHub Privacy Statement](https://docs.github.com/site-policy/privacy-policies/github-general-privacy-statement). To turn the check off, start the program with `--no-update-check` or set the environment variable `BLURFACE_NO_UPDATE_CHECK=1`. Builds run from source (version `dev`) never perform it.

Apart from this update check, this program will not transfer any information to other networked systems unless specifically requested by the user or the person installing or operating it (for example, clicking the download button in the update notice opens the release page in your browser).

Third-party components: the bundled ONNX Runtime library has built-in telemetry that Microsoft enables by default in its official builds. Starting with v1.3.6, BlurFace turns it off before the library is loaded (`ORT_DISABLE_TELEMETRY=1`, followed by `disable_telemetry_events()`). Versions up to v1.3.5 did not turn it off; see the [ONNX Runtime privacy notice](https://github.com/microsoft/onnxruntime/blob/main/docs/Privacy.md) for what those builds may collect.

隱私摘要：照片與影片全程只在本機處理，不會上傳。程式唯一會主動連網的是啟動時向 GitHub 查詢有無新版（匿名、不帶任何個人資料，可用 `--no-update-check` 或環境變數 `BLURFACE_NO_UPDATE_CHECK=1` 關閉）。v1.3.6 起另外關閉了內含 ONNX Runtime 函式庫的遙測功能。
