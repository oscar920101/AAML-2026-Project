# 助教在 Discord 的問答（2026-12-01 ～ 12-07）

課程 Discord 上關於實作限制的問答原文，按日期排列。規格邊緣的判斷以這裡的原話為準；
規則摘要在 [`../CLAUDE.md`](../CLAUDE.md)，給組員的整理在 [`HANDOFF.md`](HANDOFF.md) 第 9 節。

- 問題是其他組同學問的，名字已拿掉（repo 截止後會公開）。助教以「助教」標示。
- 原文只刪了 @ 標記，並依問題順序補上被 Discord 吃掉的編號；錯字照舊。

## 一覽

| 日期 | 問題 | 答案 | 對我們的影響 |
|---|---|---|---|
| 12/02 | NPU 用獨立 clock domain | 不行 | 整個 SoC 一個時脈；提高時脈要靠 CPU 時序修正 |
| 12/02 | 輸出恆為常數的 softmax 可以跳過嗎 | 可以動態跳過 | `AAML_UNIFORM_ATTN`（6/8 層），Prepare 時重新檢查條件 |
| 12/02 | 修改 `build_SoC.tcl` | 不行 | round 0 改過，round 1 還原 |
| 12/02 | Prepare 預先處理（重排 weight、requant 查表） | 可以 | 所有查表都在 Prepare 建；README 要註明 |
| 12/03 | 跳過只供給常數 MUL 的上游 Q/K、P·V 只算一列 | 以 12/03 的開放／禁止規則回答：數學等價的動態跳過可以 | `AAML_UNIFORM_ATTN` 拿掉 Q/K 投影、Q·Kᵀ，P·V 只算一列 |
| 12/03 | 為了 timing 改 CPU RTL | 可以改微架構（pipeline、cache、官方擴充指令） | README 逐檔列出的 CPU 時序修正 |
| 12/03 | 時脈 | 在 `platform_config` 以 5 MHz 為單位調整（spec 原本誤寫 5 Hz） | 105 MHz |
| 12/03 | 最後一層 attention 之後只算 [CLS] 列 | 可以 | 模型改寫 pass 4 |
| 12/06 | baseline 的 latency | 不提供 | 用課程的 baseline log（263.17 G cycles @ 65 MHz）比較 |
| 12/06 | `project.mk` 評分用哪份 | 自訂設定就 `git add -f` 加進 repo，評分用我們的；沒加就用預設 | 已 commit（arena 17,000,000、改寫後的模型） |
| 12/06 | NPU 的 AXI 寬度 32 → 128 bit | 不行（AXI 相關設定都不能改） | AXI 不動 |
| 12/06 | block design 加 CPU–NPU 間非 AXI 的 req/ack | 可以（spec 允許為 hardware coherence 加 port） | round 3 的硬體 coherence |
| 12/06 | 最後一層 attention 本身也只算 query 第 0 列 | 對任意輸入數學等價、跑得起來就可以 | 不需要另外做：最後一層是 uniform 層（`AAML_UNIFORM_ATTN`），Q/K 投影已省掉，context 本來就只算一列（模型改寫工具的輸出可確認） |
| 12/07 | cycle 計數範圍、Prepare 跑幾次 | 「可以在 runner 和 profile 中自行確認」 | 已確認：課程原始 `tflm_runner.cc` 只在 `interpreter.Invoke()` 前後讀 `mcycle`；`AllocateTensors()`（Prepare）在迴圈前只跑一次，不計時 |
| 12/07 | 離線圖轉換（合併 Q/K/V FC、預先轉置 weight、刪除不會被讀的 op）；評分用哪個模型 | 做得到就可以；評分用我們的模型 | 模型改寫 358 → 65 個 op。Q/K/V 沒有合併成一個 FC，而是排在一起、共用已載入的 X（`X_KEEP`） |
| 12/07 | 一個 kernel 一路算完後面幾個 op（例：FFN 中間結果不寫回 DRAM） | 做得到就可以 | FFN 第一層的輸出留在 NPU 的 X bank 給第二層用，不寫回記憶體（`Y_XBANK`、`NO_Y`）；殘差 ADD 併入 LayerNorm；attention 併成 `AAML_SELF_ATTN` |
| 12/07 | hidden test 的長度固定 125？mask 是前段 1、後段 0？ | 是 | uniform attention 等判斷可依此設計 |
| 12/07 | 交件 | E3，每組只交一份 | |
| 12/16 | 自訂模型只 commit `.tflite`，`.h` / `.c` 由 Makefile 在 build 時產生（超過 GitHub 100 MB 上限） | OK | 照這樣做，README 有說明 |
| 12/16 | FC / BMM 的加速呼叫可以不寫在 `reference/*.h`，改寫在 `tflm_patches` 的 kernel 裡 | OK | FC 的呼叫在 `fully_connected.h`；attention 的 BMM 在自訂 op 裡 |
| 12/16 | 交件連結的格式 | GitHub 連結放進文字檔 `team_<組別>.txt` | 交件時要做 |
| 12/17 | 要不要另外實作 SIMD MAC baseline 來比較 | 不用 | 用課程的 baseline log 比較 |
| 12/17 | 排名用 cycles 還是時間 | 5 次推論的累積 cycles ÷ CPU 頻率 | 就是 `Time (... Hz): N ms` 的總和，目前 272 ms |

## 原文

### 12/01 問（12/02 答）

> 助教好，想請問
> 1. NPU 內部可以自己使用一個獨立的 clock domain嗎？
> 2. 模型裡有某幾層 softmax 的輸出恆為常數，在結果相同的前提下可以跳過這些計算嗎？
> 3. 可以修改 build_SoC.tcl 嗎？評分時會使用我們的 build script 嗎？
> 4. 如果在Prepare (AllocateTensors) 做額外的前處理，如把 weights 重新排列，並把 requant 參數展開成查表，是可以的嗎？
>
> 謝謝助教！

**助教（12/02）：**

> 1 不行
> 2 可以進行動態跳過
> 3 不行改
> 4 可以

### 12/02 問（12/03 答）

> 助教您好，想再確認一下動態跳過的允許範圍：
> 若某層 attention scale MUL 對所有 256 種 int8 輸入都輸出相同常數，使得該層 SOFTMAX 輸出只取決於 attention_mask 且所有 query row 完全相同：
>
> 1. 請問是否允許在執行時動態判斷後，一併跳過「只供給該常數 MUL 的上游運算（Q/K FULLY_CONNECTED、RESHAPE/TRANSPOSE、Q·Kᵀ BATCH_MATMUL）」？
> 2. 當 SOFTMAX 輸出的 125 個 query row 在執行時完全相同時，是否允許下游 P·V BATCH_MATMUL 只計算 1 個 row 再複製結果？（以上保證最終與各有效層輸出完全一致）
> 3. 因為 NPU 不能有獨立的clock domain 、不能改 build_SoC.tcl ，目前整個 SoC 的 timing 瓶頸在原本的 CPU 路徑上。請問除了 Lab 5 的 cache coherence 相關修改之外，是否允許為了改善 timing 而修改 CPU 內部的 RTL（不改變 ISA 與架構行為，也不改 build_SoC.tcl）？
>
> 謝謝助教!

**助教（12/03）：**

> 硬體開放：允許修改 CPU 微架構（包含 pipeline、修改 Cache 大小/階數、實作 RISC-V 官方指令擴充如 F-ext / P-ext、以及透過既有 NPU介面實作自訂加速器）。在platform_config裡以每5MHz增加或減少clock freq(ex: 75MHz, 5MHz)。
>
> 硬體禁止：禁止修改 mcycle 等效能計數器的計數邏輯、禁止修改 build_SoC.tcl、AXI Master/Slave 數量、AXI Slave Device 設定、既有 Memory Map 及 .xdc 時序約束。
>
> 軟體開放：允許調整編譯相關設定。允許在執行期依據輸入或量化參數進行數學等價的動態跳過優化，但必須保證在任何輸入(包含不在給定的五個testcase)下輸出皆完全一致。
>
> 軟體禁止：禁止更動平台的執行與評測流程，必須能依照原來的make prog, make run, 以及選單方式進行推論。

### 12/03 公告（助教）

> There is a typo in the final project spec. If you want to adjust the clock frequency for your final project, please do so in increments of "5 MHz", not 5 Hz. We will update the final project spec later.

### 12/03 問（同日答）

> 助教您好，想再確認一種跳過方式：
> 模型最後一層的輸出只會經過一個常數索引的 STRIDED_SLICE，取第 0 列（[CLS]）送進 pooler 與分類器，其餘 124 列不會被任何後續運算讀取。
> 請問是否允許在最後一層 attention 之後的運算（residual ADD、LayerNorm、FFN）只計算第 0 列，其餘列不計算？
> 判斷依據是模型架構與 slice 的常數索引（執行時檢查，不修改模型檔），不依賴輸入值；對任何輸入，最終輸出都完全一致
> 謝謝助教！

**助教：**

> 可以，只要對任意輸入都數學等價、不影響執行流程即可

### 12/05 問（12/06 答）

> Hello TAs, the project guidance mentioned "Your design must achieve performance equal to or better than the baseline implementation using SIMD MAC and AXI burst transfers." Could you share the reference latency of your baseline?

**助教：**

> We won't provide that

### 12/06 問（同日答）

> 助教您好，想確認幾個問題：
> 1. Platform/sw/project.mk 被 .gitignore 排除。評分時會使用我們 repo 裡的版本（用 git add -f 加入），還是助教統一提供？
> 2. 可以把 NPU 的 M_AXI data width 從 32-bit 改成 128-bit 嗎？（DDR 端是 128-bit。AXI master/slave 數量、slave 設定、memory map、xdc、build_SoC.tcl 都不變）
> 3. 可以在 block design 中，於 CPU 和 NPU 之間加兩條非 AXI 的 req/ack 訊號嗎？用途是讓 NPU 執行前請 CPU 把 D-cache 的 dirty 資料寫回。AXI 相關設定都不變。
> 4. 上次確認最後一層 attention 之後的運算可以只算 [CLS] row。請問最後一層 attention 本身也可以只算 query 的第 0 個 row 嗎？（K、V 仍算全部 row，對任意輸入結果完全相同）
>
> 謝謝助教！

**助教：**

> 1. Platform/sw/project.mk：預設保持忽略即可，評分會自動帶入附件中預設的 BERT 模型與參數。如果你們有自訂編譯設定（例如新增 APP_EXTRA_SRCS、APP_DEFINES 或修改 TENSOR_ARENA_SIZE），請用 git add -f Platform/sw/project.mk加入 repo，評分時就會直接使用你們的版本。
> 2. & 3. 已經在Spec中清楚說明: **You are not permitted to modify the AXI interface, but you can add ports for hardware coherence. 涉及AXI的設定都不能改。NPU可以為了hardware coherence增加port。
> 4. 只要確定對任意輸入都數學等價，然後程式跑得起來就可以。

助教同時附上預設的 `project.mk`：

```make
# Copy this file to project.mk for local software build settings.
# project.mk is ignored by git.

# Select a bundled model from MODEL_DIR and its model profile.
MODEL_DIR := models
MODEL_FILE := bert_medium_int8.tflite
```

### 12/06 問（12/07 答）

> 助教您好，想再確認幾個問題：
> 1. 的 cycle 計數範圍是只有 Invoke()，還是也包含 AllocateTensors()/Prepare？Prepare 是每筆 testcase 都會重新執行一次，還是整個程式只執行一次？
> 2. Spec 提到可以使用自訂模型架構（README 註明並上傳 .tflite 與 .h）。請問是否允許離線對 .tflite 做數學等價的圖轉換，例如將 Q/K/V 三個 FULLY_CONNECTED 合併為一個、預先轉置 weight 並移除對應的 TRANSPOSE、刪除最終輸出不會讀取的運算？評分時會使用我們 repo 中的模型檔，還是統一使用預設模型？
> 3. 是否允許在某個 op 的 kernel 中一併完成後續數個 op 的計算，例如 FFN 第一個 FULLY_CONNECTED 的 kernel 以 tile 為單位一路算完 GELU 和第二個 FULLY_CONNECTED，中間結果不寫回 DRAM，後續的 op 在執行時偵測到結果已完4成就直接跳過？保證對任意輸入的最終輸出都完全一致。
> 4. Hidden testcase 的 sequence length 是否固定為 125？attention_mask 是否一定是「前段連續為 1、後段連續為 0」的格式？
>
> 謝謝助教！

**助教（12/07）：**

> 1. 可以在runner和profile中自行確認。Prepare 有做處理的也麻煩在reame中標註，方便助教後續評分。
> 2. 只要能做得到就可以，評分會使用你們的模型。
> 3. 同上只要能做的到就可以。
> 4. 是

### 12/07 公告（助教）

> Hi, the final project submission is opened on E3, please make only ONE submission per team.
> Thank you

### 12/15 問題（自訂模型的 .h、加速呼叫的位置）

> 助教您好，我們使用自訂模型，已上傳 .tflite，model_data.h/.c 是 build 時由 sw/Makefile 自動從 .tflite 產生（產生的檔案超過 GitHub 100MB 上限）。請問這樣是否符合「上傳 .h」的要求？
> 另外請問 FC/BMM 的加速呼叫是否一定要寫在 kernels/internal/reference/fully_connected.h 和 batch_matmul.h？我們是在 tflm_patches 的 micro/kernels/fully_connected.cc、batch_matmul.cc 中（Prepare 建 descriptor、Eval 發 NPU 指令）完成，FC/BMM 全部由 NPU 計算。

**助教（12/16）：** 兩題都回「OK」。

### 12/16 公告（助教）

> For your link submission, please put your github link inside a text file named team_<team number>.txt

### 12/17 問題（baseline、排名依據）

> Hello TAs, do we need to implement the baseline as the description " baseline implementation using SIMD MAC and AXI burst transfers." to compare with our accelarator? Can we use our first version of implementation as a baseline?

**助教（12/17）：** no need

> 請問排名是以執行週期數（Cycles）還是實際執行時間（Execution Time）作為評比標準？

**助教（12/17）：** 五次inference的累積cycles / cpu freq
