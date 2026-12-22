# 交接說明（給組員）

這份是接手這個專題的入口，照順序讀就能知道：現在做到哪、接下來要做什麼、系統怎麼運作、
怎麼建置與驗證、怎麼用 git 一起改、簡報要用的數據、還能往哪裡優化。

其他文件（需要細節時再看）：

| 文件 | 內容 |
|---|---|
| [`../README.md`](../README.md) | 給助教看的說明（英文）：結果摘要、自訂模型與 memory layout、每一項 CPU 改動 |
| [`NPU_DESIGN.md`](NPU_DESIGN.md) | 硬體與軟體的完整設計（英文）：暫存器、每個引擎的演算法、cache coherence |
| [`../NOTES.md`](../NOTES.md) | 每一輪優化的紀錄（英文），**包含失敗的嘗試和原因** |
| [`../CLAUDE.md`](../CLAUDE.md) | 能改／不能改的完整規則（AI 助理會自動讀這份） |
| [`TA_QA.md`](TA_QA.md) | 助教在 Discord 的問答原文與一覽表：哪些做法助教明確允許／禁止 |
| `Platform/sw/project/npu.h` | NPU 暫存器與每個運算的精確定義（RTL、C model、testbench 都照它） |

## 目錄

0. [先看這裡：做到哪、接下來做什麼](#0-先看這裡做到哪接下來做什麼)
1. [題目與評分規則](#1-題目與評分規則)
2. [系統架構（白話版）](#2-系統架構白話版)
3. [軟體：每個 op 怎麼跑](#3-軟體每個-op-怎麼跑)
4. [第一次跑起來](#4-第一次跑起來)
5. [測試工具與合格標準](#5-測試工具與合格標準)
6. [怎麼看效能（profile）與時序（WNS）](#6-怎麼看效能profile與時序wns)
7. [Git 協作流程（新手版）](#7-git-協作流程新手版)
8. [做一輪優化的完整步驟](#8-做一輪優化的完整步驟)
9. [能改／不能改](#9-能改不能改)
10. [檔案地圖](#10-檔案地圖)
11. [簡報素材](#11-簡報素材)
12. [還可以做的優化](#12-還可以做的優化)
13. [踩過的坑與常見問題](#13-踩過的坑與常見問題)

---

## 0. 先看這裡：做到哪、接下來做什麼

### 現在做到哪（2026-12-22）

**拿到 BASIC 80 分的條件都已經滿足。** 272 ms 版（round 66）已併入本機 main，還沒有 push；
在 push 之前，GitHub 上的 main 仍是 round 63（ca07dda，437 ms）。

| BASIC 條件（任一項不過就 0 分） | 狀態 |
|---|---|
| batch_matmul、fully_connected 有硬體加速 | ✅ NPU 的 GEMM 引擎（`batch_matmul.h`、`fully_connected.h`、`NPU.v`） |
| 效能 ≥ baseline | ✅ 272 ms，baseline 約 4,049 s（快約 14,900 倍） |
| 所有輸出驗證通過（hidden test 誤差 0.01%） | ✅ 5/5 bit-exact；改寫後的模型在 100–200 筆隨機輸入上和原模型逐 byte 相同 |
| 時脈是 5 MHz 的倍數 | ✅ 105 MHz |
| slack 不為負 | ✅ WNS +0.136 ns、WHS +0.005 ns（乾淨 clone） |
| 自訂模型／memory layout 要在 README 說明並上傳 | ✅ README 開頭已說明，`.tflite` 已 commit |

另外也驗證過：燒一次連跑 4 次 `make run` 都 PASS、CPU 壓力測試通過、從 GitHub clone
建出的程式和板子上測過的逐 byte 相同。

**目前 main 的數字：**

| 項目 | 數值 |
|---|---|
| 正確性 | 5 / 5 golden PASS（輸出與 golden 完全一致） |
| Latency（5 筆總和） | **272 ms**（28,621,398 cycles，round 66） |
| Clock | 105 MHz |
| WNS / WHS | +0.136 ns / +0.005 ns（從乾淨 clone、未修改的 `build_SoC.tcl` 建出） |
| 對 baseline | baseline 263.17 G cycles @ 65 MHz ≈ 4,049 s → 約 14,900 倍 |

舊版可以退回：round 63（437 ms、105 MHz、WNS +0.075 ns）是 ca07dda；round 49（499 ms、95 MHz、
WNS +0.119 ns）是 1b1f2c4。

**進度歷程（5 筆總時間）：**

| 日期 | 版本 | 時間 |
|---|---|---|
| 12/09 | GEMM + EWISE + ROWOP 三個引擎，65 MHz | 3,611 ms |
| 12/09 | 硬體 cache coherence、模型改寫、attention 融合，70 → 80 MHz | 1,322 ms |
| 12/10 | 融合 LayerNorm、NPU 寫入合併，80 → 100 MHz、4-lane EWISE | 950 ms |
| 12/11 | 一個 DSP 算兩個 FC channel | 666 ms |
| 12/11 | EWISE 每列加總、修正 D-cache 連跑當機、改 95 MHz 留餘裕 | 674 ms |
| 12/12 | Residual ADD 併入 LayerNorm（ADD 時順便算每列總和） | 657 ms |
| 12/12 | 軟體開銷、ROWOP 輸入 remap（softmax 併入 ATTN_PRE）、EWISE stride-0 列只讀一次（round 31–34） | 618 ms |
| 12/12 | EWISE 融合 LayerNorm 前段（ADD + m + SQD 列總和）、B 列重用（round 35–37） | 591 ms |
| 12/12 | EWISE chain：LayerNorm xs + y 一次完成，加 D-cache 時序修正（round 38） | 570 ms |
| 12/12 | Q/K/V 三個 FC 共用輸入只讀一次 X（GEMM `X_KEEP`）、LayerNorm `β − m·rg` 併成一次 chain、dedup 加速（round 39） | 557 ms |
| 12/13 | LayerNorm 的輸出同時寫進 GEMM 的 X bank，後面的 FC（Q、V、FFN 第一層）不再讀 X（round 41） | 545 ms |
| 12/13 | FFN 第一層的輸出同時寫進 GEMM 的 X bank（新增區域 B），FFN 第二層不再讀 X（round 45） | 521 ms |
| 12/14 | LayerNorm 的 row dedup 改由 NPU 做（EWISE `LN_DEDUP`），CPU 不再跑 dedup（round 47） | 507 ms |
| 12/14 | ROWOP 兩列重疊：算第 r + 1 列總和時同時做第 r 列的 RECIP 與輸出（round 48） | 504 ms |
| 12/14 | HEAD_BMM：GEMM 先載 W、X 邊載邊算，輸出按列重新對齊成整條 line 寫回（round 49） | 499 ms |
| 12/14–12/19 | CPU／NPU 時序修正到 105 MHz、CPU 與 NPU 重疊執行、ROWOP RECIP 重疊、REGW 回傳 stub 值（round 50–63） | 437 ms |
| 12/19–12/22 | 新的 LayerNorm 引擎、FFN 第二層跳過用不到的欄、輸出固定的 head 動態跳過、參考列、NO_Y 與長寫入 burst（round 64–66，見下一小節）（**目前 main**） | **272 ms** |

LAT_rank（最多 20 分）看各組 latency 排名；再優化就是為了這部分。

### 分支 `exp/r65`：105 MHz、272 ms（2026-12-22 併入本機 main，尚未 push）

這個分支接在 main ca07dda 之後（round 64–66，細節見 `NOTES.md`）。

**從舊版更新過來要做兩件事：** 硬體改了，要重跑 `make prog`；軟體要先 `make sw_clean` 再 `make run`，
否則 `build/sw` 裡殘留的舊 patch 會讓 `reshape.cc`、`mul_common.cc` 編譯失敗。乾淨 clone 不受影響。

| 項目 | 數值 |
|---|---|
| 正確性 | 5 / 5 golden PASS |
| Latency（5 筆總和） | **272 ms**（28,621,398 cycles），比 round 63 快 37.7% |
| Clock | 105 MHz |
| WNS / WHS | +0.136 ns / +0.005 ns（乾淨 clone、未修改的 `build_SoC.tcl`） |
| 資源 | LUT 51.7 K（81%）、BRAM 133/135、DSP 240/240 |
| 其他驗證 | `compare_models.sh 100` IDENTICAL、RERUN_OK（4 × 272 ms）、STRESS_MATCH、Lab 選單 `a` ALL PASS、Verilator 271/271（4 種匯流排設定）；xsim `run.sh 0`／`1` **沒有跑完**：兩種設定各完成 54/271 個 case，都是 0 mismatch，其餘未跑完。補跑用 `tools/hw_sim/run_parallel.sh` |

| 做了什麼 | 說明 |
|---|---|
| FFN 第二層跳過用不到的欄 | 第一層輸出多半是 zero point；NPU 記下哪些欄整個 pass（25 列）都沒用到，不算也不載入權重 |
| 新的 LayerNorm 引擎 `npu_ln.v` | 取代 EWISE；殘差 ADD 加整個 LayerNorm 一次 launch 做完 |
| `AAML_SELF_ATTN` | softmax 結果固定的 head 動態跳過（任何輸入都 bit-exact） |
| 參考列（REF） | 最後幾層有很多欄在所有 token 都相同，只算一次 |
| 輸出不寫回（NO_Y）、寫入 burst 最長 512 bytes | 只有 NPU 自己會讀的輸出不進記憶體，減少 DDR 讀寫換向 |
| D-cache、load 路徑時序 | 只改寫邏輯的寫法，行為不變 |

**改 RTL 要注意：** Vivado 2024.1 會把「寫入和讀取位址用 mux 共用一個 port」的 true dual-port RAM
合成錯，RTL 模擬照樣 PASS、上板全錯。表格請用一寫一讀的 RAM（見 `NOTES.md` 的 RAM inference）。

### 分支 `exp/105mhz`：105 MHz、437 ms（2026-12-19 已 merge 進 main）

round 49 之後的優化在這個分支完成（各輪細節見 `NOTES.md` 的 round 50–63），2026-12-19 fast-forward 進 main。
要退回 95 MHz 的 round 49 版（499 ms、WNS +0.119 ns），就是 main 的 commit 1b1f2c4。

| 項目 | 數值 |
|---|---|
| 正確性 | 5 / 5 golden PASS；`compare_models.sh 100` IDENTICAL |
| Latency（5 筆總和） | **437 ms**（45,946,169 cycles），比 round 49 快約 12.4% |
| Clock | 105 MHz |
| WNS / WHS | +0.075 ns / +0.005 ns（乾淨 clone、未修改的 `build_SoC.tcl`；最差路徑是 D-cache load-hit 檢查 `idx_fast_w0` → D-cache FSM） |
| 其他驗證 | RERUN_OK（燒一次連跑 4 次 `make run`）、STRESS_MATCH、hw_sim 167/167（STALL 0、1）、Lab 選單 `a` ALL PASS |

和 round 49 的差別：

| 項目 | 內容 | 效果 |
|---|---|---|
| CPU／NPU 時序（round 50、55–57） | EX 清除不再接分支比較結果（下一拍用 `kill_i` 變 bubble）、ALU 運算元一層 mux、EX redirect PC 分開存下一拍再選、RAS return redirect 只送一次、D-cache FSM one-hot、LDQ 指標縮成 8 bit；除法器每個 radix-4 步驟拆兩拍（每次除法 22 → 40 拍）；NPU 指令在 NPU 端先存一拍 | 95 → 105 MHz |
| CPU／NPU 重疊（round 52、52b、60） | NPU launch 在 START 後就返回，下一次要用 NPU 或碰到它的輸出時才 WAIT；LayerNorm 在 fused launch 執行時先建好下一個 launch | 約 −2% cycles |
| NPU 寫入時的 D-cache 失效（round 53） | CPU 執行中也能做，不必等到 WAIT | 約 −1% cycles |
| ROWOP（round 55） | 下一列的 RECIP 和這一列的輸出重疊 | ATTN_PRE 每次 −26% |

**風險：** WNS 只有 +0.075 ns。同一份程式從乾淨 clone build 結果是固定的，但換 Vivado
版本或機器可能有 ±0.3 ns 的差異。95 MHz 的 main（+0.119 ns）比較保險；100 MHz 的
round 53 的版本（100 MHz、463 ms，WNS +0.048 ns，本分支的 commit e4d553a）介於兩者之間。

試過但沒留下來的：編譯參數（round 51，都在 ±1% 雜訊內）、M = 1 的 FC 分一部分給 CPU 算
（round 54，CPU 每個 MAC 約 14 cycles，反而慢）、D-cache tag index 複製四份（round 57b，WNS −0.051 ns）、
EWISE LUT 預載（round 61，LayerNorm 省 24 K，但搶走 FC 的讀取頻寬，淨效益約 0，WNS −0.065 ns）。
110 MHz 不可行：約 60 條路徑的 slack 不到 0.433 ns，包含 D-cache load-hit 路徑。

### 接下來要做的事（截止 2026/12/24 10:00）

| # | 事項 | 誰 | 必要？ |
|---|---|---|---|
| 1 | 接受 GitHub 邀請 → clone → 照第 4 節跑出 5/5 PASS、約 272 ms，確認環境沒問題 | 每個人 | 必要 |
| 2 | 講定：誰負責 merge main 和最後交件（建議只有一個人 merge main） | 全組 | 必要 |
| 3 | 認領簡報段落、做投影片（規定內容、建議大綱和現成數據在第 11 節） | 每個人 | 必要 |
| 4 | README 補上組別、組員姓名與學號 | 負責交件的人 | 建議 |
| 5 | 繼續優化（點子在第 12 節）：照第 8 節的步驟，四項標準全過且比 main 快才 merge | 有興趣的人 | 可選 |
| 6 | 在 Discord 問助教「轉換後的 .h 沒 commit（190 MB，由 Makefile 從 .tflite 產生）可不可以」 | 任一人 | 可選 |
| 7 | 12/24 10:00 前在 E3 交 repo 連結和投影片（每組一份）；main 最後一個 commit 要在這之前 | repo 擁有者 | 必要 |
| 8 | 12/24 10:00 一過，把 repo 改成 Public（沒公開會 0 分） | repo 擁有者 | 必要 |
| 9 | 12/24 10:10 簡報，每組最多 5 分鐘，每人講自己的部分 | 全組 | 必要 |

用 Claude Code 等 AI 助理的話：repo 根目錄的 `CLAUDE.md` 會被自動讀取，裡面有全部規則和
踩過的坑。第一次可以這樣開頭：

> 先讀 CLAUDE.md、docs/HANDOFF.md 和 NOTES.md 最後幾輪。我要負責＿＿＿。
> 先用中文說計畫和要動哪些檔案，等我確認再開始。

AI 如果提議 `git push --force`、`git add -A`、改 `build_SoC.tcl` 或 `.xdc`，一律拒絕。

---

## 1. 題目與評分規則

**題目：** 在 Arty A7-100T FPGA 上的 RISC-V SoC 加速 BERT-Medium（int8 量化）的推論。
模型：8 層 encoder、hidden 512、8 個 head、FFN 2048，輸入長度 125 個 token，輸出 2 個分類分數。
課程提供 CPU、SoC、TFLM（TensorFlow Lite Micro）軟體和評分流程，我們做 NPU 與軟體優化。

**助教的評分流程：** clone repo → `make prog`（建 bitstream、燒錄）→ `make run`（編軟體、
上傳、選單按 `t`）→ 跑 5 筆 public test 和可能的 hidden test，輸出誤差要在 0.01% 內。

**分數：** `BASIC ×（80 + LAT_rank（最多 20）+ Present）`

- **BASIC 是 0 或 1**：上面第 0 節的條件任一項不過就是 0，整個專題 0 分。
- **LAT_rank**：5 筆總時間（ms，不是 cycles）在各組間的排名。
- **Present**：沒上台報告，或只是 Lab 2 程度的實作，扣 30 分。

**交件：** 2026/12/24 10:00 前，E3 交 repo 連結和投影片。**以 main 最後一個 commit 的時間為準**。
截止前 repo 要 Private，截止後要改 Public，否則 0 分。

---

## 2. 系統架構（白話版）

```
                      CUSTOM-0 指令（設定暫存器、啟動、等待）
  CPU（RISC-V rv32im）──────────────────────────────> NPU.v（32 個設定暫存器）
   │  D-cache 16 KB                                     │
   │     ▲ coherence：NPU 寫某條 cache line 前，        ├─ npu_gemm   矩陣乘法（FC、BATCH_MATMUL）
   │     └─ 先叫 CPU 把那條 line 作廢（非 AXI 的線）     ├─ npu_ewise  逐元素運算（ADD/SUB/MUL/SQD、複製）
   │                                                    └─ npu_rowop  每列運算（SOFTMAX、列總和）
   │ AXI                                                 │ AXI（NPU 自己的 master）
   └───────────────────────> DDR3 <──────────────────────┘
```

**一次 FULLY_CONNECTED 怎麼跑：**

1. TFLM 執行到 FC 時，呼叫我們改過的 `tflm_patches/.../fully_connected.h`。
2. 它呼叫 driver（`Platform/sw/project/npu.cc` 的 `npu_gemm()`）。driver 先把 NPU 要讀的資料從
   CPU 的 D-cache 寫回 DDR（clean），再用 CUSTOM-0 指令把位址、大小、量化參數寫進 NPU 的暫存器。
3. 發 START，NPU 自己從 DDR 讀 X、W、bias，算完 requantize 成 int8，直接寫回 DDR。
4. CPU 發 WAIT 等它做完。NPU 寫回時會透過 coherence 線讓 CPU cache 裡的舊資料作廢，
   所以 CPU 之後讀到的一定是新結果。

**三個引擎：**

| 引擎 | 做什麼 | 重點 |
|---|---|---|
| GEMM（`npu_gemm.v`） | `Y = requant(Σ (X+x_off)(W+w_off) + bias)` | 25 列 × 8 個 DSP = 200 個 DSP。FC 的權重 zero point 是 0，可以把兩個權重塞進一個 DSP 的前置加法器（`w_a·2^16 + w_b`），一個 DSP 同時算兩個輸出 channel，每 cycle 400 個乘加。進位用計數器修正，結果和原本完全相同 |
| EWISE（`npu_ewise.v`） | TFLM 的 int8 ADD/SUB/MUL/SQUARED_DIFFERENCE | TFLM 對每個輸入做的 rescale 只跟 int8 值有關，所以 driver 事先算成兩張 256 格的表（LUT），硬體查表後相加或相乘再 requantize。每 cycle 4 個元素。也可以當搬資料的引擎，或順便算每一列的總和 |
| ROWOP（`npu_rowop.v`） | SOFTMAX、MEAN 用的列總和 | 完全照 TFLM int8 softmax 的算法（查 exp 表、加總、倒數、縮放），結果 bit-exact |

**requantize（`npu_requant.v`）：** 把 int32 累加結果乘上量化倍率、加 zero point、截到 int8，
完全照 TFLM 的 `MultiplyByQuantizedMultiplier`，所以 NPU 結果和 CPU 算的一模一樣。

**為什麼要改 CPU：** 時脈從 65 MHz 拉到 95 MHz，CPU 很多路徑會太慢（timing 不過），所以做了很多
「行為不變、只改時序」的修改，例如多加一級暫存器。README 逐檔列出每一項。
另外修了一個課程原碼的 bug：D-cache 的 valid/dirty 沒有 reset，現在開機時會先清一遍（`INIT`）。

**資源用量（95 MHz 版，post-route）：** LUT 86%、BRAM 83%、**DSP 240/240 = 100%**。
DSP 已經用完，任何需要更多乘法器的新功能都要從現有的挪。

---

## 3. 軟體：每個 op 怎麼跑

原始模型有 358 個 op，我們離線改寫成 71 個（`tools/model_rewrite/`），每一步對任何輸入都和原模型逐 byte 相同。
板子上跑的是 `Platform/sw/models/bert_medium_int8_fold.tflite`（`Platform/sw/project.mk` 的 `MODEL_FILE` 指定）。

**模型改寫做了什麼：**

1. **拿掉 32 個 RESHAPE**：RESHAPE 只是換個形狀看同一塊記憶體，不用真的搬。
2. **Attention 的 BATCH_MATMUL + TRANSPOSE 合成 `AAML_HEAD_BMM`**：每個 head 直接讀寫大矩陣裡的對應欄位區塊，不用轉置搬資料。
3. **Attention 前處理**：softmax 前面有 `MUL(×0.125) → ADD(mask) → ADD(常數)`。
   - **8 層裡有 6 層**，這個 MUL 對所有 256 種 int8 輸入都得到同一個值（量化後 0.125 太小），
     所以 softmax 每一列都一樣，P·V 每一列也一樣。整塊（Q/K 投影、Q·Kᵀ、softmax、P·V）換成
     `AAML_UNIFORM_ATTN`，只算一列。Prepare 時會用 TFLM 的算法重新檢查這個性質，不成立就報錯，不會算錯。
   - **另外 2 層**換成 `AAML_ATTN_PRE`：三個運算合成一次查表。
4. **最後一層只算 [CLS] 那一列**：分類器只用第 0 列，助教允許。
5. **LayerNorm 十個 op 合成 `AAML_LAYER_NORM`**：步驟一樣，但參數在 Prepare 算好，還有「相同的列只算一次」等優化。
6. **LayerNorm 前面的 residual ADD 也併進去**：ADD 在 NPU 上寫出 x 時順便算出每列總和，LayerNorm 不用再讀一次 x 求平均。

**每個 op 在哪裡跑：**

| op（次數） | 在哪跑 | 程式 |
|---|---|---|
| FULLY_CONNECTED（38） | NPU GEMM | `tflm_patches/.../fully_connected.h` → `npu_gemm()` |
| AAML_HEAD_BMM（4） | NPU GEMM，每個 head 一次 | `project/head_bmm.cc` |
| AAML_LAYER_NORM（17，含 residual ADD） | NPU EWISE（7 次逐元素，其中 ADD 和 SQD 順便算每列總和）+ CPU 查表 | `project/layer_norm.cc` |
| AAML_UNIFORM_ATTN（6） | 一列 softmax（mask 是常數，Prepare 就算好）+ 兩次 m=1 的 GEMM（各 256 個輸出 channel） | `project/uniform_attn.cc` |
| AAML_ATTN_PRE（2） | NPU EWISE 查表 | `project/attn_pre.cc` |
| SOFTMAX（2） | NPU ROWOP | `project/fast_softmax.cc` |
| GATHER（embedding） | NPU EWISE 複製 | `tflm_patches/.../gather.cc` |
| 其他（TANH、QUANTIZE 等，各 1 次） | CPU（原版或查表） | |

**Prepare 預先算表：** 所有查表（EWISE 的 LUT、softmax 的 exp 表、MEAN 的尾端換算、RSQRT/TANH）
都在 TFLM 的 Prepare 階段用原本的算法建好，推論時只查表。

**cache coherence（加新 kernel 時一定要懂）：** NPU 直接讀寫 DDR，CPU 的資料可能還在 cache 裡。
- NPU **讀**的資料：driver 會先把那段 CPU cache 寫回 DDR（clean）。
- NPU **寫**的資料：硬體自動讓 CPU cache 裡那幾條 line 作廢。
- 如果你的 kernel 呼叫 NPU 之後又用 CPU 寫 tensor 記憶體，要照 NPU_DESIGN.md 第 4 節處理
  （設定 `g_npu_node_npu_only = false`），不然之後的 NPU 運算可能讀到舊資料。

---

## 4. 第一次跑起來

### 4.1 環境

- Linux 或 WSL（Ubuntu），Vivado **2024.1**（版本一定要一樣），課程給的 RISC-V toolchain
  （`riscv64-unknown-elf-gcc` 10.1）在 PATH 裡。
- Arty A7-100T 接 USB。WSL 要先在 Windows 的 PowerShell（系統管理員）執行
  `usbipd attach --wsl --busid <id>`（`usbipd list` 可查 busid）。
- 一次只能有一個程式開 UART（`make run`、`screen`、`run_board.py` 不要同時開）。

### 4.2 clone

要先在 GitHub 接受邀請，再設定 SSH key 或 GitHub CLI 登入（私有 repo 不能用帳號密碼 clone）。

```bash
# 方法 A：SSH（設一次之後都不用密碼）
ssh-keygen -t ed25519                  # 一路 Enter
cat ~/.ssh/id_ed25519.pub              # 複製整行 → GitHub 頭像 → Settings → SSH and GPG keys → New SSH key
ssh -T git@github.com                  # 看到 "Hi <帳號>!" 就成功
git clone git@github.com:oscar920101/AAML-2026-Project.git

# 方法 B：GitHub CLI
sudo apt install gh && gh auth login   # 選 GitHub.com → HTTPS → 瀏覽器登入
git clone https://github.com/oscar920101/AAML-2026-Project.git

# 第一次用 git 要設定名字（commit 會顯示）
git config --global user.name  "你的名字"
git config --global user.email "GitHub 帳號的 email"
```

clone 到 Linux / WSL 的家目錄，不要放在 `/mnt/c/...`（很慢，也可能出問題）。

### 4.3 建置與執行

```bash
cd AAML-2026-Project/Platform
make prog      # 建 bitstream 並燒錄，約 13–25 分鐘（看電腦），產生 build/out.bit
make run       # 編軟體、開 UART、上傳程式（約 4 分鐘），出現選單後按 t
```

`Platform/sw/project.mk` 已經 commit（arena 17,000,000 bytes、改寫後的模型），不用另外設定。

**正常的輸出長這樣（每筆都要 PASS，最後的總時間約 272 ms）：**

```
========== Running Test Case 0 ==========
...
Output[0]: Actual=0.076653, Golden=0.076653 [PASS]
Output[1]: Actual=0.204408, Golden=0.204408 [PASS]
[Status] public_test_0: ALL OUTPUTS PASS.
Cycles: 5582074
Time (105000000 Hz): 53 ms
...
========== Summary ==========
Total PASS: 5
Total FAIL: 0
Total for 5 samples:
Cycles: 28621398
Time (105000000 Hz): 272 ms
```

**看 slack：** `make prog` 跑完後

```bash
grep -A3 'WNS(ns)' build/reports/post_route_timing_summary.rpt | head -4
```

第一欄是 WNS（setup），第五欄是 WHS（hold），都要 ≥ 0。

### 4.4 常見問題

| 症狀 | 原因與處理 |
|---|---|
| `vivado: command not found` | 先 `source ~/Xilinx/Vivado/2024.1/settings64.sh`（路徑依安裝位置） |
| `riscv64-unknown-elf-g++: not found` | toolchain 的 `bin` 目錄沒加進 PATH |
| `make run` 一直等、沒有選單 / 沒有 SYNC | 板子沒接進 WSL（`usbipd attach`）、另一個程式開著 UART、或 WSL 下 DTR reset 沒觸發：關掉重跑一次 |
| 開 UART 權限不足 | `sudo usermod -aG dialout $USER`，重新登入 |
| 正在跑的 Vivado build 突然不見 | `make prog` / `make run` 開頭會 `killall vivado`，會殺掉同一台電腦上其他 Vivado build |
| 結果 FAIL 或當機 | 先確認 bitstream 是用同一份程式碼 `make prog` 建的；再看第 13 節 |

---

## 5. 測試工具與合格標準

| 用途 | 指令 | 時間 |
|---|---|---|
| RTL testbench（90 個 case，有／沒有隨機 AXI stall 兩種模式） | `tools/hw_sim/run.sh 0` 和 `tools/hw_sim/run.sh 1`（要先 `make sw_build` 一次，Vivado 要在 PATH） | 每種約 5 分鐘 |
| Host 模擬（NPU 的 C model 在 PC 上跑 5 筆） | `cd tools/host_sim && make -j16 && ./build/host_sim 5` | ~10 s |
| 改寫模型 vs 原始模型，隨機輸入比對 | `tools/host_sim/compare_models.sh 100` → 要印 IDENTICAL | ~2 min |
| 只建 bitstream 看 WNS（不燒錄） | `tools/hw_build_only.sh` | ~13–25 min |
| 板子上跑 5 筆（像助教那樣） | `tools/board/run_eval.sh <name>`；加 `DEFS="-DOP_PROFILE"` 會印每個 op 的 cycles | ~4 min |
| 燒一次、連跑 4 次 `make run`（A、A、B、A，B 是 5 筆資料倒序） | `tools/board/rerun_test.sh [name]` → 要印 `RERUN_OK` | ~25 min |
| CPU stress test（乘除法、各種寬度讀寫與 cache 換出、分支／遞迴，和 PC 算的答案比對） | `tools/board/cpu_stress/run.sh [name]` → 要印 `STRESS_MATCH` | ~5 min |

板子工具預設用 `Platform/build/out.bit`（`make prog` 產生的），要用別的 bitstream 就設 `BIT=...`；
UART 不是 `/dev/ttyUSB1` 就設 `PORT=...`。bitstream 必須是從同一份程式碼建的。
log 預設放在 repo 上一層的 `logs/runs/`。

**每一輪的合格標準（四項都要過，而且比 main 快，才可以 merge 進 main）：**

1. 板子上 5/5 PASS。
2. WNS ≥ 0，用**乾淨 clone** 建（見第 8 節）。開發中的工作目錄會重生 bd 檔，placement 不同，
   曾經開發目錄 +0.18 ns、乾淨 clone −0.43 ns。
3. `PLATFORM_CLOCK_HZ` 是 5 MHz 的倍數。
4. 只動了允許的檔案（第 9 節）。

**依改動類型的額外檢查：**

| 改了什麼 | 還要跑 |
|---|---|
| NPU 的 RTL | `tools/hw_sim/run.sh 0` 和 `run.sh 1` 兩種模式全 PASS；新行為要在 `tools/hw_sim/gen_tests.cc` 加 case；同步改 C model `tools/host_sim/npu_model.cc` |
| kernel、op 的算法、模型改寫 | `tools/host_sim/compare_models.sh 100` 印 IDENTICAL |
| CPU、cache、boot、時脈 | `tools/board/rerun_test.sh`（`RERUN_OK`）和 `tools/board/cpu_stress/run.sh`（`STRESS_MATCH`） |

為什麼要後兩個：助教可能燒一次就連跑好幾次（先 public 再 hidden test），舊版 main 就有
「第二次 `make run` 當機」的 bug，平常每次重燒錄測不出來；CPU 改壞了某種指令組合時，
BERT 可能剛好沒用到，golden 照樣 PASS，換了 hidden test 才出錯。

---

## 6. 怎麼看效能（profile）與時序（WNS）

### 6.1 每個 op 花多少時間

**每一輪優化開始前都要用目前的 main 跑一次**（第 8 節第 1 步），依最新的分佈選題目。

```bash
DEFS="-DOP_PROFILE -DMODEL_SAMPLE_LIMIT=2" UNTIL="npu_ln calls" tools/board/run_eval.sh prof
```

（`MODEL_SAMPLE_LIMIT=2` 只跑 2 筆，比較快。印出的是最後一筆的 profile。）輸出範例（507 ms 版，main a3f08f5）：

```
[PROF] op calls cycles permille npu cache
[PROF] GATHER 1 39510 4 27281 2615
[PROF] AAML_LAYER_NORM 17 1571908 163 1383276 52018
[PROF] FULLY_CONNECTED 38 7040466 733 6918374 27560
...
[PROF] TOTAL - 9594848
[PROF] npu_busy - 9199225
```

| 欄位 | 意思 |
|---|---|
| calls | 這個 op 一筆推論中跑幾次 |
| cycles | 總共花的 cycles |
| permille | 佔全部的千分比（733 = 73.3%） |
| npu | 其中 NPU 在算的 cycles |
| cache | 其中 cache 維護（clean）花的 cycles |

`cycles` 遠大於 `npu` 的 op，代表時間花在 CPU 上，是優化目標。

### 6.2 時序

- 報告：`Platform/build/reports/post_route_timing_summary.rpt`（`make prog` 或 `tools/hw_build_only.sh` 產生）。
- WNS 變差時，先看報告裡失敗的路徑在哪個模組（CPU 還是 NPU）再決定怎麼改。
  CPU 的路徑餘裕很小，NPU 變大就可能讓 CPU 的路徑不過（例如 D-cache → WB 的 load 路徑、EX 的 redirect）。
- 同一份程式碼每次 build 的 slack 會差約 ±0.3 ns，slack 很小時多 build 幾次確認。

---

## 7. Git 協作流程（新手版）

**原則：main 永遠是可以交的版本。** 自己的修改都在自己的 branch 上做，驗證完才進 main。

### 7.1 每天開始前：拿最新的 main

```bash
git checkout main
git pull                     # 把別人 push 的修改拿下來
```

### 7.2 開自己的 branch 做事

```bash
git checkout -b exp/你的名字-主題        # 例如 exp/paul-ln-fusion
# ……改程式……
git status                               # 看改了哪些檔案
git add 檔案1 檔案2                       # 一個一個指定，不要用 git add -A 或 git add .
git commit -m "做了什麼，結果（ms、時脈、slack）"
git push -u origin exp/你的名字-主題      # 推到 GitHub 自己的 branch（備份、給別人看）
```

**不要 commit 的東西：**
- `Platform/hw/srcs/sources_1/bd/` 底下的 `.bd`、`.xci`：Vivado 建置時會自動改寫，不是你改的。
  commit 前用 `git checkout -- Platform/hw/srcs/sources_1/bd` 還原。
- `Platform/build/` 底下的東西、bitstream、log（已在 `.gitignore`）。

### 7.3 驗證通過、要進 main 的時候（只由負責 merge 的人做）

```bash
git checkout exp/你的名字-主題
git fetch origin
git merge origin/main          # 先把最新的 main 合進來；有衝突就解決
# ……重新驗證四項標準（別人的修改可能影響你的結果）……
git checkout main
git pull
git merge --ff-only exp/你的名字-主題
git push origin main
```

### 7.4 禁止事項

- **`git push --force`（force push）**：會用你電腦上的版本硬蓋掉 GitHub 上的，別人 push 的修改會消失。
  push 被拒絕時，先 `git pull` 再 push。
- 直接在 main 上改還沒驗證的東西。
- 12/24 10:00 之後 commit 到 main。

---

## 8. 做一輪優化的完整步驟

以「把 residual ADD 和 LayerNorm 融合」為例：

1. **先看整體時間花在哪（每一輪都要做）**：用**目前的 main** 在板子上跑一次 profile（第 6.1 節），
   看每個 op 的 cycles 和佔比，以及 `cycles` 減掉 `npu`、`cache` 後剩下的 CPU 時間：
   ```bash
   DEFS="-DOP_PROFILE -DMODEL_SAMPLE_LIMIT=2" UNTIL="npu_ln calls" bash tools/board/run_eval.sh prof_main
   grep PROF ../logs/runs/final_prof_main.log
   ```
   - 時間：已有 bitstream 約 4–5 分鐘（編譯軟體約 2 分鐘、燒錄上傳跑 2 筆約 2.5 分鐘）。
     沒有 `Platform/build/out.bit`，或上次建完之後 main 改過 `Platform/hw/`，要先
     `bash tools/hw_build_only.sh`（約 12–25 分鐘）。只改軟體或文件時同一個 bitstream 可以一直用。
   - 依這份 profile 選題目、估算能省多少（省下的 cycles ÷ TOTAL），**不要用文件裡舊版本的數字**：
     每合進一輪 main，時間分佈就會變（例如 LayerNorm 從 666 ms 版的 25% 降到 674 ms 版的 22%）。
   - 要優化的 op 裡面還分好幾步時（例如 LayerNorm），先用 `Platform/sw/project/step_profiler.h`
     在那個 kernel 加分段計時（`STEP_BEGIN` / `STEP_MARK` / `STEP_END`，只在 `-DSTEP_PROFILE` 時編譯，
     預設 build 不變），量出每一步的 cycles、NPU、cache，再決定改哪一步。`layer_norm.cc` 已經有 10 段計時，
     用法照它。**另外跑一次**（每行 `[STEP]` 是在 op 裡面印的，和 `OP_PROFILE` 一起開時該 op 的 `[PROF]` 數字會被灌大）：
     ```bash
     DEFS="-DSTEP_PROFILE -DMODEL_SAMPLE_LIMIT=2" UNTIL="Total PASS" bash tools/board/run_eval.sh steps_main
     tr -d '\r' < ../logs/runs/final_steps_main.log | awk -f tools/board/step_sum.awk -v tag=LN -v sample=1 -v group=R \
       -v names="add_rowsum mean_m sqd_rowsum mean_r dedup rg ms t xs y"
     ```
   - 把這份 profile 的重點（TOTAL、前幾名 op、選題理由與預估收益）寫進這一輪的 `NOTES.md` 紀錄。
2. **先查紀錄**：在 `NOTES.md` 搜尋相關關鍵字，看有沒有人試過、為什麼失敗。
3. **開 branch**：`git checkout main && git pull && git checkout -b exp/xxx-add-ln`。
4. **先在 PC 上驗證正確性**（快）：改軟體或 C model，跑 `tools/host_sim`（5 筆）和
   `compare_models.sh 100`（隨機輸入），要 IDENTICAL。改 RTL 的話跑 `tools/hw_sim/run.sh 0` 和 `run.sh 1`。
5. **上板量時間**：有改硬體就先 `make prog`，然後 `tools/board/run_eval.sh <name>`，看 5/5 PASS 和 `Time (...): N ms`。
   比目前 main 慢就放棄（也要記錄在 NOTES.md）。
6. **乾淨 clone 驗證 timing**（有改硬體才需要）：先 commit，再
   ```bash
   git clone -b exp/xxx-add-ln ~/路徑/AAML-2026-Project ~/clean_check
   cd ~/clean_check && tools/hw_build_only.sh
   grep -A3 'WNS(ns)' Platform/build/reports/post_route_timing_summary.rpt | head -4
   ```
   WNS、WHS 都要 ≥ 0。用這個 `Platform/build/out.bit` 再跑一次 `run_eval.sh`（設 `BIT=...`）。
7. **依改動類型的額外檢查**（第 5 節）。
8. **記錄**：在 `NOTES.md` 加一列（做了什麼、cycles、ms、時脈、WNS、結果），成功或失敗都要寫。
9. **進 main**：照第 7.3 節。commit 訊息寫清楚改了什麼、ms、時脈、slack。

---

## 9. 能改／不能改

完整表格在 `CLAUDE.md`，助教的原話在 [`TA_QA.md`](TA_QA.md)，摘要：

- **可以**：`NPU.v`、`npu_*.v`、CPU 微架構（不能動 `mcycle` 等效能計數器）、`Platform/sw/project/*`、
  `Platform/sw/tflm_patches/**`、`project.mk`、`linker.ld`、`platform_config.h` 的時脈（5 MHz 的倍數）、
  `tools/`、`docs/`、`README.md`、`NOTES.md`。
- **不能**：`build_SoC.tcl`、`.xdc`、AXI 介面與 memory map、`tflite-micro/` 底下任何檔案
  （要改就複製到 `tflm_patches/`）、另開 NPU clock domain、改評分流程（`make prog`、`make run`、選單 `t`、golden 檢查）。
- block design 只能多加非 AXI 的 coherence port（已經有了，不用再動）。
- 輸出要對**任何輸入**都 bit-exact，不能只對 5 筆 sample 調。hidden test 長度 125，mask 是前段連續 1、後面全 0。
- 助教允許：依輸入或量化參數動態跳過、op 融合、Prepare 階段預先計算（要寫在 README）、離線改寫模型、
  最後一層只算 [CLS] 列。

---

## 10. 檔案地圖

| 路徑 | 內容 |
|---|---|
| `Platform/hw/srcs/NPU.v` | NPU 頂層：設定暫存器、CUSTOM-0 指令解碼、三個引擎的切換、coherence 線 |
| `Platform/hw/srcs/npu_gemm.v`、`npu_ram.v` | GEMM 引擎（200 DSP，FC 一個 DSP 算兩個 channel）、BRAM 與 DSP 包裝 |
| `Platform/hw/srcs/npu_ewise.v`、`npu_requant.v` | EWISE 引擎（查表、每列加總、4 lanes）、requantize |
| `Platform/hw/srcs/npu_rowop.v` | ROWOP 引擎（softmax、列總和） |
| `Platform/hw/srcs/npu_axi_rd.v`、`npu_axi_wr.v` | NPU 讀寫 DDR（AXI burst、寫入合併、發 coherence 請求） |
| `Platform/hw/srcs/sources_1/imports/` | CPU（`dcache_pro.v`、`Backend_top.v`、`Exec.v` 等；改了什麼見 README） |
| `Platform/sw/project/npu.h` | **NPU 的規格**：暫存器、每個 op 的精確算法 |
| `Platform/sw/project/npu.cc`、`npu_tflm.cc` | NPU driver、cache 維護、給 kernel 用的介面（`npu_gemm`、`npu_binary_int8` 等） |
| `Platform/sw/project/layer_norm.cc`、`uniform_attn.cc`、`attn_pre.cc`、`head_bmm.cc` | 自訂 fused op |
| `Platform/sw/project/fast_softmax.cc`、`fast_reduce.cc` | SOFTMAX、MEAN 的快速版本 |
| `Platform/sw/project/op_params.cc` | 從 TFLM 原本的函式算出被融合掉的 op 的參數 |
| `Platform/sw/project/tflm_ops.cc` | 註冊自訂 op |
| `Platform/sw/project/op_profiler.cc` | `-DOP_PROFILE` 的每個 op 計時 |
| `Platform/sw/project/step_profiler.h`、`tools/board/step_sum.awk` | `-DSTEP_PROFILE` 時 kernel 內的分段計時（印 `[STEP]`）與統計 |
| `Platform/sw/tflm_patches/` | 改過的 TFLM 檔案（`fully_connected.h`、`batch_matmul.h` 等），build 時蓋過原版 |
| `Platform/sw/runtime/linker.ld` | 記憶體配置（熱點程式放一起、arena 固定位址） |
| `Platform/sw/project.mk` | 編譯設定（arena 大小、模型檔） |
| `Platform/sw/app/platform_config.h` | `PLATFORM_CLOCK_HZ`（時脈） |
| `Platform/sw/models/bert_medium_int8_fold.tflite` | 改寫後的模型（`tools/model_rewrite/run.sh` 產生） |
| `tools/model_rewrite/` | 模型改寫工具（每個 pass 一個檔案，見其中的 README） |
| `tools/host_sim/` | 在 PC 上跑整個推論（NPU 用 C model 模擬） |
| `tools/hw_sim/` | NPU 的 RTL testbench |
| `tools/board/` | 板子工具：`run_eval.sh`、`rerun_test.sh`、`cpu_stress/`、`run_board.py`（底層：燒錄、上傳、按鍵） |

---

## 11. 簡報素材

**時間與規定：** 2026/12/24 10:10，每組最多 5 分鐘，**每個人講自己負責的部分**。
規定內容：分工表、加速了哪些項目、軟體 profiling 策略與硬體架構、NPU 與 kernel 的優化、
評估（accuracy、latency、HW utilization）。

**建議大綱（3 人、約 5 張投影片，依實際分工調整）：**

| 投影片 | 內容 | 數據來源 |
|---|---|---|
| 1. 分工與成果 | 分工表；5/5 PASS、272 ms（baseline 約 4,049 s）、105 MHz、WNS +0.136 ns | 第 0 節 |
| 2. Profiling 與系統架構 | 怎麼找瓶頸（`OP_PROFILE` 每個 op 的 cycles）；第 2 節的架構圖 | 第 2、6 節 |
| 3. NPU 硬體 | GEMM（一個 DSP 算兩個 channel）、EWISE（查表）、ROWOP（softmax）、硬體 cache coherence、CPU 時序修正到 105 MHz、CPU 與 NPU 重疊 | 第 2 節、README |
| 4. 軟體與模型優化 | 模型改寫 358 → 71 個 op、uniform attention、LayerNorm 融合（含 residual ADD）、只算 [CLS] 列、Prepare 預先算表 | 第 3 節 |
| 5. 評估 | 正確性、latency 演進表、資源用量表、目前的 profile | 本節以下的表格 |

**加速的項目：** FULLY_CONNECTED、BATCH_MATMUL（GEMM 引擎）；ADD、SUB、MUL、SQUARED_DIFFERENCE、
GATHER 複製（EWISE 引擎）；SOFTMAX、MEAN（ROWOP 引擎）；LayerNorm（連同前面的 residual ADD）整個融合成一個 op；attention
前處理融合；6/8 層 attention 偵測為 uniform 後省掉 Q/K 投影與 softmax；最後一層只算 [CLS] 列。

**Latency 演進（每筆 inference 的 cycles，`public_test_0`；完整表格在 NPU_DESIGN.md 開頭）：**

| 版本 | Cycles / inference |
|---|---|
| Baseline（原始軟體） | 52.7 G |
| GEMM 引擎 | 2.05 G |
| + EWISE 引擎 | 156 M |
| + ROWOP 引擎 | 59 M |
| + 硬體 cache coherence | 40.5 M |
| + 模型改寫、融合、uniform attention | 20.6 M |
| + 融合 LayerNorm、時脈 70 → 100 MHz 的 CPU 時序修正 | 19.4 M |
| + 一個 DSP 算兩個 FC channel | 13.4 M |
| + EWISE 每列加總（LayerNorm） | 12.9 M |
| 改 95 MHz（為了時序餘裕） | 12.9 M（5 筆 674 ms） |
| + Residual ADD 併入 LayerNorm | 12.5 M（5 筆 657 ms） |
| + 軟體開銷、softmax 併入 ATTN_PRE、EWISE 列只讀一次 | 11.7 M（5 筆 618 ms） |
| + EWISE 融合 LayerNorm 前段、B 列重用 | 11.2 M（5 筆 591 ms） |
| + EWISE chain（LayerNorm xs + y）、D-cache 時序修正 | 10.8 M（5 筆 570 ms） |
| + Q/K/V 共用輸入（GEMM `X_KEEP`）、LayerNorm `β − m·rg` chain、dedup 加速 | 10.6 M（5 筆 557 ms） |
| + LayerNorm 輸出直接寫進 GEMM 的 X bank（EWISE `X_BANK`） | 10.4 M（5 筆 545 ms） |
| + FFN 1 輸出寫進 X bank 區域 A，FFN 2 不讀 X（GEMM `Y_XBANK`） | 9.9 M（5 筆 521 ms） |
| + LayerNorm row dedup 改由 NPU 做（EWISE `LN_DEDUP`） | 9.6 M（5 筆 507 ms） |
| + ROWOP 兩列重疊（SUM 與 RECIP / OUT 同時） | 9.5 M（5 筆 504 ms） |
| + HEAD_BMM 載入與計算重疊、寫回合成整條 line（GEMM `P_OUTER`，95 MHz） | 9.5 M（5 筆 499 ms） |
| + CPU／NPU 時序修正到 105 MHz、CPU 與 NPU 重疊、ROWOP RECIP 重疊（round 50–63） | 9.2 M（5 筆 437 ms） |
| + LayerNorm 引擎 `npu_ln.v`、FFN 2 跳過欄、固定 head 跳過、參考列（round 64） | 6.0 M（5 筆 285 ms） |
| + NO_Y、寫入 burst 最長 512 bytes（round 66，目前 main） | 5.7 M（5 筆 272 ms） |

**Paul 負責的部分（分支 `exp/105mhz`，round 50–63，2026-12-14～12-19）：**

出發點是先在板子上量 main（round 49）的 profile。FC 佔 74.6%，大的 FC 已經達到 DSP 運算下限的
97–99%；NPU 忙碌的時間佔每筆的 96%。DSP 已經 240/240 用滿，NPU 很難再加運算單元，所以剩下兩條路：

- **拉高時脈。** cycles 不變，時間就直接變短。
- **讓 CPU 和 NPU 同時工作。** 把 NPU 閒著等 CPU 的時間補起來。

每一輪都先從乾淨 clone build，看 timing report 裡最差的路徑，再決定改哪裡。另外寫了 NPU launch
tracer（`-DNPU_TRACE`、`tools/board/npu_trace.py`）：它把每次 NPU launch 的 cycles 依 node、引擎、大小
分類，再和運算量、讀取頻寬算出的下限比較，用來找還能省的地方。

| Round | 做了什麼 | 5 筆總時間 | 時脈 / WNS |
|---|---|---|---|
| main（起點） | — | 499 ms | 95 MHz / +0.119 ns |
| 50 | CPU 時序：分支比較結果不再接 EX 清除（下一拍用 `kill_i` 變 bubble）、ALU 運算元一層 mux；NPU 兩條路徑先存一拍 | 475 ms | 100 MHz / +0.159 ns |
| 52、52b | CPU／NPU 重疊：NPU launch 在 START 後就返回，CPU 先做下一個 op 的準備，要用結果時才 WAIT | 467 ms | 100 MHz |
| 53 | CPU 執行中 NPU 也能讓 D-cache 失效（原本只能在 WAIT 時），NPU 寫入不再等 CPU | 463 ms | 100 MHz / +0.048 ns |
| 55 | ROWOP：下一列的倒數（RECIP）和這一列的輸出重疊，ATTN_PRE 每次 110.9 K → 81.7 K cycles | — | — |
| 56、57 | 105 MHz 時序：除法器每步拆兩拍、EX redirect PC 分開存、RAS、D-cache FSM one-hot、LSU queue、NPU 指令先存一拍 | 438 ms | 105 MHz / +0.022 ns |
| 60 | LayerNorm：fused launch 執行時先建好下一個 launch | **437 ms** | 105 MHz / +0.022 ns |
| 63 | NPU 的暫存器寫入回傳 `rs1 + rs2 + funct7`（和模板 stub 相同），Lab 選單 `a` 的 NPU stub 測試從 FAIL 變 PASS | 437 ms | 105 MHz / +0.075 ns |

結果：5/5 PASS，45,946,169 cycles、437 ms，比 main 快 12.4%。乾淨 clone 的 WNS 是 +0.075 ns、
WHS 是 +0.005 ns；LUT 56.4 K（89%）、BRAM 131.5/135、DSP 240/240。驗證項目：`compare_models` 100 筆隨機輸入
IDENTICAL、RERUN_OK、STRESS_MATCH、hw_sim 167/167。

試過但沒留下來的（原因都在 NOTES）：

| Round | 做法 | 沒留下的原因 |
|---|---|---|
| 51 | 編譯參數 | 差異都在 ±1% 雜訊內 |
| 54 | M = 1 的 FC 分一部分給 CPU 算 | CPU 每個 MAC 約 14 cycles，反而慢 |
| 57b | D-cache tag index 複製四份 | WNS −0.051 ns |
| 58、59 | 量 ATTN_PRE、LayerNorm 的等待時間（只量測） | 後者促成了 round 60 |
| 61 | EWISE LUT 預載 | LayerNorm 省 24 K，但搶走 FC 的讀取頻寬，淨效益約 0；WNS −0.065 ns |
| — | 110 MHz | 約 60 條路徑的 slack 不到 0.433 ns，做不到 |

**HW utilization（95 MHz 交件版 round 49，post-route）：**

| | LUT | FF | BRAM tile | DSP |
|---|---|---|---|---|
| 整個設計 | 57,252 / 63,400（90%） | 55,202（44%） | 131.5 / 135（97%） | 240 / 240（100%） |
| NPU 合計 | 28,478 | 24,293 | 97 RAMB36 + 31 RAMB18 | 236 |
| └ GEMM | 16,014 | 16,598 | 93 + 25 | 208 |
| └ EWISE | 7,340 | 4,361 | 4 + 4 | 20 |
| └ ROWOP | 3,309 | 1,692 | 0 + 2 | 8 |
| └ AXI 讀/寫 | 475 / 499 | 346 / 481 | 0 | 0 |

**Profile（499 ms 交件版 = round 49、sample 1，9.43 M cycles；`OP_PROFILE`，log `logs/runs/final_prof_r49.log`；除了 HEAD_BMM，各 op 和 504 ms 版（round 48）相差不到 0.1%）：**

| Op | Cycles | 佔比 | 說明 |
|---|---|---|---|
| FULLY_CONNECTED（38 次） | 7.04 M | 75% | NPU 6.92 M；M = 125 的層到了 400 MAC/cycle 的 96–99%，M = 1 的層卡在讀 W 的頻寬（約 3.9 B/cycle），見下表 |
| AAML_LAYER_NORM（17 次，含 residual ADD） | 1.57 M | 17% | NPU 1.38 M、cache 0.05 M、CPU 約 0.14 M（MEAN tail、driver；dedup 從 round 47 起在 NPU 上，521 ms 版是 1.81 M、CPU 0.33 M） |
| AAML_HEAD_BMM（4 次） | 0.36 M | 3.8% | NPU 0.34 M；round 49 起 X 邊載邊算、輸出整條 line 寫回（0.45 → 0.36 M）；Q·Kᵀ 仍受 requant 每 cycle 2 個值限制 |
| AAML_ATTN_PRE（2 次，含 softmax） | 0.23 M | 2.4% | NPU 0.22 M；SOFTMAX 已併進來（ROWOP 輸入 remap）；round 48 讓 ROWOP 兩列重疊，0.30 → 0.23 M |
| AAML_UNIFORM_ATTN（6 次） | 0.17 M | 1.8% | NPU 0.15 M：12 個 1×125×256 的 GEMM（W 轉置），每個約 13.5 K：讀 V 的 32 KB 約 8.2 K、讀完才開始的計算約 4 K、driver 與 cache 約 1 K（NOTES Findings 2026-12-14） |
| 其他（GATHER、STRIDED_SLICE、TANH、DEQUANTIZE） | 0.07 M | 0.7% | |

NPU 忙碌的時間佔 96%（9.04 M / 9.43 M），cache 維護 0.09 M，純 CPU 約 0.30 M。

FULLY_CONNECTED 依形狀分（每筆的 NPU cycles，GEMM trace `logs/runs/final_gdbg_r45.log`；round 47 沒改 GEMM，FC 合計和 521 ms 版相同（7.04 M），所以沿用；「參考」：M = 125 是 M·K·N / 400 的純計算量，M = 1 是讀 W 的實際速率）：

| 形狀（M×K×N） | 是哪一層 | 次數 | 每次 | 合計 | 參考 |
|---|---|---|---|---|---|
| 125×2048×512 | FFN 2（X_KEEP，X 在區域 A） | 7 | 337 K | 2.36 M | 328 K |
| 125×512×2048 | FFN 1（X_KEEP，X 在區域 B） | 7 | 332 K | 2.33 M | 328 K |
| 125×512×512 | Q / K / V（X_KEEP） | 12 | 85 K | 1.02 M | 82 K |
| 125×512×512 | 兩個非 uniform 層的 attention 輸出（從記憶體讀 X） | 2 | 101 K | 0.20 M | 82 K |
| 1×512×512 | uniform 層的 attention 輸出、pooler | 7 | 68 K | 0.47 M | W 256 KB，3.9 B/cycle |
| 1×512×2048、1×2048×512 | 最後一層（[CLS]）的 FFN | 2 | 266 K | 0.53 M | W 1 MB，3.9 B/cycle |

**Accuracy：** 5 筆 golden 全部和參考輸出一模一樣（bit-exact，不只是在 0.01% 內）。
改寫後的模型和原始模型在 100–200 筆隨機輸入上逐 byte 相同（`compare_models.sh`）。

---

## 12. 還可以做的優化

由我估計，**都還沒驗證**。開始前先在 NOTES.md 搜尋，看有沒有相關紀錄。

| 想法 | 預估 | 難度／風險 | 從哪裡下手 |
|---|---|---|---|
| ~~Residual ADD 和下一個 LayerNorm 融合~~ | **已完成**（NOTES.md round 30，674 → 657 ms，−2.5%） | | |
| ~~LayerNorm 的 EWISE pass 合併或減少寫回~~ | **大致完成**（round 35–39：前段 ADD + m + SQD 列總和一次、中段 `β − m·rg` 一次、後段 xs + y 一次、dedup 加速，657 → 557 ms 的大部分）；dedup 在 round 47 移進 NPU（521 → 507 ms，LayerNorm R = 125 每次 118 K → 104 K cycles，CPU 21 K → 10 K）；剩 `rg` 一個小 pass 與 MEAN tail、driver（每次 launch 的軟體固定開銷量過只能省 0.1–0.3%，決定不做） | | `layer_norm.cc`、`npu_ewise.v` |
| ~~LayerNorm 後面那個 FC 不再從 DDR 讀 X~~ | **已完成**（round 41，557 → 545 ms，−2.1%）：LayerNorm 最後一次 launch 把 y 同時寫進 GEMM 的 X bank | | `npu_ewise.v`、`npu_gemm.v`、`layer_norm.cc` |
| GEMM 讀 X 時就先算第一組 channel | ≤ 0.3%（round 45 之後 M = 125 又要讀 X 的 FC 每筆只剩 2 個，attention 輸出，每個比 X_KEEP 多約 16 K cycles；不值得做） | 中：GEMM 排程要改 | `npu_gemm.v` |
| ~~HEAD_BMM 的寫回與載入~~ | **已完成**（round 49，504 → 499 ms，−1.0%；GEMM `P_OUTER`：先載整個 W、X 邊載邊算、輸出經 bias bank 按列讀回並對齊成整條 line 寫出；HEAD_BMM 每筆 445 K → 358 K cycles）。原本的拆解：Q·Kᵀ 每次 15.5 K，卡在每個 8-byte segment 各自寫回；P·V 每次 12.1 K，一半是載入。Q·Kᵀ 現在受 requant 每 cycle 2 個值限制（DSP 已滿） | | `npu_gemm.v`、`npu.cc` |
| ~~ROWOP（ATTN_PRE 的 softmax）SUM 和 OUT 重疊~~ | **已完成**（round 48，507 → 504 ms，−0.7%；每列約 145 → 111 cycles，ATTN_PRE 296 K → 228 K / 筆）。剩下 RECIP 和 OUT 重疊：約再省 50 K / 筆（約 0.5%） | RECIP 要自己的 32×32 乘法器，但 DSP 已用滿（240/240） | `npu_rowop.v` |
| ~~FFN（FC 512→2048 → FC 2048→512）中間結果留在晶片上~~ | **已完成**（round 45，545 → 521 ms，−4.4%；FFN 2 每次 401 K → 337 K cycles；BRAM 106 → 131）。以下是當初的估計：約 5%（估計，每筆約 0.5 M：FFN 2 讀 256 KB X 的 73 K × 7 層；545 → 約 518 ms；先重新 profile main） | 高：FFN 1 的輸出剛好塞滿 X bank，但 FFN 1 自己的 X（64 KB）要另外放，25 列各一個 RAMB36 要 25 tile。round 43 縮小 buffer 後剩 29 tile，放得下（BRAM 約 97%），讀 X 的方式不用改；另一種是每 4 列共用一組 BRAM（約 16 tile，但要改讀取時序）。round 42 已先拉開 X bank → DSP 與 GEMM drain 的時序；目前最差是 GEMM `c_waddr` → W bank（+0.141 ns），也要先處理。細節見 NOTES.md「Findings 2026-12-13」 | `npu_gemm.v`、`npu_ewise.v`、`npu.cc`、`layer_norm.cc` |
| UNIFORM_ATTN 的計算與讀 V 重疊、少一次 launch | 最多約 0.7%（每筆：計算 4 K × 12 = 48 K 和讀 V 重疊；driver、cache 與第二次 launch 約 18 K；拆解見 NOTES Findings 2026-12-14） | 高：轉置模式每一組都要等 V 的全部 125 列（每列含所有組），要改成邊收邊累加；N = 512 一次做超過轉置 W buffer（1,024 words）。讀 V 的 64 KB 省不掉 | `npu_gemm.v`、`uniform_attn.cc` |
| LayerNorm 的 x 留在晶片上（X bank），最後一步不從 DDR 讀 | **量過，不做**：最多約 0.7%（每次最多省 4.4 K × 16 次，只有 rg 列常換的呼叫會省到；拆解見 NOTES Findings 2026-12-14 LayerNorm） | 高：EWISE 要新增從 X bank 讀的路徑，還要找 X bank 空間 | `npu_ewise.v`、`layer_norm.cc` |
| EWISE chain／`LN_FUSE` 兩步同一 cycle 一起發 | 約 1–2%（估計：LayerNorm 最後一步現在每次約 36–50 K，其中兩步共用一個發射口，下限 32 K；改成同時發可降到受寫入限制的約 29 K，第一步可能也能降，未量） | 高：要多 4 條 requant（約 16 個 DSP），但 DSP 已 240/240；改用 LUT 乘法器，LUT 會從 90% 升到 95% 以上。屬架構取捨，先問使用者 | `npu_ewise.v` |
| 回到 100 MHz | 約 5%（499 → 約 474 ms） | 高：上次（round 27）slack 只有 +0.031 ns，之後 NPU 變大（LUT 89%、BRAM 97%），95 MHz 的 WNS 只剩 +0.119 ns，要多次乾淨 clone build 都有明顯餘裕 | `platform_config.h`，可能要再修 CPU 時序 |
| CPU 在 NPU 運算時同時做別的事（非同步） | 不確定 | 高：牽涉 coherence 的時機（目前 coherence 只在 CPU 等待時進行） | `NPU.v`、`npu.cc` |

FC 已經接近上限（第 11 節的表）：M = 125 的層到了 DSP 計算量的 96–99%（DSP 240/240），M = 1 的層到了讀 W 的頻寬（AXI 寬度不能改），再快主要只能靠提高時脈。

做任何優化都照第 8 節的步驟，失敗也要記在 NOTES.md。

---

## 13. 踩過的坑與常見問題

- **WNS 一定要看乾淨 clone 建的**，開發目錄的數字不準（第 5 節）。
- **D-cache 的 valid/dirty 原本沒有 reset**（課程原碼）：第二次 `make run` 會把上一個程式的髒資料
  寫回蓋掉新程式。已經用開機時清除一次（`dcache_pro.v` 的 `INIT` 狀態）修好，**不要拿掉**。
- **不要 commit Vivado 改寫的 bd/.xci 檔**（第 7.2 節）。
- WSL 下開 UART 有時不會觸發 reset（看不到 `SYNC`），是電腦端的問題，重跑一次即可。
- **程式碼擺放會影響 I-cache**：無關的修改可能讓總時間變動 ±1%。比較兩個版本時看 sample 1–4；
  新增每個 node 都會跑的 kernel 時，把它加進 `linker.ld` 的熱點清單。
- 新的 kernel 會讀寫 NPU 用到的 buffer 時，注意 cache coherence（第 3 節、NPU_DESIGN.md 第 4 節）。
- 改了 RTL 就在 `tools/hw_sim/gen_tests.cc` 加 case；改了 op 語意就同步改 `tools/host_sim/npu_model.cc`。
- `make prog` / `make run` 會 `killall vivado`，會殺掉同一台電腦上正在跑的其他 Vivado build。
- DSP 已經用到 240/240，加新的乘法器要從現有的挪。
- **截止時間 2026/12/24 10:00 之後不要再 commit 到 main**（以 main 最後一個 commit 的時間為準）。
