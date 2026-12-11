# 交接說明（給組員）

這份是接手用的入口：目前做到哪、怎麼建置與驗證、哪些檔案能改、簡報要用的數據、
還能往哪裡優化。細節設計在 [`NPU_DESIGN.md`](NPU_DESIGN.md)，每一輪實驗（含失敗）
在 [`../NOTES.md`](../NOTES.md)，規則在 [`../CLAUDE.md`](../CLAUDE.md)，給助教的
說明在 [`../README.md`](../README.md)。

## 0. 先看這裡：做到哪、接下來做什麼

### 現在做到哪（2026-12-11）

**拿到 BASIC 80 分的條件都已經滿足，main 就是可以直接交的版本。** 優化暫停，正在交接。

| BASIC 條件（任一項不過就 0 分） | 狀態 |
|---|---|
| batch_matmul、fully_connected 有硬體加速 | ✅ NPU 的 GEMM 引擎（`batch_matmul.h`、`fully_connected.h`、`NPU.v`） |
| 效能 ≥ baseline | ✅ 674 ms，baseline 約 4,049 s（快約 6,000 倍） |
| 所有輸出驗證通過（hidden test 誤差 0.01%） | ✅ 5/5 bit-exact；改寫後的模型在 100–200 筆隨機輸入上和原模型逐 byte 相同 |
| 時脈是 5 MHz 的倍數 | ✅ 95 MHz |
| slack 不為負 | ✅ WNS +0.267 ns、WHS +0.007 ns（乾淨 clone） |
| 自訂模型/memory layout 要在 README 說明並上傳 | ✅ README 開頭已說明，`.tflite` 已 commit |

另外也驗證過：燒一次連跑 4 次 `make run` 都 PASS、CPU 壓力測試通過、從 GitHub clone
建出的程式和板子上測過的逐 byte 相同。

**進度歷程（5 筆總時間）：**

| 日期 | 版本 | 時間 |
|---|---|---|
| 12/09 | GEMM + EWISE + ROWOP 三個引擎，65 MHz | 3,611 ms |
| 12/09 | 硬體 cache coherence、模型改寫、attention 融合，70 → 80 MHz | 1,322 ms |
| 12/10 | 融合 LayerNorm、NPU 寫入合併，80 → 100 MHz、4-lane EWISE | 950 ms |
| 12/11 | 一個 DSP 算兩個 FC channel | 666 ms |
| 12/11 | EWISE 每列加總、修正 D-cache 連跑當機、改 95 MHz 留餘裕（**目前 main**） | **674 ms** |

LAT_rank（最多 20 分）看各組 latency 排名；再優化就是為了這部分。

### 接下來要做的事（截止 2026/12/24 10:00）

| # | 事項 | 誰 | 必要？ |
|---|---|---|---|
| 1 | 接受 GitHub 邀請 → clone → 照第 3 節跑出 5/5 PASS、約 674 ms，確認環境沒問題 | 每個人 | 必要 |
| 2 | 講定：誰負責 merge main 和最後交件（建議只有一個人 merge main） | 全組 | 必要 |
| 3 | 認領簡報段落、做投影片（規定內容和現成數據在第 6 節） | 每個人 | 必要 |
| 4 | README 補上組別、組員姓名與學號 | 負責交件的人 | 建議 |
| 5 | 繼續優化（點子在第 7 節）：開 `exp/<名字>` branch，四項標準全過且比 main 快才 merge | 有興趣的人 | 可選 |
| 6 | 在 Discord 問助教「轉換後的 .h 沒 commit（190 MB，由 Makefile 從 .tflite 產生）可不可以」 | 任一人 | 可選 |
| 7 | 12/24 10:00 前在 E3 交 repo 連結和投影片（每組一份）；main 最後一個 commit 要在這之前 | repo 擁有者 | 必要 |
| 8 | 12/24 10:00 一過，把 repo 改成 Public（沒公開會 0 分） | repo 擁有者 | 必要 |
| 9 | 12/24 10:10 簡報，每組最多 5 分鐘，每人講自己的部分 | 全組 | 必要 |

用 Claude Code 等 AI 助理的話：repo 根目錄的 `CLAUDE.md` 會被自動讀取，裡面有全部規則和踩過的坑。
第一次可以這樣開頭：「先讀 CLAUDE.md、docs/HANDOFF.md 和 NOTES.md 最後幾輪。我要負責＿＿＿。
先用中文說計畫和要動哪些檔案，等我確認再開始。」

## 1. 目前狀態（main）

| 項目 | 數值 |
|---|---|
| 正確性 | 5 / 5 golden PASS（輸出與 golden 完全一致，bit-exact） |
| Latency（5 筆總和） | **674 ms**（64,105,941 cycles） |
| Clock | 95 MHz（5 MHz 的倍數） |
| WNS | +0.267 ns（從乾淨 clone、未修改的 `build_SoC.tcl` 建出） |
| 對 baseline | baseline 263.17 G cycles @ 65 MHz ≈ 4,049 s → 約 6,000 倍 |
| 連續 `make run`（不重新 `make prog`） | A、A、B（換資料）、A 共 4 次都 5/5 PASS |

95 MHz 是刻意留的餘裕：設計在 100 MHz 也過（WNS +0.031 ns、643 ms），但每次
build 的 slack 會飄 ±0.3 ns，負 slack 會讓 BASIC 直接變 0，所以交 95 MHz。

## 2. 環境

- Vivado **2024.1**（和課程 template 相同）、`riscv64-unknown-elf-gcc` 10.1
  （課程提供的版本，放在 PATH）。
- Arty A7-100T。WSL 下用 `usbipd attach --wsl --busid <id>` 把板子接進來。
- 只能有一個程式開著 UART（`make run`、`screen`、`run_board.py` 不要同時開）。

## 3. 建置、執行、驗證

```
git clone <repo>; cd AAML-2026-Project/Platform
make prog        # 建 bitstream 並燒錄（約 13 分鐘），會印 WNS
make run         # 編軟體、JTAG 上傳、開 UART；選單按 t 跑 5 筆 golden
```

`Platform/sw/project.mk` 已經 commit（arena 8,000,000 bytes、改寫後的模型），
不用另外設定。其他常用流程（都在 repo 的 `tools/`）：

| 用途 | 指令 | 時間 |
|---|---|---|
| RTL testbench（44 個 case，隨機 AXI stall） | `tools/hw_sim/run.sh`、`STALL=1 tools/hw_sim/run.sh` | ~15 s |
| Host 模擬（NPU 的 C model 跑 5 筆） | `cd tools/host_sim && make -j16 && ./build/host_sim 5` | ~10 s |
| 改寫模型 vs 原始模型，隨機輸入比對 | `tools/host_sim/compare_models.sh 100` → 要印 IDENTICAL | ~2 min |
| 只建 bitstream 看 WNS（乾淨 clone） | `tools/hw_build_only.sh` | ~13 min |
| 板子上跑 5 筆（像助教那樣） | `tools/board/run_eval.sh <name>`；加 `DEFS="-DOP_PROFILE"` 會印每個 op 的 cycles | ~4 min |
| 燒一次、連跑 4 次 `make run`（A、A、B、A，B 是 5 筆資料倒序） | `tools/board/rerun_test.sh [name]` → 要印 `RERUN_OK` | ~25 min |
| CPU stress test（乘除法、各種寬度讀寫與 cache 換出、分支/遞迴，和 PC 算的答案比對） | `tools/board/cpu_stress/run.sh [name]` → 要印 `STRESS_MATCH` | ~5 min |

板子工具預設用 `Platform/build/out.bit`（`make prog` 產生的），要用別的 bitstream 就設
`BIT=...`；UART 不是 `/dev/ttyUSB1` 就設 `PORT=...`。bitstream 必須是從同一份程式碼建的。

**每一輪合格標準（四項都要過才可以 merge 進 main）：**

1. 板子上 5/5 PASS。
2. WNS ≥ 0，用**乾淨 clone** 建（開發中的工作目錄會重生 bd 檔，placement 不同，
   曾經開發目錄 +0.18 ns、乾淨 clone −0.43 ns）。
3. `PLATFORM_CLOCK_HZ` 是 5 MHz 的倍數。
4. 只動了允許的檔案：`git diff --stat upstream/main` 檢查。

**改了 CPU、cache、boot 或時脈的話，另外要跑：**

- `tools/board/rerun_test.sh`：助教可能燒一次就連跑好幾次（例如先 public 再 hidden test）。
  舊版 main 就有「第二次 `make run` 當機」的 bug（D-cache 留著上一個程式的髒資料），
  平常每次重燒錄是測不出來的。
- `tools/board/cpu_stress/run.sh`：CPU 改壞了某種指令組合時，BERT 可能剛好沒用到，
  golden 照樣 PASS，換了 hidden test 或改了程式才出錯。

只改 NPU 或軟體 kernel 的話，golden + `tools/hw_sim`（改 RTL 時）+ `compare_models.sh`
（改模型或 op 語意時）就夠了。

## 4. 能改／不能改（完整表格在 CLAUDE.md）

- 可以：`NPU.v`、`npu_*.v`、CPU 微架構（不能動 `mcycle`）、`Platform/sw/project/*`、
  `Platform/sw/tflm_patches/**`、`project.mk`、`linker.ld`、`platform_config.h` 的時脈、
  `tools/`、`docs/`。
- 不能：`build_SoC.tcl`、`.xdc`、AXI 介面與 memory map、`tflite-micro/` 底下任何檔案、
  另開 NPU clock domain、改評分流程（`make prog`、`make run`、選單 `t`、golden 檢查）。
- block design 只能多加非 AXI 的 coherence port（已經有了）。
- 輸出要對**任何輸入**都 bit-exact，不能只對 5 筆 sample。hidden test 長度 125，mask 是
  前段連續 1、後面全 0。

## 5. 檔案地圖

| 路徑 | 內容 |
|---|---|
| `Platform/hw/srcs/NPU.v` | NPU 頂層：32 個設定暫存器、CUSTOM-0 指令、三個引擎的仲裁 |
| `Platform/hw/srcs/npu_gemm.v`、`npu_ram.v` | GEMM 引擎（200 DSP，FC 一個 DSP 算兩個 channel） |
| `Platform/hw/srcs/npu_ewise.v`、`npu_requant.v` | Elementwise 引擎（ADD/SUB/MUL/SQD、LUT、每列加總），每 cycle 4 個元素 |
| `Platform/hw/srcs/npu_rowop.v` | ROWOP 引擎（softmax、MEAN 的列運算） |
| `Platform/hw/srcs/npu_axi_rd.v`、`npu_axi_wr.v` | NPU 直接讀寫 DDR |
| `Platform/hw/srcs/sources_1/imports/dcache_pro.v` 等 | CPU（為了時序與 coherence 改過的部分，README 逐檔列出） |
| `Platform/sw/project/npu.{h,cc}`、`npu_tflm.{h,cc}` | NPU driver、給 kernel 用的介面 |
| `Platform/sw/tflm_patches/` | 改過的 TFLM kernel（`batch_matmul.h`、`fully_connected.h` 等，呼叫 NPU） |
| `Platform/sw/project/layer_norm.cc`、`uniform_attn.cc`、`attn_pre.cc`、`head_bmm.cc` | 自訂 fused op |
| `Platform/sw/models/bert_medium_int8_fold.tflite` | 改寫後的模型（`tools/model_rewrite/run.sh` 產生） |
| `tools/hw_sim/`、`tools/host_sim/`、`tools/model_rewrite/` | RTL testbench、host 模擬、模型改寫 |
| `tools/board/` | 板子工具：`run_eval.sh`（5 筆評測）、`rerun_test.sh`（連跑 4 次）、`cpu_stress/`（CPU 壓力測試）、`run_board.py`（底層：燒錄、上傳、按鍵） |

## 6. 簡報素材

簡報 2026/12/24 10:10，每組最多 5 分鐘，**每個人講自己負責的部分**。規定內容：
分工表、加速了哪些 op、軟體 profiling 策略與硬體架構、NPU 與 kernel 的優化、
評估（accuracy、latency、HW utilization）。

**加速的項目：** FULLY_CONNECTED、BATCH_MATMUL（GEMM 引擎）；ADD、SUB、MUL、
SQUARED_DIFFERENCE、GATHER 複製（EWISE 引擎）；SOFTMAX、MEAN（ROWOP 引擎）；
LayerNorm 整個融合成一個 op；attention 前處理鏈融合；6/8 層 attention 偵測為
uniform 後直接省掉 Q/K 投影與 softmax；最後一層只算 [CLS] 列。

**Latency 演進（每筆 inference 的 cycles，`public_test_0`）：** 完整表格在
NPU_DESIGN.md 開頭。重點：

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

**HW utilization（95 MHz 版本，post-route）：**

| | LUT | FF | BRAM tile | DSP |
|---|---|---|---|---|
| 整個設計 | 50,933 / 63,400（80%） | 52,244（41%） | 108.5 / 135（80%） | 240 / 240（100%） |
| NPU 合計 | 22,433 | 21,339 | 77 RAMB36 + 25 RAMB18 | 236 |
| └ GEMM | 14,351 | 15,461 | 70 + 25 | 208 |
| └ EWISE | 3,497 | 2,909 | 6 | 20 |
| └ ROWOP | 2,960 | 1,579 | 1 | 8 |
| └ AXI 讀/寫 | 575 / 489 | 347 / 481 | 0 | 0 |

**Profile（666 ms 版本、sample 1，13.2 M cycles；之後 row sums 讓 LayerNorm 再少一些）：**

| Op | Cycles | 說明 |
|---|---|---|
| FULLY_CONNECTED | 7.83 M | 主要卡在讀 W、X（約 3.9 B/cycle） |
| AAML_LAYER_NORM（17 次） | 3.35 M | 每次 197 K，寫回 DDR 為主（約 2.5 B/cycle） |
| ADD（residual） | 0.66 M | |
| AAML_HEAD_BMM | 0.45 M | |
| SOFTMAX | 0.30 M | |
| AAML_UNIFORM_ATTN | 0.21 M | |
| AAML_ATTN_PRE | 0.20 M | |

**Accuracy：** 5 筆 golden 全部和參考輸出一模一樣。改寫後的模型和原始模型在 100–200 筆
隨機輸入上 byte-identical（`compare_models.sh`），hidden test 的容許誤差是 0.01%。

## 7. 還可以做的優化（由我估計，未驗證）

| 想法 | 預估 | 風險 |
|---|---|---|
| Residual ADD 和下一個 LayerNorm 融合，順便在 ADD 時算出 Σx | 約 2% | 低；EWISE row sums 已經有了 |
| FFN 融合（FC → GELU/requant → FC 不寫回中間結果） | 數 % | 中；GEMM 引擎要能接 EWISE 的輸出 |
| LayerNorm 的寫回：減少 pass 數或把 MUL/SUB/ADD 串成一個 pass | 最多約 10% | 中；要先確認所有 int8 運算順序不變 |
| 回到 100 MHz | 約 5% | 高；slack 只有 +0.03 ns，要多次乾淨 clone build 確認 |

做任何優化都照第 3 節的四項標準，開 `exp/<name>` branch，失敗也記在 NOTES.md。

## 8. 踩過的坑

- **CPU 改動先看乾淨 clone 的 WNS**，開發目錄的數字不準（見第 3 節）。
- **D-cache 的 valid/dirty 沒有 reset**（課程原碼）：第二次 `make run` 會把上一個程式的
  髒資料寫回蓋掉新映像。已經用開機後清除一次（`dcache_pro.v` 的 `INIT` 狀態）修好，
  不要拿掉。
- WSL 下開 UART 有時候沒有觸發 DTR reset（看不到 `SYNC`），是主機端的問題，重開一次即可。
- 程式碼擺放會影響 I-cache，無關的修改可能讓總時間變動 ±1%；比較版本時看 sample 1–4。
- 新的 kernel 會讀寫 NPU 用到的 buffer 時，注意 cache coherence（NPU_DESIGN.md 第 4 節）。
- 改了 RTL 就在 `tools/hw_sim/gen_tests.cc` 加 case；改了 op 語意就同步改
  `tools/host_sim/npu_model.cc`。
- 截止時間 2026/12/24 10:00 之後**不要再 commit 到 main**（以 main 最後一個 commit 時間為準）。
