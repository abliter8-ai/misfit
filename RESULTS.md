# Results

> **MISFIT** · Historical measurements and examples retain their original attribution. See the [ToRc source](https://github.com/Rendeverance/ToRc/tree/2fd4641a9eebc7d220362d248dda99dd83abcc96) and [current MISFIT guide](GUIDE.md).

How fast ToRc runs on real machines, measured with the same script and texts (the notes under the table list where
my own rows differ).

I'm building a table of the best result for each machine and model, with the settings that got it. Send me yours. Every result that comes in makes the defaults better for the next person with similar hardware.

## Measure your machine

1. Build ToRc and start the server with the settings you want measured ([GUIDE.md](GUIDE.md)). Give it enough context for the biggest prompt: 20480 covers everything up to 16k.
2. Close everything else. Another program taking even one core can cost you 10%.
3. Run the bench:

   ```
   node tools/bench/torc-bench.js 8080 --model "Qwen3.6-35B-A3B Q4_0" --settings "threads 12, CPU only" --name yourname
   ```

It sends the standard prompts (a short one, then 1k, 4k, 8k and 16k tokens), prints the speeds as it goes and adds one row per size to `torc-bench.csv`. Add `--sizes alice,1k,4k,8k,16k,32k` if you have the context for 32k.

The file holds the CPU, cores, RAM size and speed, GPU, NPU, OS and power plan, your settings, and the speeds. With ToRc it also keeps the settings the server ran with, so anyone with the same model can read them into the desktop app (Settings > Share settings). No host name, no paths, nothing else. Open it and look before you send it.

## Send it in

Open an issue called `Results: <your CPU>, <model>` and attach the CSV. If you ran Auto-tune, attach your tune file too (the JSON files under `%LOCALAPPDATA%\torc\tune` on Windows, `~/.cache/torc/tune` on Linux), and the settings file from Settings > Share settings > Save if you used the app: then I can see how your result was got.

Say in `--settings` anything that limits the machine: a power limit, a small case, a laptop on battery. A number without that is no use to anyone.

## What happens to it

The best row for each machine and model goes in the table below with your name on it if you gave one. The settings that won are what I'll start the autotuner from on similar hardware.

## How the numbers are taken

- Speeds are the server's own timings, in tokens a second. Read is the prompt, write is the reply.
- Each prompt is run once to warm up, then twice. The figure is the average of the two (the median, if you ask for more runs with `--runs`).
- Every prompt starts with a line that has the time in it, so no server can reuse a prompt it has already read.
- Replies are greedy, thinking off, 128 tokens.
- Read repeats to within a few percent. Write moves more, by several tokens a second from one reply to the next when drafts are on, so run it more than once before you compare two write figures.
- The prompts are fixed public domain texts in `tools/bench` (the openings of *Alice's Adventures in Wonderland* and *Pride and Prejudice*), so everyone reads the same thing.

The same script works against llama.cpp's server, so you can measure both on your machine and send both.

## The table

| Machine | Model | Settings | alice | 1k | 4k | 8k | 16k | 32k | By |
|---|---|---|---|---|---|---|---|---|---|
| 2 x Snapdragon X mini PC (32 GB each), USB4 link | Qwen3.6-35B-A3B Q4_0 | CPU + NPU + GPU on both | 352 / 52 | 378 / 59 | 406 / 54 | 370 / 55 | 310 / 40 | 229 / 30 | Rendeverance |
| 2 x Snapdragon X mini PC (32 GB each), USB4 link | Qwen3.6-35B-A3B Q4_0 | CPU only on both | 263 / 55 | 282 / 59 | 308 / 52 | 275 / 52 | 235 / 38 | 177 / 29 | Rendeverance |
| Snapdragon X mini PC (32 GB) | Qwen3.6-35B-A3B Q4_0 | CPU + NPU + GPU | 302 / 53 | 307 / 62 | 283 / 56 | 239 / 55 | 203 / 44 | 141 / 30 | Rendeverance |
| Snapdragon X mini PC (32 GB) | Qwen3.6-35B-A3B Q4_0 | CPU only | 169 / 54 | 173 / 63 | 156 / 53 | 134 / 56 | 117 / 38 | 96 / 29 | Rendeverance |
| Desktop, i5-12600K, 64 GB, RTX 3060 | Qwen3.6-35B-A3B Q4_0 | CPU + GPU attention on the 3060 | 192 / 39 | 197 / 41 | 183 / 43 | 170 / 51 | 161 / 27 | 147 / 22 | Rendeverance |
| Desktop, i5-12600K, 64 GB | Qwen3.6-35B-A3B Q4_0 | CPU only | 190 / 40 | 195 / 40 | 182 / 41 | 164 / 51 | 140 / 28 | 107 / 22 | Rendeverance |

Read / write, tokens a second.

Write depends on how predictable the reply is, because drafts are kept or thrown away, so treat it as a range: the
same machine and prompt can move by several tokens a second from one reply to the next. The desktop rows were run
with "Continue the story." after each text and the mini PC rows without, so compare their read columns, not their
write columns. At 16k and 32k a 128-token reply is too short to show what drafting gives: with 1,024-token replies
the desktop writes 33 at 16k and 27 at 32k. The mini PC rows at 32k already use 1,024-token replies.

---

## Snapdragon X Purwa 2-Box USB4 RDMA TP=2 (`node0` + `node1`): `NemoChonk-Nano 95B-A7B` FITQ 2.0 `1.90bpw-s125`

- **Build & zero-spill gate:** `cargo build --release -p torc-model --features gpu --bin torc-server --bin torc-run` with `CARGO_PROFILE_RELEASE_LTO=off CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16 CARGO_PROFILE_RELEASE_DEBUG=0` (`opt-level=3`, `TORC_RDMA_RAILS=2`, `GGML_HEXAGON_POWER_MODE=burst`). `scripts/check-fitq2-spills.py target/release/torc-server` verified **0 inner-loop FP/NEON register spills across all 98 audited ARM64 FITQ2 symbols** (`usdot_m1_code`, `usmmla_m2_code`, `usmmla_m4_code`, `usmmla_general_code`). All `48/48` non-ignored `torc-kernels` tests, `9/9` `nemochonk` tests, `3/3` `tp::tests`, `3/3` `markfile::tests`, and `model/tests/switches` passed.
- **Note on BreadChonk `-loaf`:** In the initial Wave 8 run, `think=off` speed was measured on the `1.90bpw-s125` pack directly (`27.6–33.3 tok/s`); BreadChonk v4.0 hybrid sidecar results are recorded in the 3-box `PP=3` section below.

### Hardware Roofline (`hwscan`) & Rank-0 Phase Breakdown (Arm 2 Plain Control)

Live `hwscan 0.1.18` on Snapdragon X `X1-26-100` (`node0`, `2026-12-27`, 1024 MiB buffer, NEON 4×128-bit loads, 2.94–2.95 GHz sustained all-core clock): **69.0 GB/s** (1T), **116.4 GB/s** (2T), **120.0 GB/s** (4T peak, min 119.5 / max 120.7), **114.8 GB/s** (8T). NVMe random reads via `torc-probe` on `nemochonk-fitq2-1p9-s125.torc` (`16 MiB` blocks, 16T): **27,492 MB/s**; `512 MiB` blocks, 4T: **20,082 MB/s**.

From `Arm 2` plain decode (`prose`, `28.00 tok/s`, `35.55 ms/tok` across 8 profiled phases, `8.60 ms/tok` RDMA wait across 5,415 syncs / 96 tok, `19.48 MB` wire):

| Decode Phase (Rank 0, `Smart` TP=2) | Active Data Read / Tok | Time (`ms/tok`) | Effective Bandwidth | % of `120.0 GB/s` Roof | Notes |
|---|---:|---:|---:|---:|---|
| `embed+hc+head` | `226.5 MB` | `3.31` | `68.4 GB/s` | `57.0%` | Includes rank-0 `Q4_K` `head_half` (131,072 rows) |
| `gdp_proj` | `766.7 MB` | `9.68` | `79.2 GB/s` | `66.0%` | 20 sharded + 12 replicated `Q4_K` GDP layers |
| `gdp_conv+rec` | stateful | `0.99` | compute | — | 8-core half-head GDP recurrence |
| `mqa_proj` | `67.1 MB` | `2.08` | `32.3 GB/s` | `26.9%` | Includes TP all-reduce wait on 8 MQA layers |
| `mqa_attn+idx` | KV/idx scan | `0.12` | compute | — | Int8 KV + `vdotq_s32` Lightning Indexer |
| `dense_ffn` | `169.9 MB` | `1.61` | `105.5 GB/s` | **`87.9%`** | 4 replicated `Q4_K` dense FFN layers (zero RDMA sync) |
| `moe_router+lat+sh` | `518.6 MB` | `11.98` | `43.3 GB/s` | `36.1%` | Absorbs `all_reduce_finish` RDMA wait across 28 layers |
| `moe_experts` | `469.4 MB` | `5.78` | `81.2 GB/s` | **`67.7%`** | ~88% prewarmed `Q4_K+KLAY` + ~12% FITQ2 (280 half-experts) |
| **Total plain decode (`Rank 0`)** | **`2,218.2 MB`** | **`35.55`** (`28.0 t/s`) | **`62.4 GB/s`** | **`52.0%`** | Subtracting `8.60 ms` RDMA wait: `82.3 GB/s` (`68.6%` roof) local compute/RAM |

48K cold prefill phase breakdown (`Arm 2`, `45,870 tok`, `175.80 s`, **`260.9 tok/s`**, `3.83 ms/tok`): `moe_experts` `1.34 ms/tok` (35.7%), `mqa_attn+idx` `0.70 ms/tok` (18.7%), `gdp_conv+rec` `0.52 ms/tok` (13.9%), `moe_router+lat+sh` `0.41 ms/tok` (10.9%), `gdp_proj` `0.37 ms/tok` (9.9%), `embed+hc+head` `0.21 ms/tok` (5.6%), `mqa_proj` `0.10 ms/tok` (2.7%), `dense_ffn` `0.10 ms/tok` (2.7%); `npu_calls=10,064`, `npu_busy=33.24 s`, `npu_wait=14.92 s`, `tp_syncs=2,522`, `wire=5,291.7 MB` (`Q8`), `tp_wait=11,785.5 ms` (`0.257 ms/tok`), `cpu_fb=0`.

### Wave 8 Final Multi-Arm Comparison (`128K` Context Champion vs Ablations)

| Arm / Configuration | Context | Prefill (`tok/s`) | Plain / Drafted Decode (`tok/s`) | Notes & Parity |
|---|---:|---:|---:|---|
| **Arm 1 Champion** (`MTP=3`, `SUFFIX=1`, `Q8` prefill wire, 2-rail RDMA, `MBUF=64,64`, `NPU_MAX_MB=1750`, 8,706 prewarm `Q4KLay`, USB4 IRQ→CPU7) | **131,072** | **262.7–267.6** (20–23K cold)<br>**257.4** (46K NIAH) | **36.1 prose / 45.5 code / 47.5 JSON**<br>**66.7–76.9** (22K task)<br>**60.0** (46K) / **52.4** (T2)<br>**27.6–33.3** (`think=off`) | `60.69 s` boot; `5.00 / 5.43 GiB` free/box at 128K (`VmSwap=0`); 10/10 Hermes pilots exact; `CRITICAL-MARKER-42` + `VERIFIED` PASS |
| **Arm 2 Plain Control** (`MTP=0`, `SUFFIX=0`) | **131,072** | **270.8–271.6** (20K cold)<br>**260.9** (46K NIAH) | **28.0–28.4** (core)<br>**25.0** (20K/46K) / **27.8** (20K rst) | Greedy parity vs Arm 1: **`11/17` bit-exact** (incl. `pilot0_cold`, `pilot0_restore`, `48K NIAH`, `math`, `json`, `q01–04`, `q06` tool, `q08` SQL; 6 open-ended prompts differ at minor lexical ties) |
| **Arm 3 `TORC_MTP=4, conf=0.20`** | 131,072 | 266.5 (20K) | 19.9 prose / 40.3 code / 51.9 JSON / **66.7** (20K) | Drafted 36.5%–63.6% acc; missed `pilot0` mark cleanly as expected (changed MTP numeric key) |
| **Arm 4 1-Rail USB4 RDMA** (`TORC_RDMA_RAILS=1`) | 131,072 | **279.2** (5.7K) | 22.6 prose / 38.3 code / 53.9 JSON / 33.6 (5.7K) | `wait=1,227.2 ms` on 5.7K prefill; higher single-stream variance on prose |
| **Arm 5 Native FITQ2** (`EXP_CACHE=off`, `PREWARM=0`, `MTILE=128` + `MTP=3`) | 131,072 | **252.6** (5.7K) | 31.3 prose / 33.2 code / 39.8 JSON / 36.9 (5.7K) | `24.97 s` boot (`13.79 GiB` free); decode `-14%` to `-27%` vs prewarmed `Q4_K+KLAY` (`MTILE=64` plain `256.3 pp / 25.7 tg`; `MTILE=256` plain `258.7 pp / 23.7 tg`) |
| **Wave 8B `BF16` Wire Control** (`TORC_TP_WIRE_PREFILL=bf16`) | 65,536 | 222.1 (20K) / 219.7 (46K) | 53.3 (20K) / 60.0 (46K) | `wire=4,121.5 MB` wait `16.5 s` @ 20K (vs `Q8` `2,318.9 MB` wait `4.8 s` → **`Q8` wire `+18.3%` @ 20K, `+16.5%` @ 46K**; 3/3 cold parity) |
| **Wave 8B GPU @ 48K** (`TORC_GPU_ATTN=1 TORC_GPU_FROM=16384`) | 65,536 | 249.7 (46K) | 25.7 (46K) | Slower than CPU+int8 MQA (`257.4 / 60.0`); keep `TORC_GPU_ATTN` OFF |

### Two-Stage Output Head Sweep (`Arm 6`, `MTP=0`, `EXP_CACHE=off`, `CTX=4096`)

| Config | Greedy Parity vs Base | Avg Checked Rows / `131,072` | Bypassed (`fast` / `partial` / `fallback`) | Decode (`tok/s`, `prose` / `code` / `arith` / `logic` / `bsearch`) | Audit Exact Match (`AUDIT=1`) |
|---|---:|---:|---|---|---|
| `off` (Full 131K/rank `head_half`) | base | 131,072 | — | 26.5 / 25.2 / 26.5 / 27.0 / 26.7 | — |
| `R=256` Weight-SVD (`exact`) | **5/5** | 131,072 | 0% fast, 100% fallback (`perp_ratio 0.93–0.95`) | 15.3 / 23.8 / 24.4 / 25.1 / 24.1 | — |
| `R=256` Act-PCA (`exact`) | **5/5** | 122,942–131,072 | 0% fast, 93.7–100% fallback (`perp_ratio 0.29–0.62`) | 23.0 / 24.7 / 28.7 / 26.2 / 24.0 | — |
| `R=512` Act-PCA (`exact`) | **5/5** | **29,930** (code)–131,072 | 11.6% fast / 66.3% partial / 22.1% fallback on code (`perp_ratio 0.164`) | 24.0 / 25.9 / 28.4 / 25.9 / 25.2 | — |
| `R=512` Act-PCA (`faf`) | 4/5 | **128** (all) | 100% fast (`0%` fallback, `perp_ratio 0.16–0.56`) | 26.7 / 26.2 / **30.4** / 26.5 / 25.3 | **`324/327` (`99.1%`)** (`95/95` on prose/code, `8/8`, `34/34`, `92/95` on bsearch) |

*Conclusion:* Full `head_half` is only `226.5 MB/tok` (`3.31 ms/tok` = `9.3%` of step); Cauchy-Schwarz `exact` falls back `78–100%` on unconstrained text (`max perp_ratio ~0.56`), and `faf` reads 128 rows (`36 MiB` Act-PCA projection + `128` rows) at essentially flat speed (`+0–4 tok/s`), so keep two-stage head off by default.

### Concurrent Multi-Chat Batched Decode (`Arm 7`, Prewarmed 2-Rail, `CTX=4096`)

Using `torc-run ... bench-batch=1,2,4,8:48` (and cross-checked on `EXP_CACHE=off` with decoded output verification):

| Concurrency `B` | Prewarmed `Q4KLay` Agg (`tok/s`) | Prewarmed Per-Stream (`tok/s`) | `ms/step` | `EXP_CACHE=off` Agg (`tok/s`) | Notes |
|---:|---:|---:|---:|---:|---|
| `1` | `27.73` | `27.73` | `36.06` | `26.65` | `slot0_parity=49/49` |
| `2` | **`46.43`** | `23.22` | `43.08` | `40.70` | `1.67×` aggregate; `slot0_parity=1/49` (`Q4KLay`) / `5/33` fluent English (`FITQ2`) |
| `4` | **`68.85`** | `17.21` | `58.10` | `59.03` | `2.48×` aggregate; fluent completion verified |
| `8` | **`88.15`** (`3.18×`) | `11.02` | `90.75` | `80.27` | `78.75 MB` wire/48 steps (`0.50 s` TP wait) |

*Batch parity note:* `bench-batch` truncates all 8 prompts to `min(len)=15` tokens mid-sentence before `[/INST]` (`"<s>[INST]Explain how RDMA Write bypasses the remote CPU and OS kernel"`), while `M > 1` uses `run_moe_experts_only` + `gemm_q45k_lay` (`SMMLA`) / `usmmla_m2/m4/general` rather than `M=1` `q45k_lay_matmul` / `usdot`. Decoded spot-check on `node0+node1` confirmed `B=1,2,4,8` all generate fluent, on-topic English completions (`5/33` identical opening tokens on `FITQ2` before diverging at `"and why this is with the network interface card (NIC)..."`). Subsequent IP-631 fixes achieved `49/49` exact `0-ULP` slot-0 parity through `B=8` (`64.21` CLI / `55.68` HTTP agg tok/s).

### Persistent Hermes NVMe Prefix Caching (`10` Paired Pilots + Fault Matrix + 48K Turn-2)

- **Hermes prompt layout audit (Phase 0):** Standard Hermes requests keep `[SYSTEM_PROMPT]...[/SYSTEM_PROMPT]` ahead of `[AVAILABLE_TOOLS]...[/AVAILABLE_TOOLS]` and `[INST]`. Within a session 100% of `~22K` stays byte-identical, whereas a volatile `_timestamp_line` near the end of the system prompt invalidates the trailing `[AVAILABLE_TOOLS]` block across brand-new sessions unless the timestamp/volatile tail moves after `[AVAILABLE_TOOLS]` or into the user turn.
- **10 Paired Pilot Runs (`Arm 1`, `128K` context, 5 short ~1K suffixes + 5 long ~4K suffixes, switching profiles across NVMe `pinned/` checkpoints of `126.6 MiB` (`132,720,241 B`) per rank):**

| Metric | All 10 Pairs Median (Min–Max) | Short ~1K Suffix (5 Pairs) | Long ~4K Suffix (5 Pairs) |
|---|---:|---:|---:|
| Cold Prompt Tokens | `21,487.5` (`19,860–23,115`) | `19,860` | `23,115` |
| Cold Prefill Speed | `265.32` (`262.67–267.62`) tok/s | `266.01` tok/s | `264.96` tok/s |
| Cold End-to-End TTFT | **`81.13 s`** (`74.21–88.00 s`) | **`74.66 s`** (`74.21–75.20 s`) | **`87.25 s`** (`87.06–88.00 s`) |
| Pinned Restore Reuse | **`18,907`** tok (`88.50%`, `81.8–95.2%`) | `95.20%` (`953` suffix tok) | `81.80%` (`4,208` suffix tok) |
| Lookup / NVMe Restore | `0.01 ms` / **`480.06 ms`** (`461.9–561.5 ms`) | `479.58 ms` | `480.54 ms` |
| Restored End-to-End TTFT | **`11.42 s`** (`4.45–17.89 s`) | **`4.66 s`** (`4.45–5.18 s`) | **`17.71 s`** (`17.66–17.89 s`) |
| TTFT Speedup vs Cold | **`9.70×`** (`4.88×–16.82×`) | **`15.94×`** (`14.42×–16.82×`) | **`4.92×`** (`4.88×–4.98×`) |
| Restored Decode / Wall | `71.43 tok/s` / `11.69 s` wall | `4.80 s` (`4.66–5.50 s`) | `17.92 s` (`17.88–18.05 s`) |
| Exact Marker / Zero Bleed / `/health` | **`10/10` (`100%`), `0` bleed, `200 OK`** | `5/5` | `5/5` |

- **Restart, Cold Storage (`POSIX_FADV_DONTNEED`), 48K Multi-Turn & Fault Tolerance (`Arm 1B` + `Wave 8B`):**
  - Clean restart warm restore (`p0`): `18,907 / 19,860` (`95.2%`), `672.57 ms` restore, `6.23 s` TTFT (`52.6 tok/s`, exact marker).
  - Clean restart cold NVMe restore (`POSIX_FADV_DONTNEED` on pinned marks only, `p5`): `23,003 / 23,115` (`session` mark), **`717.05 ms` restore**, `2.07 s` TTFT (`76.9 tok/s`, exact marker).
  - Negative same-token-length mutated system prompt (`Arm 1`): **`cached=0`**, no false hit.
  - Corrupt `rank0` mark (`BADMAGIC`, Wave 8B) and missing `rank1` mark (`rm *-r1.mark`, Wave 8B): **`cached=0`**, synchronized TP reset, zero hangs, clean cold fallback (`260.9–261.8 tok/s`), exact marker output.
  - 48K NIAH Turn 1 (`45,870` tok): **`257.4 tok/s`**, `60.0 tok/s` decode, `CRITICAL-MARKER-42`. Turn 2 (`45,892` tok, `45,056` cached = `98.2%`): **`3.68 s` TTFT** (`4.61 s` wall, **`52.4 tok/s`**), `CRITICAL-MARKER-42 VERIFIED`.
  - Peak RSS / Swap (`128K` context, after 48K + 10 pilots): `VmHWM 24.18 GiB` (`rank0`), `24.61 GiB` (`rank1`), **`VmSwap 0.0`**, `4.10–4.68 GiB` `MemAvailable` remaining (`28.57 / 28.60 GiB` free after clean `SIGTERM` teardown).
- **Phase 3 HorizonKV Demand-Paging Verdict:** Eager restore into RAM wins decisively through **128K** context because full `128K` capacity already leaves `4.1–5.4 GiB` free RAM/box with `0` swap and restoring `126.6 MiB` from NVMe takes `0.48–0.72 s` (`~180–270 MB/s` deserialization + tensor restore). Disk-backed scattered KV paging (`HorizonKV` style) would contend with cold FITQ2 expert streaming (`~12%` of expert reads) and hurt Lightning Indexer latency below 128K; revisit only if scaling past `128K–256K` or holding many concurrent long-context sessions resident.

---

## Snapdragon X Purwa 3-Box Linear-Chain PP=3 (`node0` + `node1` + `node2`, 96 GB Unified): `NemoChonk-Nano 95B-A7B` FITQ 2.0 `1.90bpw-s125`

- **Topology:** `node0` (Rank 0, layers `0..14`, `:8091`) <-> 2-rail USB4 RDMA (`0.08 ms`, zero-Wi-Fi credit-controlled `ctrl+stage+ack+reply`) <-> `node1` (Rank 1, layers `14..27`) <-> wired 1GbE (`0.234 ms`, `117.7 MB/s`) <-> `node2` (Rank 2, layers `27..40` + `lm_head` + `blk.40` MTP). All 3 boxes hold local NVMe `.torc` weights, run Hexagon v73 NPU (`~144` dense products + `640` hot experts each, `~1.74 GiB` DMA), and prewarm 100% of stage routed experts into `Q4_K+KLAY`.
- **Prefill (`128K` context):**
  - 3 warm 46K cold NIAH reps: **`617.3 / 619.2 / 621.4 tok/s`** (**`623.3`** peak, **`616.9 tok/s`** live production verification, **2.41×** vs 2-box baseline).
  - Deep context cold NIAH: **`609.6 tok/s`** @ 96K, **`599.5 tok/s`** @ 124K (`100%` needle recall).
- **Decode (`MTP=4 + suffix draft + TORC_PP_LOGITS_TOPK=512`):**
  - Stock `1.90bpw`: **`23.2–29.5 tok/s`** core greedy (`math 29.5`, `json 28.3`, `code 27.0`, `prose 23.2`), **`17.6–20.8 tok/s`** sampled `temp=0.2` (pre-topK).
  - BreadChonk v4.0 (`Q5_K` 72-tensor BF16 override + `TORC_PP_LOGITS_TOPK=512`): **`23.6–37.7 tok/s`** core greedy (`math 32.5`, `json 37.7`, `code 27.2`, `prose 23.6`), **`23.4–26.1 tok/s`** sampled `temp=0.2` (`code 26.1`, `json 25.2`, `prose 23.4` — **+25–39%** vs full `f32` logit wire transfer), **`20.3 tok/s`** at 46K depth (`611.5 tok/s` cold prefill).
  - Multi-stream (`TORC_SLOTS=4`, `32K/slot`): **`23.25` (`c=1`) / `33.24` (`c=2`) / `41.14` (`c=4`) agg tok/s**.
- **Quality & Reliability:**
  - Frozen `16K` `4×10` quality (stock `1.90bpw`): **`38/40 (95.0%)`** (`LCB 8/10`, `MATH 10/10`, `MMLU 10/10`, `IFEval+Tools 10/10` with `4/4` strict tools).
  - Frozen `16K` `4×10` quality (BreadChonk v4.0 `Q5_K` sidecar on `1.90bpw` + `TORC_PP_LOGITS_TOPK=512`): **`35/40 (87.5%)`** (`LCB 7/10`, `MATH 9/10`, `MMLU 10/10`, `IFEval+Tools 9/10` with `4/4` strict tools; faster greedy/sampled decode, `-3` pts vs stock due to grafting BF16 trunk overrides onto `1.90bpw` routed experts — keep stock `1.90bpw` + `TORC_PP_LOGITS_TOPK=512` for maximum quality on this pack).
  - **`10/10`** clean start/stop CDSP NPU soak PASS (`26.3–28.0 s` cycle, `0` NPU/fastrpc faults, `0` CMA drift).
  - Full prewarmed production boot **`72.9 s`**, coordinated rank-0-only restart auto-rejoin **`90.5 s`**, post-restart NVMe prefix restore **`12.0×`** (`5.64 s -> 0.47 s`), **`8.58 / 7.17 / 5.26 GiB`** free RAM per box (`VmSwap = 0`).
