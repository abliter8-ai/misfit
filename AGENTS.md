# MISFIT — Agent notes

Read [docs/abliter8/repo.json](./docs/abliter8/repo.json), [README.md](./README.md), [deploy/snapdragon-cluster/README.md](./deploy/snapdragon-cluster/README.md), and [docs/SNAPDRAGON-CLUSTER-ARCHITECTURE.md](./docs/SNAPDRAGON-CLUSTER-ARCHITECTURE.md) first. This fork (`abliter8-ai/misfit`) builds on `Rendeverance/ToRc` `v0.1.18` (`2fd4641a9eebc7d220362d248dda99dd83abcc96`) and ships FITQ 2.0 zero-spill ARMv8.6 kernels, `NemoChonk-Nano 95B` (plus BF16 sidecar overrides), 2-rail native USB4 RDMA `TP=2`, 3-box hybrid USB4 RDMA + wired 1GbE `PP=3`, vendored `thunderbolt_ibverbs` (`vendor/thunderbolt-ibverbs/`), and Linux FastRPC hardening.

## Fork-specific rules (Linux Snapdragon X)

- Do **not** cite upstream Windows benchmark figures as Linux measurements.
- Build Oryon-native ThinLTO release binaries with `RUSTFLAGS="-C target-cpu=oryon-1" cargo build --release --bin misfit-server --bin misfit-run` (avoid `cargo test --release --lib` under single-CGU ThinLTO; run debug `cargo test -p torc-model --lib runtime::tp::tests`, `lm_head_2s_exact_matches_full_argmax`, and `cargo test -p torc-model --test switches`). Audit ARM64 FITQ2 inner loops with `python3 scripts/check-fitq2-spills.py target/release/misfit-server` (**0 spills required**).
- On Linux, **never** run `misfit-server`/`misfit-run` as `root` when using the Hexagon NPU — `root` can open `/dev/fastrpc-cdsp-secure` and trip `fastrpc_mmap`. Always run as an unprivileged user in group `fastrpc` with `LimitMEMLOCK=infinity` (`ulimit -l unlimited` for RDMA `ibv_reg_mr`).
- Leave `GGML_HEXAGON_MBUF` unset so MISFIT uses its built-in `256,256` Linux default (setting `64,64` breaks 1024-token warmup graphs). Keep `MISFIT_NPU_MAX_MB=1800` within Purwa's ~2 GiB SMMU IOVA ceiling and ensure `fuser -v /dev/fastrpc*` is empty before launch.
- Always confirm live NPU execution via `GET /health` (`"npu": "on"`; inspect `"npu_why"` otherwise) after a realistic prompt (`4K`–`46K`), verify `VmSwap == 0`, and never put `TP`/`PP` control or data traffic on Wi-Fi.
- Always stop `misfit-server` / `misfit-run` cleanly with `SIGTERM` (`SendSIGKILL=no`, `TimeoutStopSec=45`) — never `SIGKILL`, which can leak FastRPC SMMU IOVA mappings until reboot.

## Model and runtime work

A successful load is the baseline. Match the exact device, workload, required features, input length, reply reserve and concurrency to the engine and weight format. Count shared memory once. Check revisions, hashes, tokenizer, draft heads and licence terms before downloading.

- Reproduce benchmark controls for comparisons. For normal use, verify the release card’s sampling, stopping rules, chat template and actual server behaviour. Keep supported tools, reasoning, audio and vision available. Test each through the intended interface.
- Evaluate credible hardware-specific engines alongside general runtimes. Separate engine gains from changes in quantisation. If a kernel is missing, identify the operation, shape, type, dispatch and build target. Check flags, drivers and upstream patches. When in scope, build or tune it, verify dispatch and compare correctness and speed to a reference.
- Inspect cache and recurrent state layout. Reserve working buffers, other requests and headroom. Test Q8 or FP8 cache against a reference where viable. Separate allocated capacity, actual input and tested recall. A short launch test sets no context ceiling.
- For mixtures of experts, measure routing during prompt processing and generation before fixing placement. Check how many fit, transfers, hit rates, stalls and contention. Consider CPU, GPU and NPU splits including their transfer costs.
- Compare plain decoding with supported multi-token prediction (MTP) and compatible draft heads such as DFlash or DSpark. Inspect the checkpoint, conversion and tokenizer first. Record acceptance, output agreement, memory and end-to-end speed.
- Repeat close results. Retest the best combination with required features together. Report time to first token, prompt and generation rates separately, peak memory, useful context and quality. For concurrent users, include queueing and latency per user alongside aggregate throughput.

---

## MISFIT for AI agents

This file is for an AI agent helping someone install, configure and run MISFIT on their own machine. It covers what to
do and in what order, and what to check before telling the user something works. [GUIDE.md](GUIDE.md) is the same material for
people; [SPEC.md](SPEC.md) describes how each part works inside.

## Branding and compatibility

The branded commands are `misfit`, `misfit-server`, `misfit-run`, `misfit-chat` and `misfit-tune`, with `MISFIT_*` environment variables. Existing installations remain valid during migration: use their `torc*` commands and `TORC_*` variables when following an existing service file. The `.torc` model layout, legacy directories and `/torc/*` API routes are stable identifiers and are not renamed.

## What MISFIT is

MISFIT runs local language models through a Rust engine, a desktop app and an HTTP API. The Snapdragon Linux
measurements in the README predate the rename. Use the hardware table for exact model and device coverage.
Check the graph, export and device independently. Upstream platform results remain historical references.

## 1. Check the machine

Run `misfit-hwscan` first and read its warnings before anything else. It reports the cores and their classes, memory
bandwidth, real clocks under load, the drives (and which one holds the models), and any NPU. Its inventory is
Windows-only for now: on Linux, read the machine from /proc and /sys instead. Things to tell the user about straight
away:

- the model directory on a USB drive (experts that don't fit in RAM will load at USB speed);
- a clock that drops a lot under sustained load (power mode, thermal limits);
- less RAM than the model file, which means experts stream from the SSD (see section 6).

## 2. Build

    # Windows on ARM: the default MSVC toolchain (VS C++ build tools for ARM64), or aarch64-pc-windows-gnullvm + llvm-mingw
    # (its C compiler builds the NPU tier's exception guard; without one cargo warns and leaves the guard out)
    cargo build --release --workspace

    # Windows x86-64 (AVX2 + FMA)
    ./build-x86.sh

    # either, with the GPU tier: add --features torc-model/gpu (build-x86.sh: after the target dir)

    # Linux: the ARM line, plus a C++ compiler (g++, Ubuntu's build-essential) for the NPU tier's exception guard

The executables land in `target/release`. Built with llvm-mingw, copy its `libunwind.dll` next to them. Run
`cargo test --release` once; the parity tests check every kernel against its definition on this CPU.

## 3. Get a model

MISFIT reads its own format, converted from a GGUF (for a split GGUF, name the first part):

    misfit plan model.gguf
    misfit convert-gguf model.gguf model.torc
    misfit check model.torc
    misfit check model.torc --against model.gguf
    misfit info model.torc

`plan` says whether the model will run here and, if not, why; `convert-gguf` runs it first and refuses a model that
can't. Always run both checks after a conversion or a copy. `check` verifies every hash and checksum; `--against` compares
every tensor and expert with the GGUF byte for byte. A file that fails is not to be used. Models keep their own
licences; MISFIT ships no weights.

Supported: Qwen3.6-35B-A3B, Qwen4-35B-A3B, Qwen3-30B-A3B, Qwen3.8 Flash Next, Qwen3-Next 80B, Qwen3.5 122B, the dense
Qwen3.5 models, ERNIE-4.5-21B-A3B, GLM-4.7-Flash, Moonlight, LFM2.5-8B, Gemma 4 26B-A4B, gpt-oss, Inkling 2 Mini,
Ling-3.0-tiny and the dense Qwen3 VL models, all served by `misfit-server` (it reads the model's architecture from the
file). Quant types: Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, IQ4_NL, IQ4_XS, IQ3_S, IQ3_XXS, IQ2_XXS, IQ2_XS, IQ2_S, IQ1_M, Q3_K,
Q4_K, Q5_K, Q6_K, MXFP4, and through portable kernels with some vector code: Q2_K and Q2_0.

## 4. Serve it

    misfit-server model.torc 8080 auto 16384

The model, the port, the thread count (`auto` = every core of the fastest class) and the context length. Clients
point at `http://127.0.0.1:8080/v1` (`GET /health` for a liveness check, no key needed: its `npu` is `on`,
`off` or `failed`, and `npu_why` says why it isn't on; `GET /slots` and `GET /metrics` in llama-server's formats); it
speaks OpenAI chat completions, the OpenAI Responses API and Anthropic messages. It listens on this machine only unless `MISFIT_HOST` is set. Opening it to a network, set `MISFIT_API_KEY` too:
another machine's requests must then carry it (`Authorization: Bearer <key>` or `x-api-key: <key>`), this machine's
never do. The traffic is plain HTTP, so warn the user before exposing it beyond a network they trust. In the desktop app that is Settings > Share on my network (the app sets
`MISFIT_HOST` itself and ignores it in the switch list). `MISFIT_WARM=wait` loads the model before the port opens. For a quick check of a Qwen
model without a client: `misfit-chat model.torc "Hello"` (ChatML only; for other families, start the server). A web page
from another site is refused whatever `MISFIT_HOST` says; non-browser clients send no Origin and are not affected.
`MISFIT_STATUS=1` adds a status page at `/`, or on a port of its own with `MISFIT_STATUS_PORT` (this machine only unless
`MISFIT_STATUS_NET=1`; `MISFIT_STATUS_KEY=1` asks other machines for the API key, which a browser sends from its own login
box). Its `MISFIT_STATUS_TEXT` and `MISFIT_STATUS_CLIENT` show what users asked and from where: tell the user before turning
either on.

The server writes one reply at a time; other chat requests queue in order (`MISFIT_SLOTS=N` holds N chats that take turns,
except on Gemma 4, gpt-oss and Inkling 2), while /health, /slots, /metrics and the model list answer at once. Greedy
decoding by default; `temperature`, `top_k`, `top_p`, `seed`, `presence_penalty` and `frequency_penalty` are honoured,
and so are stop sequences (`stop`, or `stop_sequences` on the Messages API; not looked for in the reasoning).
`reasoning_effort` is `low`, `medium` or `high` on gpt-oss, and `low`, `high` or `xhigh` on Qwen4. Ctrl+C or SIGTERM ends
the server cleanly within 8 seconds: prefer it to killing the process, which on Linux can leave the NPU's driver stuck. Gemma 4
and gpt-oss are served the same way, with tool calls and saved chats (not on Gemma's whole-NPU tier). Every model takes
tools: GLM, LFM2, Gemma 4 and gpt-oss in their own templates' call formats, the Qwen models in Qwen3.5's, ERNIE and
Moonlight (whose templates have none) in Qwen2.5's JSON format. The server hands back OpenAI-style `tool_calls` whatever
the format.

Pictures: Qwen3.5, Qwen3.6, Qwen3 VL and Qwen4 read them when `MISFIT_MMPROJ` names the model's vision file (an
`mmproj-*.gguf`; in the app, Vision on the Load screen). They come as base64 or a `data:` URL (JPEG or PNG); the server
fetches no addresses. A Qwen4 model reads them on one machine only. A picture the model can't take gets a 400, never an
answer without it. `/v1/models` says `vision` for the loaded model.

Control strings in user and tool messages (`<|im_end|>`, `<|im_start|>system`, `<|turn>`) are broken with a word
joiner before the prompt is built (Tokenizer::defuse), so a tool result or a fetched page cannot forge a turn (ERNIE
is the exception: its turns are the plain text "User: " and "Assistant: "). Plain instructions inside that text still
reach the model and can still steer it: tell the user before wiring up tools that can do damage alongside text from
sources they do not control. The system message is read as written.

## 5. Make it fast on this machine

Change one thing at a time and measure each change (section 7). In this order:

1. `misfit-tune model.torc` picks the prompt block size for this machine, and whether to pin the threads, and saves both
   where the server finds them. Run it with the same settings the server will use (NPU and GPU on, second machine up).
2. Threads: `auto` is usually right. On a hybrid Intel CPU also try the P-cores only, one thread per core. Worker
   threads are pinned to cores on Windows and left to the OS on Linux and macOS, where the engine can't yet see
   which cores are fast. On Windows `misfit-tune` measures both ways and keeps the faster; `MISFIT_PIN=1` (pin) or
   `MISFIT_PIN=0` (don't) overrides it. misfit-tune doesn't measure it on Linux yet; `MISFIT_PIN=1` there has measured
   faster on a Snapdragon X under Ubuntu (a user's test).
3. ARM: `MISFIT_Q4X4=1` is off by default on the Qwen models and often helps. `MISFIT_ATTN_TILE` is on by default for the
   Qwen3.6-35B and the other Qwen3.5 / 3.6 MoE models (arch `qwen35moe`) and off for the rest; try `1` on them.
   Any machine: `MISFIT_ATTN_FAST=1` (fast attention) reads long prompts faster. It should stay accurate (scores within
   about 3e-5 of the largest) but is still in testing: off by default, replies can differ a little.
   Qwen4 (`qwen4exp`): `MISFIT_CPU_FAST=1` is fast mode: on ARM, int8 attention and indexer scores and the
   mixers' input at 8 bits (`MISFIT_MIX_PLANES=1`); on x86 only the indexer, which measured no faster there. On a
   Snapdragon X the GSQ file reads 10 to 31% faster on the CPU, more on long prompts; not bit-exact (0.382 nats from the BF16 original against 0.372 without it). Off by default; it may be
   on together with the NPU. A `qwen4exp` file drafts with its own draft block by default (`MISFIT_MTP=0`: off).
4. Snapdragon X NPU: `MISFIT_NPU=1` reads prompts faster. Run `npucheck` first. It is not bit-exact.
   - `qwen4exp` (Qwen4): whole layers run on the NPU while the CPU runs the routed experts of the prompt block's other
     half. On by default, with no hot experts, so the first session is as fast as later ones; `MISFIT_NPU_PIPE=0` turns it
     off. For Flash Next, the same architecture, it is off until measured (`MISFIT_NPU_PIPE=1` turns it on). On
     both the NPU also turns on int8 attention and indexer scores (`MISFIT_ATTN_Q8=1`, `MISFIT_QSA_IX=i8`), which apply to
     replies too, and the scaled delta-net state on prompt blocks (`MISFIT_REC_SIGMA=1`).
   - Every other model: prompts only, never replies. misfit-server counts the experts in use and the NPU takes the most
     used ones from the next load on (the first session is slower than later ones; `MISFIT_NPU_HOT=0` turns that off). On
     two machines each one does this for its own layers.
   - Defaults on one machine: blocks of 2048 on `qwen4exp` and `qwen35moe`, in memory or streamed (Flash Next only in memory), and 256 on the rest;
     32 hot experts a layer on `qwen35moe` held whole in memory with 8 GB to spare, else 16.
5. GPU (in the release zips, or built with the gpu feature): `MISFIT_GPU_ATTN=1` shares long prompts' attention between the GPU and the CPU,
   learning the split per machine. Not bit-exact, prompts only, a gain from a few thousand tokens of prompt. If the card
   runs out of memory, the tier switches off for the rest of the run and the CPU carries on.
   `MISFIT_GPU_CHECK=1` compares it with the CPU; `MISFIT_GPU=<name part>` picks the adapter (default: the integrated
   GPU). A GPU that is no gain over the CPU alone is switched off for that model, with a line in the log, and stays
   off (kept in the tune file). Do not turn this on for desktop Intel integrated graphics: it is slower than the CPU
   and its driver can crash on some models. With the GPU on, replies can differ between runs of the same prompt.
6. Large pages (needs the "Lock pages in memory" right): `MISFIT_KLAY_LARGE`, `MISFIT_EXPERTS_LARGE`, `MISFIT_OWN_LARGE`.
   They can fail on a machine that has been up for days; measure.

Every `MISFIT_*` variable in the environment overrides a tuned value.

## 6. Bigger than RAM, or two machines

- A model streams its experts from the SSD through the expert cache when it doesn't fit: more than 80% of the installed
  memory, or more than what is free at the load less 2 GB (4 GB with the NPU on). Qwen4's n-gram table is not counted.
  If the log's `memory:` line says other programs hold the rest, close them and load again. `MISFIT_CACHE_MB` sets the
  budget; [EXPERT-CACHE.md](EXPERT-CACHE.md) lists the read settings. Keep the model on the fastest internal drive.
- Two machines ([TWO-BOX.md](TWO-BOX.md)): the worker runs `misfit-run <model.torc> serve-pipe=50052 ctx=<N>`, with N at
  least the main machine's context (the worker defaults to 4096), and the main machine sets `MISFIT_PIPE=<worker>:50052`.
  Both need the same MISFIT version and the same model file. On Snapdragon X machines, `MISFIT_NPU=1` goes on each. For a
  model that fits on one machine, use both for the prompt and `MISFIT_PIPE_PULL=1` to write the reply on one.

## 7. Measure properly

Quote numbers only from this method, so they can be compared:

    node tools/bench/misfit-bench.js 8080 --model "<model and quant>" --settings "<how the server was started>"

It sends fixed texts through the server (a short prompt, then 1k, 4k, 8k and 16k tokens; `--sizes` adds 32k), warms
each size up, measures it twice and takes the server's own timings: read = prompt tokens / the time to read them,
write = reply tokens / the time to write them. One row a size goes into misfit-bench.csv with the hardware filled in ([RESULTS.md](RESULTS.md)). Rules:

- Warm: send one request and discard it before measuring.
- Alternate when comparing two settings: A B B A, never A A B B.
- Enough runs: a few percent needs tens of requests a side.
- Nothing else running on the machine during a measurement, and the profiler (`MISFIT_PROF=1`) off.

`misfit-run` and the profiler show where the time goes, but the server's numbers are the ones to quote.

Each row also keeps the settings the server ran with (`GET /misfit/settings` on misfit-server: the values in use, the
layout and the model file's key). `POST /misfit/settings` with that profile writes its values into this machine's tune
file for the same model, used from the server's next start ([AUTOTUNE.md](AUTOTUNE.md), Sharing settings).

## 8. Troubleshooting

- **The server refuses the file:** run `misfit check model.torc`. A file from an older MISFIT build may need converting
  again; the error message names the layout it found.
- **Much slower than expected:** read `misfit-hwscan`'s warnings; check the drive the model is on; check the thread count
  and that nothing else is busy; with a model larger than RAM, check the cache budget.
- **Out of memory or heavy paging:** lower the context length, or let the expert cache stream the model
  (`MISFIT_CACHE_MB`). Budget for more than the file: a 20 GB model on a 32 GB machine with the NPU on holds about
  24 GB, 25 GB while it reads a 32k prompt. With a cache, check that the machine isn't paging once the cache is full.
- **NPU errors:** run `npucheck`; set `MISFIT_NPU_DIR` to the ggml build with the Hexagon backend. A log line
  `npu: stopped using the NPU` means the CPU has the NPU's work until a restart. Exit code 4 means the NPU did not
  answer at all (`MISFIT_NPU_WAIT_S`): start again, and restart the machine if the NPU does not open. `npu: a layer's
  result looked wrong, so the layer was run again` needs nothing done: the check found it and put it right.
- **Two machines hang or refuse:** both must run the same MISFIT build and the same model file; the worker logs why it
  refused.
