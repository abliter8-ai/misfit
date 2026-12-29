# CR-638 · NemoChonk on MISFIT with three-host prefill and two-host decode

28 December 2026 · FITQ2 experiment (public, PII-scrubbed copy)

**Retain the installed three-stage service.** The earlier hybrid layout ran end to end. The hybrid lost 16 seconds on the long task, missed answer constraints and logged receive overflows. This report covers the s125 topology work. It makes no qualification claim for the other GGUF candidates.

## USB4 receive overflow repair

**Node 0 and Node 1 now request a 350 MHz USB4 master clock before the first RDMA rail starts.** [MISFIT 26bcc14](https://github.com/abliter8-ai/misfit/commit/26bcc14924215e91a2d30a4e550b5438880a3f03) limits the change to the Lenovo IdeaCentre Mini 01Q8X10 and the Qualcomm X1E80100 USB4 controller. The module checks the resulting rate and reuses the clock for the second rail. Host controller, protocol, packet lengths, 32 outstanding transfers per path, 256 KiB chunks, IRQ affinity on CPU 7 and model binaries stayed unchanged.

### Hardware evidence

Both running boards reported 19,200,000 Hz for the master and aggregate AXI clocks. The live USB4 node had no assigned clock rates. In the matching 7.3.6 kernel tree, `drivers/clk/qcom/gcc-x1e80100.c` lists 175 and 350 MHz in `ftbl_gcc_usb4_0_master_clk_src`. The two branches share this parent. Rebuilding the unmodified MISFIT provider on Node 2 reproduced the installed SHA-256 exactly. These results isolate the clock correction from packet pacing and kernel changes.

| Identical two-rail exchange | Repetitions | 19.2 MHz | 175 MHz | 350 MHz |
| --- | ---: | ---: | ---: | ---: |
| 16 KiB in each direction | 30,000 | 24 | 0 | 0 |
| 256 KiB in each direction | 4,000 | 1 | 0 | 0 |
| 4 MiB in each direction | 260 | 1 | 0 | 0 |

Counts are kernel RX overflow messages summed across both machines. The C harness used the repository's `rdma_shim.c`, alternated two slots and compared every byte against rank, sequence and offset. A second 24 KiB test fell from 59 messages to zero across 18,000 exchanges after the installed service restart. Both clocks read back 349,999,951 Hz. The higher supported rate provides margin. Neither rate won every timing comparison.

The clock-only build passed 48,400 exchanges and compared 3,401,015,040 bytes. This includes 30,000 variable-size exchanges and 400 transfers of 4 MiB with a 128-byte response. In that last stress test the sending side counted 14,610 software credit stalls. It resumed without an RX overflow, failed completion, retry or byte mismatch. At 19.2 MHz, disabling deep idle on the IRQ core, turning off E2E, changing interrupt moderation, lowering the TX limit to one, shortening frames and adding packet delays all left overflows. Even the baseline could log overflows with zero retransmissions. The driver still reports the hardware interrupts.

### NemoChonk replay

The two-host replay used the clock-only build. The server and worker hashes matched the previous 64K test. Only the scratch checkpoint directories differed in their environments. On the six identical cold prompts, median decode was **40.92 tok/s** against **40.84** before. Median verification was **58.91 ms** against 59.08. All six accepted 156 of 220 drafts in 99 passes. The 256 tokens were reasoning. A separate single benchmark run (`pp2048 tg128 c1`, no cache) returned **27.63 tok/s** against 40.54 earlier; because `llama-benchy 0.4.0` samples a random corpus offset and adds a UUID to uncached prompts, that run cannot establish a paired speed change.

The 12 short requests and the two final exact replays matched their baseline response fingerprints. The cold thinking-off JSON run produced 174 tokens at **37.89 tok/s**. The separate 4K check used a different prefix, adding six input tokens, and returned the same answer fingerprint.

| Uncached prompt | Prefill tok/s | Passkey | RX overflows | Timeout retries |
| ---: | ---: | --- | ---: | ---: |
| 16,442 | 228.31 | Correct | 0 | 0 |
| 24,681 | 229.33 | Correct | 0 | 1 |
| 45,860 | 220.27 | Correct | 0 | 5 |

The 48-token response limit cut off the last confirmation after the correct key. These tests check retrieval. They do not measure unrestricted response quality. Minimum available RAM was 4.31 GiB across both nodes and neither process swapped.

Across the measured TP2 windows both hosts together logged 7,801,603 received frames and 285,323 submitted work requests. There were zero RX overflows, credit stalls, failed reposts or failed completions. All six retries were on Node 0. Each sequence number had a successful acknowledgement after 68–80 ms. The timer stayed at 14 in `model/src/runtime/rdma_shim.c`, or 67.11 ms nominal from `4096 << 14` nanoseconds in `proto/reliability.c`. The logged reason was the acknowledgement timeout. There was no retry exhaustion.

### Ring startup and verification

[MISFIT d191370](https://github.com/abliter8-ai/misfit/commit/d19137052c2f51ebe126ecc57ef7c1d8a3f2ec34) handles a second event outside the traffic windows. The Qualcomm NHI pending bit was clear before and after starting TX. It became set as soon as Linux enabled RX, with producer and consumer at zero and the tunnel still closed. Posting descriptors before enable failed because the controller kept its receive index at zero. Waiting for the full ring left a race. The final code acknowledges just the initial bit after the first successful post under the NHI and ring locks. It logs the event separately. It never writes the interrupt mask. Five paired reloads and the installed service restart recorded zero overflow warnings. The final MISFIT build then completed 36,300 checked exchanges without overflows or retransmissions.

The clock-only three-stage check recovered the marker from 45,830 uncached tokens at 609.94 tok/s. It recorded 88 retransmissions. With limits of 16, 8 and 32 descriptors per path, separate 16,420-token cold prompts reached 554.85, 562.54 and 562.97 tok/s with 19, 40 and 30 retransmissions. All had zero RX overflows. We retained 32. The 8 and 32 timings are close.

After the final restart the original three service binaries passed hash checks. All three NPUs were active. Direct and gateway routes returned 391 and 437 respectively, both HTTP 200. A repeat 45,830-token prompt restored 44,806 cached tokens. A new prefix then forced a **45,834-token cold prefill at 609.91 tok/s**, returning the passkey with zero overflows. The driver counted **112 retransmissions** and 3,597 credit stalls across 2,155 copied work requests. Only 58 retransmission lines reached the journal. No work request exhausted its retries or timed out. These are recovered delays. The three-host service retains its own decode characteristics.

Node 0's older three-stage server also logged unbalanced Wi-Fi IRQ 253 warnings (`ath12k_pci_ext_grp_napi_poll → __napi_busy_loop → tcp_recvmsg`). USB4 used IRQ 256. The tested MISFIT TP2 server had no such warnings. The live model executables were left unchanged.

An upstream review examined 12 open pull requests across the network, 18 public forks, 174 branch heads, and the measured PR 89 comparison; both public trees carried an identical `kernel/path.c`.

### Installation and recovery

Both peers run `7.3.6-omarchy-usb4` with `thunderbolt_ibverbs` source version `FFB1D0AEAF160F85678BBF7`. The module is under `updates/ip-rdma`. Dracut included it in both original images, so both new images were generated beside the originals and checked before activation. Each file list matched its previous image. Both extracted modules matched the debug-stripped build byte for byte. The installed RDMA service restart negotiated two rails on each host. This test did not reboot either computer.

For rollback, drain clients on both peers, stop the RDMA services, restore the original module and corresponding kernel initrd from the backup directory on each machine, verify checksums, run `depmod -a` for the installed kernel and start both RDMA services before restarting inference. The clock setting can persist across a provider reload until a controller reset or cold boot. Leave the host controller bound.

The AArch64 provider built against the running kernel tree. The release suite passed 332 tests with 21 ignored. Rust formatting and strict Clippy still reported existing findings in unchanged Rust files, including `format/src/check.rs`, `nemochonk.rs` and `tp.rs`.

## Two-host recovery test

**Smart TP2 recovered verification time and the fraction of proposals accepted. The original 50.42 tok/s remains unreproduced.** This phase used Node 0 and Node 1 for all inference. The embedded s125 head and full target vocabulary were unchanged. There was no further hybrid tuning.

| Same 40-token request | Verification ms/pass | Accepted / proposed | Acceptance | Passes | Decode tok/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Historical single run | 61.99 | 182 / 267 | 68.2% | 73 | 50.42 |
| Paired replay, two runs | 74.10 | 165 / 336 | 49.1% | 90 | 33.81 |
| MISFIT 65,536, six runs | 59.08 | 156 / 220 | 70.9% | 99 | 40.84 |
| MISFIT 32,768, six runs | 58.46 | 156 / 225 | 69.3% | 99 | 41.73 |

Times and rates are medians. Counts are per request. All used greedy decoding, 256 output tokens and no prefix hits. All spent the entire budget in reasoning. Both final configurations produced the same response hash on every repeat, including a seventh replay after the 4K check. The fixed-cache reference without MTP and the instrumented depth-three run agreed on all 256 token IDs. The historical MTP result also differed from its own plain reference. The original executable and complete token trace were unavailable. Reproducing its exact text is an open question.

**Why speed still differs.** The new runs accepted 1.58 tokens per pass versus 2.49 in the historical run. Including the regular tokens, the measured yields were 2.59 versus 3.51 tokens per pass. The 64K run spent about 63 ms per pass including drafting and synchronisation. At 99 passes, 50.42 tok/s would require about 51.3 ms per pass. At the observed cost, it would require roughly 80 passes. A higher acceptance percentage by itself cannot close that gap.

### Two-host changes

- [MISFIT db3b46a](https://github.com/abliter8-ai/misfit/commit/db3b46a381b01360c0a465a8365596d7c69b8d2d) disables TCP busy polling on forced RDMA connections and documents the tested settings. The original paired launch logged four unbalanced IRQ warnings. Both final launches logged zero. The 64K draft uses the 65,536-entry Tekken selection previously tested in a 64K-shortlist evaluation. The local target header reports 262,144 entries. The old 131,072-row prefix was a subset too.
- Both hosts prewarmed 8,706 half-width experts from the same profile. The 4,097-token live promotion threshold is above the 4,096-token block limit. This holds the initial Q4_K set fixed. With promotion active, the same arithmetic prompt changed from 33 to 40 output tokens after an intervening request. With the set fixed, it stayed at 33 and retained the same initial top logit. Both answers were 391.
- With fixed experts and 131,072 draft rows, changing depth and confidence from 4 / 0.25 to 3 / 0.60 brought verification from 74.36 to 58.26 ms in the diagnostic build. Lowering the draft vocabulary to 65,536 cut drafting cost from 5.86 to 3.97 ms per pass in the final run. The two final arms used the same release executables, seven decode threads, 32 outstanding transfers per path, both USB4 rails, Q8 prefill wire and BF16 decode wire. The two vocabularies differed by 2.2% on the repeated case, below the 3% threshold. Both measurements are retained.
- Diagnostic mask bits 1, 2, 4, 8, 16, 32, 64, 128, 256 and 512 respectively select a KMM threshold of 16 or 2, exact FITQ2 batching, WY off, GDP BF16 off, fused HC off, flat MQA off, S1 overlap off, adaptive MQA off and exact flat MQA. The 66-token probes only locate divergence and were excluded from the speed comparison.

### Two-host checks and limits

Both shortlists returned the same four-entry JSON for each matched cache state. With thinking disabled, the 64K and 32K runs delivered 37.72 and 37.79 tok/s cold, or 38.38 and 38.07 with 40 of 42 tokens cached. The warm and cold texts differed. This is a structure and timing check, with no factual quality score. Both recovered the key at 4,193 tokens with active NPUs. Single-run `pp2048/tg128` checks recorded 40.54 and 36.10 tok/s on different inputs with 1,854 and 1,929 actual prompt tokens.

The 64K and 32K windows logged five and seven USB4 receive overflows respectively, with zero retransmit lines. Minimum sampled available memory was 4.85 GiB across the two final runs. Process swap stayed zero. The release suite passed 332 tests with 21 ignored. Both ARM binaries linked libibverbs and passed the 82-symbol spill audit. Rust 1.101 ThinLTO stalled in LLVM loop recognition. The final Oryon release used eight codegen units with LTO off. Node 2 compiled the release with an isolated toolchain and local verbs header path. No lab tracing code was included. Formatting and strict Clippy remained red on the same baseline files and diagnostic categories.

**Recovery.** At 22:38:41 UTC Node 1 lost both links during a read of Node 0's kernel DMA buffer diagnostics. Node 0 rebooted. The previous journal did not establish the cause. The read was stopped before it reached Node 1. Startup on Node 0 then exposed a systemd ordering cycle: on each host, the governor service waited for `multi-user.target`, which waited for inference, which waited for the governor. Verification reproduced the dropped job on both hosts. The governor units now order after `basic.target`. Both dependency checks cleared and all CPU policies remained in performance mode. No second reboot was used to test the change.

## Earlier hybrid tests

### What shipped

[Engine commit dcbd927](https://github.com/abliter8-ai/misfit/commit/dcbd9272d414986c1d478e47dd605d5add0ad556) adds opt-in [pp3_tp2](../../TWO-BOX.md#three-stage-prefill-and-two-host-decode). The default mode is unchanged. The test used the local [Nano v2-s125 pack](./CR-641-misfit-engine-identity.md#card-evidence). Logs show block 40 cached and native MTP depth 4 at confidence 0.25. The 49,152 and 131,072 settings select draft vocabulary rows in the same model. Neither setting selects a different trained head.

Three stages took layers 0–13, 14–26 and 27–39 on the three Snapdragon X machines. The last stage returned its state and the last 2,047 hidden rows. The first two exchanged KV, index and recurrent state, checked the position and finished the last two prompt tokens. They shared projections and the vocabulary head for generation. Early experts stayed on the host that ran their stage. Only the last stage's experts were split across both hosts. There was no second weight load at handoff. Short prompts and restored prefixes ran directly on the pair.

The second build enabled the NPU expert path on the last stage and disabled busy polling on the bootstrap connection. The first hybrid trial logged four unbalanced IRQ warnings in the ath12k busy-poll path. Both later hybrid trials logged zero. The server and worker each passed the ARM audit for 82 FITQ2 symbols, with zero inner-loop FP/NEON spills. The Oryon test build used eight codegen units and LTO off. The three-stage baseline used ThinLTO. This comparison measures whole configurations.

### Measurements

Single-stream `pp2048/tg128` tests used exact generation length, warm-up, one timed run and no prompt cache (1,856, 1,880, 1,867 and 1,850 prompt tokens on the timed calls in table order; 127 of 128 output tokens classified as reasoning in every case). Direct cases used preserved payloads. The three test processes used isolated systemd units while the installed three-stage service was stopped.

| Configuration | Single-run decode, tok/s | Single-run first token, s | 40-token reasoning case, tok/s | Separate visible JSON, tok/s |
| --- | ---: | ---: | ---: | ---: |
| Installed three stages | 27.77 | 8.034 | 28.35 in prior replay | — |
| Hybrid 1, 49,152 rows | 27.34 | 7.637 | 34.15, 33.06 | 31.66 |
| Hybrid 2, all recurrent layers split | — | — | 26.79 | 26.81, 28.13 |
| Hybrid 3, 131,072 rows | 29.05 | 7.371 | 30.40 | 30.65 |
| Smart TP, two hosts, smaller Node 0 expert cache | 33.90 | 9.478 | 34.17, 33.86 | 35.19 |

The historical 50.42 tok/s case spent all 256 tokens on reasoning with empty visible content, taking 73 passes, keeping 182 of 267 drafts and spending 61.99 ms verifying each pass. Hybrid 3 took 87 passes, kept 169 of 314 and spent 86.88 ms verifying. The same build in Smart TP took 89 and 92 passes at 73.62 and 71.41 ms of verification per pass. The two response hashes differ. The pass count and cost both matter. The new data do not recover that earlier rate. The initial Smart TP attempt with 15,360 MiB per host stopped after arithmetic because Node 0 fell below 4 GiB available. The final control used 12,800 MiB on Node 0 and 15,360 MiB on Node 1. Node 0 then stayed above 4.27 GiB in the samples. All three hybrid runs stayed above 4.48 GiB and had zero process swap. The Smart TP control retained the older busy polling path and logged four IRQ warnings and 24 USB4 overflow lines.

#### Same 45,884-token retrieval and structured answer

Temperature zero, thinking disabled, 768 output cap, passkey at 61% depth. Each cold request had zero cached tokens and the same SHA-256 beginning `8531046e294564d7`. The control is the earlier restored three-stage measurement on the same hosts. Time to first token includes the checkpoint. Wall time includes the actual completion length.

| Run | First token, s | Prompt tok/s | Reply tokens | Decode tok/s | Wall, s | Explanations of 30–40 words |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Installed PP3 | 75.839 | 605.02 | 482 | 21.40 | 98.732 | 4/4 |
| Hybrid 2 | 90.006 | 509.79 | 448 | 18.40 | 114.697 | 0/4 |
| Hybrid 3 | 94.206 | 487.06 | 398 | 19.45 | 115.001 | 1/4 |
| Hybrid 2, disk reuse | 0.640 | — | 448 | 18.61 | 25.045 | 0/4 |

All returned parseable JSON with the exact key and four entries. Whitespace counts exposed the length failures. No factual grading of the instruction descriptions was attempted. After a different request the engine restored 45,883 tokens from NVMe in 588.66 ms. The two Hybrid 2 response hashes matched. This checks one reuse case. It does not establish numerical parity with PP3 or a restart test of the hybrid.

### Decision on the hybrid

- Hybrid 2 took 83.240 seconds in the pipeline plus 5.910 for drain and state exchange. Hybrid 3 took 87.176 plus 6.222. Even deleting the measured handoff time leaves each pipeline slower than the entire PP3 time to first token. Improve stage throughput first. The two front stages prewarmed 2,748 and 3,259 experts in Hybrid 2, versus 4,608 on the tail. Measure misses and time per stage before changing ownership.
- Each USB4 limit tested (32, 16 and 8 outstanding descriptors per path) coincided with receive overflows. The Hybrid 2 replay switched from 16 to 8. The Hybrid 3 window included 26 overflow lines and 10 retransmit lines. Message counts cover different workloads. The settings changed together, so no individual speed effect can be inferred. First isolate completion handling on a fixed binary and payload. Require clean counters before a longer sweep.
- At the same 448-token reply length, Hybrid 2 would need at least 66.2 tokens/s to match the installed configuration, assuming the measured rates hold (`448 / (75.839 + 448 / 21.399 − 90.006)`). Even the old short reasoning result would fall short at this prompt length.
- Do not promote on a single short result. With the transport, quality and long-latency gates already failed, this trial did not claim 96K/124K recall, a frozen 38/40 score, four-stream stability, or a ten-cycle NPU soak.

### Hybrid verification and rollback

Release workspace build passed. The release suite passed 332 tests with 21 ignored, including the TCP length bounds and exact hidden-row coverage. Formatting and strict Clippy remained red on the same 27 baseline files and diagnostic categories. The new module produced no formatting or Clippy diagnostics. Installed binaries, services, model files and routes were restored and left unchanged after the trials.
