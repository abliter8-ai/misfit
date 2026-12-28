# Two machines as one: the layer pipeline

Two machines run one model: the main machine runs the first layers of every pass, the worker the rest and the
vocabulary head. Every layer runs the same code on the same inputs on whichever machine holds it, so the output is
bit for bit what one machine gives. Code: `model/src/runtime/pipe.rs`.

## Run it

Both machines need the same MISFIT version (0.1.18 speaks pipe protocol 16 and refuses an older one when it connects) and
the same model file (any path). The model is split by layers, not by file: each machine maps the whole file but only
ever reads its own layers from it, so each one's memory holds its half. Where the split falls is learned (half to start
with, then whatever balanced the two machines on earlier runs of that model).

In the desktop app: on the worker, tick "This is the second machine" on the Load screen, pick the network the main
machine reaches it on under "Wait for the first machine on", which shows once that box is ticked (it waits on
that one only), and load the model; the status line shows its
address. On the main machine, put that address in the Second machine box and load the same model. From a terminal:

On the worker:

    misfit-run <model.torc> serve-pipe=50052 ctx=16384

`ctx=` is the longest chat the worker will take (4096 if you leave it out). Make it at least the context the main
machine runs with, or longer chats fail on the worker. A worker reads no tokens, so it needs no tokens file, and it
runs on every core of the fastest class.

On the main machine, any misfit-run command with:

    MISFIT_PIPE=<worker address>:50052 misfit-run <model.torc> <tokens> <n> 8 block=64 ...

`misfit-server` takes `MISFIT_PIPE` the same way, and that is how you'd normally use it: start the worker, then the
server on the main machine.

A worker has no authentication: whoever can reach its port can use it. Run it on a link you trust, and on a machine
with other networks attached set `MISFIT_PIPE_BIND=<the link's address on the worker>` so it listens there only.

Any address the main machine can reach will do; a fast direct link (USB4, 10 GbE) helps. The worker resets at each new
run, and serves each of a server's slots (`MISFIT_SLOTS`) on a connection of its own.

## Memory

Each machine counts only its own layers when it decides whether the model fits in memory (GUIDE, Making it fast, step
9), so a model bigger than one machine can sit whole in the two. The main machine counts the layers up to the split it
learned on earlier runs, and the worker counts from the split it was last asked for (half the layers the first time),
both with two layers to spare. If the split then gives the worker more layers than it made room for, it says so and may
read slowly: start the worker again, or set `MISFIT_PIPE_SPLIT` to the same number on both machines. A machine without the
memory for its half streams its experts from its own disk.

## The NPU on both machines

`MISFIT_NPU=1` is set on each machine for itself. With Qwen4 (not Flash Next, unless `MISFIT_NPU_PIPE=1`) each machine then
works on a prompt block's two halves at the same time, one on its NPU and one on its CPU ([GUIDE.md](GUIDE.md), Making
it fast, step 5), and misfit-server reads prompts of 3,000 tokens or more in blocks of 2,048 (`MISFIT_BLOCK_LONG` overrides
it). Two Snapdragon X boxes over USB4 read the GSQ IQ3_XXS file at 635 tokens a second at 4k and 718 at 16k, and Q4_K_M at
680 and 757 (ToRc 0.1.18; 0.1.17: 396 and 422, 297 and 310).

## Settings

| Setting | Default | What it does |
|---|---|---|
| `MISFIT_PIPE=host:port` | off | use the worker |
| `MISFIT_PIPE_BIND=address` (worker) | every interface | the address the worker listens on |
| `MISFIT_PIPE_SPLIT=S` (both) | learned | the first layer the worker runs, and on the worker the layers it makes room in memory for; otherwise the balance learned on earlier runs of a model of this shape (saved in MISFIT's cache folder, %LOCALAPPDATA%\torc or ~/.cache/torc, running mean), else half |
| `MISFIT_PIPE_TIMEOUT=s` | 90 | the longest the main machine waits for a reply, or for a request to go out to a worker that has stopped reading; 0 waits for ever |
| `block=N` (misfit-run) | - | prompt block size: smaller blocks keep both machines busy |
| `MISFIT_PIPE_PULL=1` | off | gen mode: after the prompt, pull the worker's layer states back and reply on this machine alone |
| `MISFIT_CACHE_LAYERS=a-b` | this machine's half | the layers a machine loads ahead: its expert cache's warm set and its NPU's hot experts. By default the main machine takes 0 to S + 2 and the worker S - 2 to the end (S from `MISFIT_PIPE_SPLIT`, else the split of an earlier run, else half), so a split a layer or two off S is still covered; for two machines that differ, set `MISFIT_PIPE_SPLIT` on both. With `MISFIT_PIPE_PULL` or `MISFIT_PIPE_FALLBACK` the main machine loads every layer |
| `MISFIT_PIPE_TUNED=1` (main) | off | tune and run the pair as one: see below |
| `MISFIT_SLOTS=N` (main) | 1 | several chats at once: see below |
| `MISFIT_SLOT_SLICE=ms` (main) | 1000 | with slots, the least time a prompt is read before it gives way to a waiting chat |

## Several chats at once

With `MISFIT_SLOTS=N` the server holds N chats, each with its own state, and they take turns. Each chat has its own
connection to the worker, and with Qwen4 the worker runs one chat's half of a token while the main machine runs
another's. On two Snapdragon X boxes over USB4 with Qwen4-35B-A3B (Q4_K_M), one chat writes 23.5 tokens a second and
two at once about 43 between them. A long prompt gives a waiting chat a turn at least once a second
(`MISFIT_SLOT_SLICE`), so a new chat starts in about a second instead of waiting for the whole prompt. On the CPU every
reply is the same text as that chat alone.

## Tuning the pair

`misfit-tune` runs on the main machine, with the worker up. By default it measures the pair but only changes the main
machine's settings: the worker keeps its own (its tune file's one-machine values, or the rules), whatever the main
machine tries. With `MISFIT_PIPE_TUNED=1` on the main machine, each candidate of the settings both halves read (guided,
pinning, the reply's threads) runs on the worker too, and the values chosen are kept in the main machine's tune file
together with the worker they were measured with (its machine and whether its NPU is on). A server started with
`MISFIT_PIPE_TUNED=1` then sends the worker those values when it connects, and only if it is that same worker; any other
worker keeps its own. The worker's prompt block is the main machine's anyway, and the split is learned as before. A
worker goes back to its own values at every new connection. Both machines need a build of the same protocol (an older
one is refused at the hello). The switch is off until it has been measured on every two-machine model.

## When to use which

- Model bigger than one machine: both machines for everything. Each machine caches only its half of the experts.
- Model that fits one machine: both machines for the prompt, then `MISFIT_PIPE_PULL=1` so the reply runs on one machine
  (no network hop per token).
- MTP drafts work over two machines (the worker returns the hidden rows with the logits). A qwen4exp file (Qwen4,
  Flash Next) drafts through the pipeline with its own draft block, or with the one `MISFIT_MTP_FILE` names when the
  file has none: the reply is the same text as on one machine, written faster. `MISFIT_MTP=0` turns it off.
- With several conversations (`MISFIT_SLOTS`) a Qwen4 file's drafts are checked several at a time as one block through
  both machines, and the conversations hand each other the machines mid-pass: two of them write at about one
  machine's speed each (`MISFIT_PIPE_BLOCKDRAFT=0` goes back to one token a pass).
- Pictures go over two machines on Qwen3.5, Qwen3.6 and Qwen3 VL. Only the main machine needs the vision file
  (`MISFIT_MMPROJ`). With Qwen3 VL the main machine has to run at least the first 3 layers. A Qwen4 file takes a picture
  on one machine only and refuses it here. The desktop app offers Vision the same way.
- A long prompt's checkpoint is taken every 16,384 tokens (`MISFIT_CHECKPOINT`), inside the read, so it costs no speed: a
  smaller number only means less to read again after a dropped link.

## When the link drops or damages a frame

Every frame the two machines send each other ends with a check over its bytes and its number on the connection (since
ToRc 0.1.17). Windows has a USB4 network adapter check TCP's checksum itself, and a pair of Snapdragon X boxes measured
one segment's bytes delivered in another's place about once in 70 GB, with no error; the check makes that an error like
a dropped link. misfit-server then connects to the worker again and goes on: a prompt from its last checkpoint (taken at
the start of every stretch of 512 tokens or more, `MISFIT_CHECKPOINT_MIN`, then every 16,384), a reply from its prompt's
mark, without drafts. A short prompt with no checkpoint yet fails its request and the next request starts from zero;
misfit-run stops. The log says so each time ("arrived damaged or out of turn", with a count since the start).
`MISFIT_PIPE_DAMAGE=N` changes one byte of the Nth frame of rows a machine sends, to see it happen.

## Only the worker's half on the worker

The worker reads only its own layers, so it can hold only those: less to copy, and half the disk. Pick the split S
(the first layer the worker runs), then on the main machine:

    torc shard-plan <model.torc> S-999          (what that half holds, and its size)
    torc pack <model.torc> half.part S-999

Copy half.part to the worker and there run `torc unpack half.part <model.torc>` (a new file: it won't write over one
that exists). That writes a file of the model's full length holding only those layers' bytes (a sparse file, so the rest
takes no disk). Then, on the worker, `misfit check <model.torc> --layers S-999` checks those layers against their hashes
and writes `<model.torc>.layers`, which tells the engine the file is a half and keeps the split where it was cut. Set
`MISFIT_PIPE_SPLIT=S` on the main machine as well. With the whole file on both machines none of this is needed, and the
app assumes the whole file.

---

## Tensor Parallelism over USB4 RDMA (`NemoChonk-Nano 95B`)

Unlike the layer pipeline (`MISFIT_PIPE`), `NemoChonk-Nano` supports 2-box Tensor Parallelism (`MISFIT_TP_WORLD=2`) over native USB4/Thunderbolt `libibverbs` RDMA (`MISFIT_TP_RDMA=1`, 2 rails `MISFIT_RDMA_RAILS=2` on `usb4_rdma0`/`usb4_rdma1`, `256 KiB` chunks):

- **Sharding (`MISFIT_TP_MODE=smart`, default):** Replicates GDP-only and dense-FFN layers (`12` of `40` layers) to avoid extra RDMA syncs, and shards all `28` MoE layers (`512` routed experts + MQA `Q`/`O` + MoE-layer GDP projections) plus the 262K `Q4_K` vocabulary head (`head_half`, `131,072` rows per rank, 8-byte argmax gather). Only `57` syncs per decode pass (`0` blocking layer syncs) with async overlap (`MISFIT_TP_OVERLAP=1`).
- **Prefill Wire Compression (`MISFIT_TP_WIRE_PREFILL=q8`):** Keeps decode activations in `bf16` (`MISFIT_TP_WIRE=bf16`) while compressing prefill `all_reduce` payloads `>= 32,768` floats to `Q8` (`36 B / 32 floats`, cutting 20K prefill wire traffic `4,121.5 -> 2,318.9 MB` and `+16.5%–18.3%` prefill speed with greedy parity preserved).
- **Linux Hexagon NPU & Memory Settings (Snapdragon X Purwa 32 GB, `128K` ctx):** Leave `GGML_HEXAGON_MBUF` unset for the Linux default of `256,256`. The earlier `64,64` setting can fail during the 1024-token warmup. The historical two-machine run used `MISFIT_NPU_MAX_MB=1750` (falls back to `1380` if needed), `MISFIT_NPU_BUF_MB=128`, `MISFIT_FITQ2_EXP_MAX_MB=15360`, `MISFIT_FITQ2_EXP_PREWARM_MB=15360` (`8,706` top routed experts in `Q4_K+KLAY`), `MISFIT_KLAY_LARGE=1`, `MISFIT_PIN=1`, `MISFIT_KV=8`, `MISFIT_BLOCK=1024`, and pin USB4 controller IRQs off CPU 0 (e.g. `echo 80 > /proc/irq/$irq/smp_affinity`). Leaves `~4.1–5.4 GiB` free per box at full `131,072` context (`VmSwap=0`).
- **Persistent NVMe Prefix Marks (`MISFIT_NEMO_DISK_MARKS=1`):** Both ranks save and restore matched prefixes (`GDP conv+SSM` + `MQA KV/idx` + `MTP draft MQA` + `last_hidden`) atomically to NVMe (`MISFIT_MARK_DIR`, mode `0700`/`0600`), separating immutable pinned system/tool profiles (`pinned/`, `MISFIT_PROFILE_MARKS=64`, `MISFIT_PROFILE_MAX_MB=6144`) from rotating session marks (`MISFIT_MARKS=16`). Restores `126.6 MiB/rank` in `~0.48 s` (`~0.72 s` cold disk) with synchronized TP rollback on any corruption or missing peer checkpoint (`OP_DISK_MARK_SAVE` / `OP_DISK_MARK_LOAD`).

### Stable two-host decode with the s125 head

For the 40-layer Nano FITQ2 1.90 pack, the following settings gave a repeatable comparison
on two 32 GB Snapdragon X machines. Start with the two-rank RDMA setup above. Set the
same routing profile, expert budgets and arithmetic on both hosts. Keep the 8-bit KV
cache and use a separate mark directory for each configuration.

```sh
export MISFIT_TP_WORLD=2 MISFIT_TP_MODE=smart MISFIT_TP_RDMA=1 MISFIT_RDMA_RAILS=2
export MISFIT_TP_WIRE=bf16 MISFIT_TP_WIRE_PREFILL=q8 MISFIT_TP_SHARD_GDP=0
export MISFIT_BLOCK=1024 MISFIT_DECODE_THREADS=7 MISFIT_PIN=1 MISFIT_KMM_MIN=4
export MISFIT_FITQ2_DENSE_CACHE=q4_k MISFIT_FITQ2_EXP_CACHE=q4k_lay
export MISFIT_FITQ2_EXP_PROFILE="${EXPERT_COUNTS_TSV:?Set the local routing profile path}"
export MISFIT_FITQ2_EXP_MAX_MB=15360 MISFIT_FITQ2_EXP_PREWARM_MB=15360
export MISFIT_FITQ2_EXP_PROMOTE_MIN_N=4097 MISFIT_FITQ2_EXP_TAIL=none MISFIT_FITQ2_BATCH_EXACT=0
export MISFIT_MTP=3 MISFIT_MTP_CONF=0.60 MISFIT_MTP_DRAFT_V=65536
export MISFIT_MTP_SMART_VOCAB=1 MISFIT_MTP_TAIL=2048 MISFIT_SUFFIX_DRAFT=1
```

Look for 8,706 profile-prewarmed experts per rank and a 108 MiB Tekken draft table on rank 0.
The promotion threshold exceeds the 4,096-token block limit. This keeps the initial set of
repacked trunk experts fixed across requests. Prewarming still runs. Later requests can
otherwise move additional experts from FITQ2 to Q4_K and change greedy output.

The 65,536 entries limit the draft projection. The verifier retains the full 262,144-token
vocabulary. Test 32,768 entries with the same prompts if draft cost dominates.
Count accepted tokens per pass as well as the percentage accepted. Shorter proposals can
raise the percentage while increasing the number of passes. Compare identical cache states.
These settings trade batch-invariant arithmetic for speed. Check prompt-specific quality
and available memory before serving long contexts.

## Three-stage prefill and two-host decode

This experimental mode targets the 40-layer NemoChonk Nano FITQ2 model on three Linux ARM64 hosts.
Use the same build and weights on all three. Select 8-bit KV, a context of at most 131,072 tokens,
and a separate mark directory for each layout. Start with the same settings on each rank.

```sh
export MISFIT_TP_WORLD=3 MISFIT_TP_MODE=pp3_tp2 MISFIT_PIPE_SPLIT=14,27
export MISFIT_BLOCK=1024 MISFIT_MTP=4 MISFIT_MTP_TAIL=2048
```

Set `MISFIT_TP_RANK` to 0 for the server and 1 and 2 for the two `misfit-run serve-tp` workers.
Ranks 0 and 1 use the same `MISFIT_TP_ADDR` with two USB4 RDMA rails. Set rank 1's
`MISFIT_TP_NEXT_ADDR` and rank 2's `MISFIT_TP_ADDR` to the same wired TCP endpoint on rank 1.
Set `MISFIT_TP_RDMA=0` on rank 2. Start both workers and the server. Check the connections and
NPU warm-up on each host before sending a request.

For a cold prompt the stages process layers 0–13, 14–26 and 27–39. Rank 2 sends its recurrent
state, attention cache, index and final hidden rows to rank 1. The first two ranks exchange
complementary state, check the token position and process the final two prompt tokens.
Rank 0 runs the model's embedded MTP head. Rank 2 sits idle during generation.
The first two ranks share the output projection and selected mixers. Routed experts in layers
0–26 stay on their original host. Both ranks hold half-width experts for layers 27–39.
This avoids loading a second set of expert weights at the switch.

The server uses the two-host path directly for short prompts, prefix hits, new pinned system
profiles, and draft settings that require more hidden rows than one maximum block can hold.
An MTP tail of zero requests full history and also uses that path. For a cold test, look for
`nemochonk three-stage:` with the prefix length, tail length and handoff time. Include pipeline
drain and checkpoint time when comparing time to first token. Test visible answers and memory
headroom before selecting this mode. The split can change floating-point results and draft acceptance.
