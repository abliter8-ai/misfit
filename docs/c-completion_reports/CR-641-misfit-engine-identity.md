# CR-641 · MISFIT engine identity

28 December 2026 · Public, PII-scrubbed copy

## Delivered

[abliter8-ai/misfit](https://github.com/abliter8-ai/misfit) is the original repository, ID `1513095862`. GitHub retained the fork relationship to Rendeverance/ToRc. The former web URL returned 301 then 200. Both Git URLs resolved to [33218c4](https://github.com/abliter8-ai/misfit/commit/33218c4f0cb3ad4c24547b0c518c56634fc900d4). There were zero tags before and after the change. GitHub reported no workflow runs for the push. No release, Hub upload, fleet upgrade or change to serving occurred.

- [9e74de0](https://github.com/abliter8-ai/misfit/commit/9e74de04c696b6ee1e53a2859a9bea7579ef1286) contains the identity, commands, desktop, status page, documentation, release packaging and compatibility paths.
- [64807e4](https://github.com/abliter8-ai/misfit/commit/64807e486e73f521b4668da81907d04095f1ebb2) fixes narrow-screen table width and recognises both legacy and current engine notices.
- [33218c4](https://github.com/abliter8-ai/misfit/commit/33218c4f0cb3ad4c24547b0c518c56634fc900d4) records the six file checks and separates the Nano exports. [Project data](../abliter8/repo.json) includes the pins, inputs and results.

The source control baseline stayed intact on local branch `ip638-pre-misfit` at `921dfdf7475758394662bab2f94bf6d57f94ed85` alongside saved source bundles, test logs, and checksums. The new origin and original upstream remain separate.

## What the tests established

| Test | Result |
| --- | --- |
| Source control on Apple M1 Max host (64 GB, macOS), Rust 1.101.0 | Four transport, one exact output head and one switch test passed before the rename. Built the original CLI, runner and server. |
| Engine | Release workspace ran 330 passing tests with 21 ignored and zero failures. This includes shared tests compiled under both executable names. The final affected library and server tests passed. Saved-chat, mark round trip and rejection, profile, API, tools and image handling have test coverage. |
| Desktop | 17 tests passed. Formatting and strict Clippy passed for the desktop crate. Renderer script syntax passed. Five notice cases passed for legacy and current messages. The native application built, with the upstream engine updater disabled. |
| Real model | Converted the LFM2.5 8B A1B Q4_K_M scratch GGUF with the control and renamed CLI. Both outputs were exactly 5,155,717,120 bytes and matched byte for byte. Cross-checks against the input passed for 184 tensors and 706 packs. |
| Real HTTP and rollback | Ran the old server on new data and both packaged names against the conversion fixtures. All returned 391 for 17 × 23 over chat, Responses and Anthropic Messages. Token counting returned 23. Streaming terminated correctly. Model IDs, health, slots, metrics, settings export and import, both status routes and assets passed. A 24-token trial exhausted the budget in reasoning. The identical 192-token runs produced a visible answer on all three. No synthetic key appeared in the logs. |
| Legacy consumers | Unmodified pre-rename benchmark client and new client each wrote a 128-token row with settings, the correct engine owner and the same model ID. Three PP unit files matched the original bytes and their commands existed in the package. These units were not restarted. |
| Mac ZIP | Verified the archive checksum, extracted it, checked seven executable pairs, ad hoc signatures, permissions, licences, CLI exit codes, architecture list and tokenizer. The final ZIP's engine directory matches the API-tested one byte for byte. No notarisation, native GUI session or Windows/Linux ZIP qualification is claimed. |
| Visuals | The live GitHub hero loaded at 1800 pixels. Table width matched available space at 390 and 1440 pixel viewports. Desktop and status previews used captured assets and a mocked bridge. At 390 pixels the message field now has 364 pixels available. The [sharing image](../abliter8/social-card.png) is public and byte-verified. |
| Running nodes | Node 0, Node 1 and Node 2 retained the same PIDs, zero restarts and the same executable SHA-256 values during the rename check. |
| Remaining checks | Workspace formatting flagged the same 27 files on the original and updated sources. Strict workspace Clippy failed on the same baseline diagnostics in both builds. No broad kernel or formatting changes were included. Staged Gitleaks checks and the private card scan passed. |

## Card evidence

Inspected 37 pinned cards. Staged only the six SNAP-GGUF exports. Each has a separate visual, AGENTS note, README and matching embedded and standalone JSON. The original YAML, card data and snapFIT measurements remain intact. All 33 shard names, sizes and digest entries matched the stored manifests. The Nano file was also hashed in full. An isolated Linux x86-64 build of `64807e4` used Rust 1.101.0 after the existing compiler rejected `atomic_try_update`. The host default stayed at 1.94.1.

| Pinned SNAP-GGUF | Result of the actual planning command |
| --- | --- |
| Nano 1.90 | Accepted, 40 layers. |
| Inkling 2 Mini 3.5 | Accepted, 24 layers. |
| Qwen3.8 27B Heretic 2.5 and 3.5 | Both accepted, 64 layers. |
| Gemma 4 12B 2.5 and 3.5 | Both rejected at layer 0. The current Gemma graph expects routed experts, and this variant is dense. |

Planning establishes file recognition only. No new generation or speed result applies to those six exports.

The pinned Nano revision `edfed8cae395c09bbcb9825dd58aaffefcca9ba3` holds a 26,657,021,964-byte GGUF with SHA-256 `d1f31991d5d0435bfa7c84a1492fd319660126f45bdae823ea5a84893ab11d4c`. Its 1,048 tensor entries end at block 39. There are zero next-token prediction entries. The live layout-3 headers on all three devices reported model ID `10a0e66c99fb7f93b8b99a9af36948d3ff4330bb12b08c17d0e1d3ac83c45d48` and a single 26,694,656,000-byte source named `nemochonk-nano-fitq2-1.90bpw-snap-v2-s125.gguf`. The source digest field was empty. The tensor listing has block 40 and its next-token head. Those sources differ by 37,634,036 bytes.

The historical two-box log records that head with depth four. The 50.42 tokens/s observation used 256 generated tokens in 73 passes, kept 182 of 267 drafts and ended with empty visible content. This remains a measured reasoning rate on that specific build.

## Reproduce or reverse

```sh
cd <repo-root>
cargo build --locked --release --workspace
cargo test --locked --release --workspace
cargo fmt --all -- --check
cargo clippy --locked --release --workspace --all-targets -- -D warnings
cargo fmt --manifest-path desktop/Cargo.toml -- --check
cargo clippy --locked --release --manifest-path desktop/Cargo.toml --all-targets -- -D warnings
cargo test --locked --release --manifest-path desktop/Cargo.toml
./target/release/misfit-server --archs
git ls-remote https://github.com/abliter8-ai/torc.git refs/heads/main
```

[Migration and rollback](../migration.md) covers the original executable paths, settings and stores. Restore the original app against its saved copy after closing MISFIT. For a repository reversal, rename the same GitHub repository back to `torc` and update origin. Do not create a replacement repository under the redirect. Keep the hardware work and upstream runtime updates separate.
