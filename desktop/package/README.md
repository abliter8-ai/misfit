# MISFIT

Run large language models locally on the hardware you already own. MISFIT is a
Rust inference engine and desktop app for tested abliter8 FITQ2 models. It grew
from the Snapdragon Linux fork of [Rendeverance/ToRc](https://github.com/Rendeverance/ToRc);
the upstream authorship, history, notices and licences remain part of this
distribution.

## Start

1. Open `MISFIT` (`MISFIT.exe` on Windows).
2. Choose a `.torc` model or a GGUF. The app checks the required space before
   converting a GGUF.
3. Use Auto-tune once, then load the model and chat.

The `models` folder is the first place MISFIT looks. Existing ToRc portable
folders, settings, chats, profiles and `.torc` files remain valid. The app also
keeps the legacy `ToRc` executable alias and `torc-*` engine aliases for scripts
and installed clients.

## Engine commands

The new commands and their aliases accept the same arguments.

| MISFIT command | Legacy alias | Purpose |
|---|---|---|
| `engine/misfit-server` | `engine/torc-server` | Chat server |
| `engine/misfit-run` | `engine/torc-run` | Two-machine worker |
| `engine/misfit-chat` | `engine/torc-chat` | One ChatML turn |
| `engine/misfit-tune` | `engine/torc-tune` | Auto-tuning |
| `engine/misfit` | `engine/torc` | Convert, inspect and plan models |
| `engine/misfit-hwscan` | `engine/hwscan` | Hardware discovery |

## Hardware notes

The optional Snapdragon NPU tier needs a compatible Hexagon backend. Vision
models need their matching projector. The Linux app requires WebKitGTK 4.1.
Read [migration and rollback](docs/migration.md) before changing an existing
installation.

## Updates and data

The upstream ToRc updater is disabled in MISFIT. It does not contact the ToRc
GitHub release feed or install an upstream archive. A future MISFIT updater must
provide a signed feed, artifact identity and tested rollback before it is
enabled. Update settings are retained for legacy compatibility but have no
effect.

Portable data stays beside the app: `data`, `chats`, `models`, `primers`,
`mcps`, `tools` and `workspace`. Auto-tune state may also be stored in the
platform cache directory. Move the complete folder to move a portable install.

## Licences

MISFIT is distributed under MIT or Apache-2.0. See the bundled third-party
notices and application licences. The Bitcount, IBM Plex Mono and Bebas Neue
font licence files are bundled beside the app. Models retain their own terms.
