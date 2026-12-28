# Move from ToRc to MISFIT

The repository moved in place. A checkout can keep its current directory name and history.

```sh
git remote set-url origin https://github.com/abliter8-ai/misfit.git
git remote -v
```

Keep the original [ToRc upstream](https://github.com/Rendeverance/ToRc) separate. For a source rollback, the [last pre-rename revision](https://github.com/abliter8-ai/misfit/commit/921dfdf7475758394662bab2f94bf6d57f94ed85) can be built in a separate worktree.

## Commands and interfaces

| New installs | Existing installs |
| --- | --- |
| `misfit`, `misfit-server`, `misfit-run` | `torc`, `torc-server`, `torc-run` |
| `misfit-chat`, `misfit-tune`, `misfit-hwscan` | `torc-chat`, `torc-tune`, `hwscan` |
| `MISFIT_*` | `TORC_*` |
| `/misfit/status`, `/misfit/settings` | `/torc/status`, `/torc/settings` |
| `MISFIT` desktop | `ToRc` in the same package |

The command arguments are unchanged. Explicit command options take priority where supported. The engine reads the environment once, with `MISFIT_*` ahead of `TORC_*`, then uses saved tuning and defaults. Conflicting spellings produce one warning per name without values. The saved profile still uses the original field names. Keep request-level sampling and tool options in the request.

Existing model IDs, including `llamacpp:` names, API keys, ports, service names and environment file paths can stay in place. The status aliases share access checks. Keep internal Cargo names such as `torc-model` in build scripts.

## Keep a rollback copy

1. Stop the previous app and its server cleanly. Save the original program folder, settings, chat data, profiles and model paths. Keep the original files unchanged.
2. Unpack MISFIT into a separate directory. For a portable installation, copy the data folders you use, including `data`, `chats`, `models`, `primers`, `mcps`, `tools` and `workspace`. Leave the old binaries and updater files in the old folder. Large models can be opened from their existing paths.
3. For platform app data, MISFIT uses `ai.abliter8.misfit` and can find the legacy `dev.torc.desktop` directory if the new one is absent. If both exist, the new one wins. Back up the legacy directory before first use or copy it to the new location to isolate changes. MISFIT locks its data directory while open. Older builds do not honour that lock. Never open both against one store.
4. Run `misfit check model.torc`, start the server on a spare local port and try a known conversation. Compare `/health`, the model ID and both settings routes. Check the original profile before saving any new tuning. Tuning files can share the original platform cache.
5. For rollback, close MISFIT, restore the previous program and its saved data, then repeat the same checks. Leave service definitions and model paths as they were. To reverse a Git remote change after a repository rollback, use `git remote set-url origin https://github.com/abliter8-ai/torc.git`.

The model extension stays `.torc` with layout 3. Compatible `TORCMRK1` states keep their original identifiers. If the engine rejects a different model or state layout, retain the old store, start a fresh session and rebuild the cache from the prompt. Changing a filename cannot convert an incompatible state.

## Updates

The MISFIT desktop app has no active engine update feed. It cannot install an upstream ToRc archive. Build from the project source or use a verified MISFIT package when one is available. The separate ToolFunnel installer is independent of engine updates.
