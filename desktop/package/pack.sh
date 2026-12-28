#!/usr/bin/env bash
# pack.sh <out dir> <platform> <app exe> <engine bin dir> <repo>: lays out the portable MISFIT folder and zips it.
# The root holds the app, the README and the licences; chats, data, docs, engine, mcps, models, primers, tools and
# workspace are folders beside it. A Windows on ARM build made with llvm-mingw needs libunwind.dll and
# WebView2Loader.dll beside the app (libunwind beside the engine too): they are copied, with their licences, when
# they sit beside the app or in the engine bin dir. Linux binaries are stripped of debug info on the way in.
set -euo pipefail
out=$1 plat=$2 app=$3 bin=$4 repo=$5 PY=${PY:-python3}
ext=; [[ $plat == windows-* ]] && ext=.exe
# the version: VERSION if set (the release workflow passes the tag's), else the desktop app's own
ver=${VERSION:-$(sed -n 's/^version = "\(.*\)"/\1/p' "$repo/desktop/Cargo.toml" | head -1 | tr -d '\r')}
name=MISFIT-$ver-$plat
root=$out/$name
mkdir -p "$root"/{chats,data,docs,engine,mcps,models,primers,tools,workspace}
cp "$app" "$root/MISFIT$ext"
# New names are required primary inputs. Ship old names as aliases for existing profiles and scripts.
cp "$root/MISFIT$ext" "$root/ToRc$ext"
for pair in "misfit-server:torc-server" "misfit-run:torc-run" "misfit-tune:torc-tune" "misfit-chat:torc-chat" "misfit:torc" "misfit-hwscan:hwscan"; do
  branded=${pair%%:*} legacy=${pair##*:}
  src="$bin/$branded$ext"
  [[ -f "$src" ]] || { echo "missing required branded binary $src" >&2; exit 1; }
  cp "$src" "$root/engine/$branded$ext"
  cp "$src" "$root/engine/$legacy$ext"
done
# (macOS: the cargo profiles already strip, and a re-strip would break the binaries' ad-hoc signature)
if [[ -z $ext && $plat != macos-* ]]; then strip --strip-debug "$root/MISFIT" "$root/ToRc" "$root"/engine/*; fi
dlls=
for dll in libunwind.dll WebView2Loader.dll; do
  for from in "$(dirname "$app")" "$bin"; do
    if [[ -f $from/$dll ]]; then cp "$from/$dll" "$root/"; dlls=1; break; fi
  done
  # an exe that imports the DLL names it; an MSVC build links both in and needs neither
  if [[ ! -f $root/$dll ]] && grep -qaF "$dll" "$app"; then
    echo "$dll is in neither $(dirname "$app") nor $bin, and the app needs it beside it" >&2
    exit 1
  fi
done
[[ -f $root/libunwind.dll ]] && cp "$root/libunwind.dll" "$root/engine/"
cp "$repo"/{LICENSE-MIT,LICENSE-APACHE,NOTICE,THIRD-PARTY-NOTICES.md,THIRD-PARTY-LICENSES.md} "$root/"
cp "$repo"/desktop/package/{README.md,THIRD-PARTY-LICENSES-APP.md} "$root/"
cp "$repo"/docs/migration.md "$root/docs/migration.md"
cp "$repo"/ui/assets/{Licence-Bitcount.txt,Licence-Plex.txt,Licence-BebasNeue.txt} "$root/"
[[ -n $dlls ]] && cp "$repo/desktop/package/THIRD-PARTY-DLLS.md" "$root/"
cp "$repo"/{GUIDE.md,AGENTS.md,SPEC.md,SWITCHES.md,AUTOTUNE.md,TWO-BOX.md,EXPERT-CACHE.md,FORMAT.md,RESULTS.md} "$root/docs/"
cp "$repo/CHANGELOG.md" "$root/docs/"
# SPEC.md links to it as docs/vision-vs-llama-cpp.md
mkdir -p "$root/docs/docs" && cp "$repo/docs/vision-vs-llama-cpp.md" "$root/docs/docs/"
# in the zip these two lie beside the app, one folder up from the guide
sed -i.bak 's#](docs/migration.md)#](migration.md)#g; s/](THIRD-PARTY-/](..\/THIRD-PARTY-/g' "$root/docs/GUIDE.md" && rm "$root/docs/GUIDE.md.bak"
if [[ -n $ext ]]; then eol=$'\r\n' torc='engine\misfit.exe'; else eol=$'\n' torc=engine/misfit; fi
printf "%s$eol" 'MISFIT runs .torc models. Open a GGUF in the app and it converts it, or run:' \
  "  $torc convert-gguf <in.gguf> <out.torc>" > "$root/models/PUT YOUR MODELS HERE.txt"
# Python's zipfile keeps the Unix execute bits, which Compress-Archive drops.
(cd "$out" && rm -f "$name.zip" && $PY -m zipfile -c "$name.zip" "$name")
ls -la "$out/$name.zip"
