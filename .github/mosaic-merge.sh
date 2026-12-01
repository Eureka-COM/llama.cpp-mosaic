#!/bin/bash
# Make the release packages from the build artifacts in $1. Writes llama-$TAG-bin-*.{zip,tar.gz} to the current dir.
set -euo pipefail
A=$1
ls -laR "$A" | head -60

# find a payload by name: a file, or a directory that holds the file or the unpacked contents
get() {
  local name=$1 dst=$2 p
  p=$(find "$A" -name "$name" | head -1)
  if [ -z "$p" ]; then echo "missing $name"; exit 1; fi
  mkdir -p "$dst"
  if [ -f "$p" ]; then
    case "$name" in *.zip) unzip -q -o "$p" -d "$dst" ;; *) tar -xzf "$p" -C "$dst" ;; esac
  elif [ -f "$p/$name" ]; then
    case "$name" in *.zip) unzip -q -o "$p/$name" -d "$dst" ;; *) tar -xzf "$p/$name" -C "$dst" ;; esac
  else
    cp -r "$p"/. "$dst"/
  fi
}

get llama-bin-win-cpu-x64.zip w-cpu
(cd w-cpu && zip -qr "../llama-$TAG-bin-win-cpu-x64.zip" .)
for v in 12.4 13.5; do
  rm -rf "w-$v" && cp -r w-cpu "w-$v"
  get "cuda-win-$v-x64.zip" "w-$v"
  (cd "w-$v" && zip -qr "../llama-$TAG-bin-win-cuda-$v-x64.zip" .)
done
for k in cpu cuda-12.8; do
  f=$(find "$A" -name "llama-*-bin-ubuntu-$k-x64.tar.gz" -type f | head -1)
  if [ -n "$f" ]; then
    rm -rf "u-$k" && mkdir "u-$k" && tar -xzf "$f" -C "u-$k"
  else
    get "llama-*-bin-ubuntu-$k-x64.tar.gz" "u-$k"
  fi
  # re-pack under the release tag name
  inner=$(ls "u-$k")
  if [ "$(echo "$inner" | wc -l)" = 1 ] && [ -d "u-$k/$inner" ]; then src="u-$k/$inner"; else src="u-$k"; fi
  tar -czf "llama-$TAG-bin-ubuntu-$k-x64.tar.gz" --transform "s,^\.,llama-$TAG," -C "$src" .
done
ls -la llama-"$TAG"-bin-*
