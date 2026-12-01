# llama.cpp-mosaic

llama.cpp with the `mistral-mosaic` architecture, to run the GGUF files of [MistralMosaic-24B-v2](https://huggingface.co/Eureka-COM/MistralMosaic-24B-v2-GGUF) (Memory Mosaics in place of attention). Upstream llama.cpp cannot load these files.

- Base: llama.cpp commit `6d8a8886fa44a4a404c58ace93052ea680193981`
- Change: one patch, the same as `patch/mistral-mosaic.patch` in the model repository. Only `src/`, `include/llama.h`, the GGUF converter and one example change; ggml and its backends are not changed.
- Branch `mosaic` has the patch. The upstream CI workflows are removed here; `.github/workflows/mosaic-release.yml` builds the release packages.

## Prebuilt binaries

See [Releases](https://github.com/Eureka-COM/llama.cpp-mosaic/releases). Windows (CUDA 13.5, CUDA 12.4, CPU) and Linux (CUDA 12.8, CPU), x64. The CUDA packages include the CUDA runtime libraries.

## Build from source

```bash
git clone -b mosaic https://github.com/Eureka-COM/llama.cpp-mosaic.git
cd llama.cpp-mosaic
cmake -B build -DGGML_CUDA=ON          # or without -DGGML_CUDA=ON for the CPU only
cmake --build build -j --config Release --target llama-completion llama-server
```

## Run

```bash
./build/bin/llama-completion -m MistralMosaic-24B-v2-Q4_K_M.gguf -c 8192 -ngl 99 -fa on -no-cnv \
    -p "The three primary colors of light are" -n 32 --temp 0
```

- MistralMosaic-24B-v2 is a base model, not instruction-tuned. Use `-no-cnv` and plain text prompts. It does not follow chat instructions.
- Set `-c`. The long memory keeps about 0.78 MiB per token of context.
- Limits (from the model card): one document per sequence in the command-line tools; a sequence cannot be cut back to an earlier position, so a server reuses no cached prompt prefix; no context shifting.

## License

llama.cpp is MIT (`LICENSE`). The model is Apache-2.0.
