Prebuilt llama.cpp with the `mistral-mosaic` architecture, for the GGUF files of [MistralMosaic-24B-v2](https://huggingface.co/Eureka-COM/MistralMosaic-24B-v2-GGUF). Upstream llama.cpp cannot load these GGUF files.

This is llama.cpp commit `6d8a888` with one patch (`patch/mistral-mosaic.patch` in the model repository). See [MOSAIC.md](https://github.com/Eureka-COM/llama.cpp-mosaic/blob/mosaic/MOSAIC.md).

| Package | For |
|---|---|
| `llama-<tag>-bin-win-cuda-13.5-x64.zip` | Windows, NVIDIA GPU incl. RTX 50xx (needs a recent driver) |
| `llama-<tag>-bin-win-cuda-12.4-x64.zip` | Windows, NVIDIA GPU up to RTX 40xx, older drivers |
| `llama-<tag>-bin-win-cpu-x64.zip` | Windows, CPU only |
| `llama-<tag>-bin-ubuntu-cuda-12.8-x64.tar.gz` | Linux, NVIDIA GPU incl. RTX 50xx |
| `llama-<tag>-bin-ubuntu-cpu-x64.tar.gz` | Linux, CPU only |

The CUDA packages include the CUDA runtime libraries. Unpack and run, for example:

```
llama-completion -m MistralMosaic-24B-v2-Q4_K_M.gguf -c 8192 -ngl 99 -fa on -no-cnv -p "The three primary colors of light are" -n 32 --temp 0
```

MistralMosaic-24B-v2 is a base model (not instruction-tuned). Use `-no-cnv` and plain text prompts.
