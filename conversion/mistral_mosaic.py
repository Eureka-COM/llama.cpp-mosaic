from __future__ import annotations

from typing import Iterable

from .base import ModelBase, gguf, logger
from .llama import LlamaModel

from torch import Tensor


# MistralMosaic (Two-stage Memory Mosaics+ on Mistral), e.g. Eureka-COM/MistralMosaic-24B-v2
@ModelBase.register("MistralMosaicForCausalLM")
class MistralMosaicModel(LlamaModel):
    model_arch = gguf.MODEL_ARCH.MISTRAL_MOSAIC

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        mos = self.hparams["mosaics"]
        assert mos.get("layout") == "short_flat", mos.get("layout")
        assert mos.get("short_memory_type") == "attention" and mos.get("long_memory_type") == "mosaics"
        assert mos.get("long_key_feature") == "plain" and mos.get("cluster_key_feature") == "plain"
        assert mos.get("memory_gate") is True
        assert mos.get("n_cluster_heads") == mos["n_long_heads"]
        # the short memory has one key/value head per query head (no GQA)
        self.hparams["num_attention_heads"] = mos["n_short_heads"]
        self.hparams["num_key_value_heads"] = mos["n_short_heads"]
        self.hparams["head_dim"] = mos["head_dim"]

    def set_vocab(self):
        if (self.dir_model / "tokenizer.json").is_file() or (self.dir_model / "tokenizer.model").is_file() \
                or (self.dir_model / "tekken.json").is_file():
            return super().set_vocab()
        # test models without a tokenizer
        logger.info("gguf: no tokenizer found, writing a model without vocabulary")
        self.gguf_writer.add_tokenizer_model("none")

    def set_gguf_parameters(self):
        super().set_gguf_parameters()
        mos = self.hparams["mosaics"]
        arch = self.gguf_writer.arch
        self.gguf_writer.add_sliding_window(mos["short_mem_window_size"])
        self.gguf_writer.add_uint32(f"{arch}.mosaic.long_head_count", mos["n_long_heads"])
        self.gguf_writer.add_uint32(f"{arch}.mosaic.skip", mos["long_mem_skip_size"])
        self.gguf_writer.add_float32(f"{arch}.mosaic.norm_rms_epsilon", mos["norm_eps"])
        theta = mos.get("short_mem_rope_theta")
        rope = self.hparams.get("rope_parameters", {}).get("rope_theta", self.hparams.get("rope_theta"))
        assert theta == rope, (theta, rope)

    _names = {
        "input_layernorm.weight":          "blk.{bid}.attn_norm.weight",
        "short.wq.weight":                 "blk.{bid}.attn_q.weight",
        "short.wk.weight":                 "blk.{bid}.attn_k.weight",
        "short.wv.weight":                 "blk.{bid}.attn_v.weight",
        "short.wo.weight":                 "blk.{bid}.attn_output.weight",
        "attention_norm.weight":           "blk.{bid}.mosaic_norm.weight",
        "post_attention_layernorm.weight": "blk.{bid}.ffn_norm.weight",
        "mlp.gate_proj.weight":            "blk.{bid}.ffn_gate.weight",
        "mlp.up_proj.weight":              "blk.{bid}.ffn_up.weight",
        "mlp.down_proj.weight":            "blk.{bid}.ffn_down.weight",
    }
    _mem = {
        "proj_kf.weight":     "k.weight",
        "proj_v.weight":      "v.weight",
        "proj_out.weight":    "out.weight",
        "value_interp":       "interp.weight",
        "bandwidth_bias":     "bw_bias.weight",
        "bandwidth_scale":    "bw_scale.weight",
        "bandwidth_exponent": "bw_exp.weight",
        "value_scale":        "vscale.weight",
    }

    def modify_tensors(self, data_torch: Tensor, name: str, bid: int | None) -> Iterable[tuple[str, Tensor]]:
        if name == "model.embed_tokens.weight":
            yield ("token_embd.weight", data_torch)
            return
        if name == "model.norm.weight":
            yield ("output_norm.weight", data_torch)
            return
        if name == "lm_head.weight":
            yield ("output.weight", data_torch)
            return

        assert bid is not None and name.startswith(f"model.layers.{bid}."), name
        rest = name[len(f"model.layers.{bid}."):]

        if rest in self._names:
            yield (self._names[rest].format(bid=bid), data_torch)
            return

        mem, _, part = rest.partition(".")
        if mem in ("long", "cluster") and part in self._mem:
            yield (f"blk.{bid}.mosaic_{mem}_{self._mem[part]}", data_torch)
            return

        raise ValueError(f"unexpected tensor {name}")
