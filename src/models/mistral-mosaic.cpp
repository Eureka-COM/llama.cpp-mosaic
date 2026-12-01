#include "models.h"

#include "llama-kv-cache-mosaic.h"

#include <cfloat>

// MistralMosaic (Two-stage Memory Mosaics+ on Mistral): per layer
//   x = x + short(norm(x))                      attention over the last n_swa tokens of the document
//   h = mosaic_norm(x)
//   x = x + long(h) [+ cluster(h)]              Mosaics: q = beta(n)*k, keys at least n_skip back / earlier documents
//   x = x + ffn(ffn_norm(x))

void llama_model_mistral_mosaic::load_arch_hparams(llama_model_loader & ml) {
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);
    ml.get_key(LLM_KV_ATTENTION_SLIDING_WINDOW,    hparams.n_swa);
    ml.get_key(LLM_KV_MOSAIC_LONG_HEAD_COUNT,      hparams.mosaic_n_head_long);
    ml.get_key(LLM_KV_MOSAIC_SKIP,                 hparams.mosaic_skip);
    ml.get_key(LLM_KV_MOSAIC_NORM_EPS,             hparams.mosaic_norm_eps);

    GGML_ASSERT(hparams.n_swa > 0);
    hparams.swa_type = LLAMA_SWA_TYPE_STANDARD;

    type = LLM_TYPE_UNKNOWN;
}

void llama_model_mistral_mosaic::load_arch_tensors(llama_model_loader &) {
    LLAMA_LOAD_LOCALS;

    const int64_t n_head_l = hparams.mosaic_n_head_long;
    const int64_t n_embd_l = n_embd_head_k * n_head_l;

    tok_embd = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), {n_embd, n_vocab}, 0);

    output_norm = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM, "weight"), {n_embd}, 0);
    output      = create_tensor(tn(LLM_TENSOR_OUTPUT,      "weight"), {n_embd, n_vocab}, 0);

    for (int i = 0; i < n_layer; ++i) {
        auto & layer = layers[i];

        // short memory; wv holds the values and one gate per head
        layer.attn_norm = create_tensor(tn(LLM_TENSOR_ATTN_NORM, "weight", i), {n_embd}, 0);
        layer.wq = create_tensor(tn(LLM_TENSOR_ATTN_Q,   "weight", i), {n_embd, n_embd_head_k * n_head}, 0);
        layer.wk = create_tensor(tn(LLM_TENSOR_ATTN_K,   "weight", i), {n_embd, n_embd_head_k * n_head}, 0);
        layer.wv = create_tensor(tn(LLM_TENSOR_ATTN_V,   "weight", i), {n_embd, n_embd_head_v * n_head + n_head}, 0);
        layer.wo = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "weight", i), {n_embd_head_v * n_head, n_embd}, 0);

        layer.mosaic_norm = create_tensor(tn(LLM_TENSOR_MOSAIC_NORM, "weight", i), {n_embd}, 0);

        // long memory
        layer.mosaic_long_k        = create_tensor(tn(LLM_TENSOR_MOSAIC_LONG_K,        "weight", i), {n_embd, n_embd_l}, 0);
        layer.mosaic_long_v        = create_tensor(tn(LLM_TENSOR_MOSAIC_LONG_V,        "weight", i), {n_embd, n_embd_l + n_head_l}, 0);
        layer.mosaic_long_out      = create_tensor(tn(LLM_TENSOR_MOSAIC_LONG_OUT,      "weight", i), {n_embd_l, n_embd}, 0);
        layer.mosaic_long_interp   = create_tensor(tn(LLM_TENSOR_MOSAIC_LONG_INTERP,   "weight", i), {n_head_l}, 0);
        layer.mosaic_long_bw_bias  = create_tensor(tn(LLM_TENSOR_MOSAIC_LONG_BW_BIAS,  "weight", i), {n_head_l}, 0);
        layer.mosaic_long_bw_scale = create_tensor(tn(LLM_TENSOR_MOSAIC_LONG_BW_SCALE, "weight", i), {n_head_l}, 0);
        layer.mosaic_long_bw_exp   = create_tensor(tn(LLM_TENSOR_MOSAIC_LONG_BW_EXP,   "weight", i), {n_head_l}, 0);
        layer.mosaic_long_vscale   = create_tensor(tn(LLM_TENSOR_MOSAIC_LONG_VSCALE,   "weight", i), {n_head_l}, 0);

        // cluster memory
        layer.mosaic_cluster_k        = create_tensor(tn(LLM_TENSOR_MOSAIC_CLUSTER_K,        "weight", i), {n_embd, n_embd_l}, 0);
        layer.mosaic_cluster_v        = create_tensor(tn(LLM_TENSOR_MOSAIC_CLUSTER_V,        "weight", i), {n_embd, n_embd_l + n_head_l}, 0);
        layer.mosaic_cluster_out      = create_tensor(tn(LLM_TENSOR_MOSAIC_CLUSTER_OUT,      "weight", i), {n_embd_l, n_embd}, 0);
        layer.mosaic_cluster_interp   = create_tensor(tn(LLM_TENSOR_MOSAIC_CLUSTER_INTERP,   "weight", i), {n_head_l}, 0);
        layer.mosaic_cluster_bw_bias  = create_tensor(tn(LLM_TENSOR_MOSAIC_CLUSTER_BW_BIAS,  "weight", i), {n_head_l}, 0);
        layer.mosaic_cluster_bw_scale = create_tensor(tn(LLM_TENSOR_MOSAIC_CLUSTER_BW_SCALE, "weight", i), {n_head_l}, 0);
        layer.mosaic_cluster_bw_exp   = create_tensor(tn(LLM_TENSOR_MOSAIC_CLUSTER_BW_EXP,   "weight", i), {n_head_l}, 0);
        layer.mosaic_cluster_vscale   = create_tensor(tn(LLM_TENSOR_MOSAIC_CLUSTER_VSCALE,   "weight", i), {n_head_l}, 0);

        layer.ffn_norm = create_tensor(tn(LLM_TENSOR_FFN_NORM, "weight", i), {n_embd}, 0);
        layer.ffn_gate = create_tensor(tn(LLM_TENSOR_FFN_GATE, "weight", i), {n_embd,   n_ff}, 0);
        layer.ffn_down = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", i), {  n_ff, n_embd}, 0);
        layer.ffn_up   = create_tensor(tn(LLM_TENSOR_FFN_UP,   "weight", i), {n_embd,   n_ff}, 0);
    }
}

std::unique_ptr<llm_graph_context> llama_model_mistral_mosaic::build_arch_graph(const llm_graph_params & params) const {
    return std::make_unique<graph>(params);
}

llama_model_mistral_mosaic::graph::graph(const llm_graph_params & params) : llm_graph_context(params) {
    const int64_t d   = hparams.n_embd_head_k();
    const int64_t H_s = hparams.n_head();
    const int64_t H_l = hparams.mosaic_n_head_long;

    GGML_ASSERT(d == hparams.n_embd_head_v());
    GGML_ASSERT(d == n_rot);

    ggml_tensor * inpL = build_inp_embd(model.tok_embd);

    llm_graph_input_mosaic * inp = build_inp_mosaic();

    const bool cluster = inp->mask_cluster.raw != nullptr;

    ggml_tensor * inp_out_ids = build_inp_out_ids();

    const float kq_scale = 1.0f/sqrtf(float(d));

    // gates are [H, T] rows of the value projection, after the values
    auto split_gate = [&](ggml_tensor * vg, int64_t H, ggml_tensor ** v) {
        const int64_t T = vg->ne[1];
        *v = ggml_cont(ctx0, ggml_view_3d(ctx0, vg, d, H, T, ggml_row_size(vg->type, d), vg->nb[1], 0));
        ggml_tensor * g = ggml_view_3d(ctx0, vg, 1, H, T, ggml_row_size(vg->type, 1), vg->nb[1], ggml_row_size(vg->type, d*H));
        return ggml_sigmoid(ctx0, ggml_cont(ctx0, g));
    };

    // a Mosaics memory (long or cluster), returns its contribution [n_embd, T]
    auto mosaics = [&](ggml_tensor * h, bool is_cluster, int il) {
        const auto & L = model.layers[il];

        ggml_tensor * wk  = is_cluster ? L.mosaic_cluster_k        : L.mosaic_long_k;
        ggml_tensor * wv  = is_cluster ? L.mosaic_cluster_v        : L.mosaic_long_v;
        ggml_tensor * wo  = is_cluster ? L.mosaic_cluster_out      : L.mosaic_long_out;
        ggml_tensor * wi  = is_cluster ? L.mosaic_cluster_interp   : L.mosaic_long_interp;
        ggml_tensor * bb  = is_cluster ? L.mosaic_cluster_bw_bias  : L.mosaic_long_bw_bias;
        ggml_tensor * bs  = is_cluster ? L.mosaic_cluster_bw_scale : L.mosaic_long_bw_scale;
        ggml_tensor * be  = is_cluster ? L.mosaic_cluster_bw_exp   : L.mosaic_long_bw_exp;
        ggml_tensor * vs  = is_cluster ? L.mosaic_cluster_vscale   : L.mosaic_long_vscale;
        ggml_tensor * lgn = is_cluster ? inp->logn_cluster         : inp->logn_long;
        ggml_tensor * ok  = is_cluster ? inp->valid_cluster        : inp->valid_long;

        const int64_t T = h->ne[1];

        ggml_tensor * k = ggml_reshape_3d(ctx0, build_lora_mm(wk, h), d, H_l, T);
        k = ggml_l2_norm(ctx0, k, 1e-12f);

        ggml_tensor * xv = nullptr;
        ggml_tensor * gate = split_gate(build_lora_mm(wv, h), H_l, &xv);

        // beta = exp(min(bs, 10)) * n^min(|be|, 1) + exp(min(bb, 10)), with n^a = exp(a*log(n)) (n clamped above 0)
        ggml_tensor * b0 = ggml_reshape_3d(ctx0, ggml_exp(ctx0, ggml_clamp(ctx0, bb, -FLT_MAX, 10.0f)), 1, H_l, 1);
        ggml_tensor * b1 = ggml_reshape_3d(ctx0, ggml_exp(ctx0, ggml_clamp(ctx0, bs, -FLT_MAX, 10.0f)), 1, H_l, 1);
        ggml_tensor * a  = ggml_reshape_3d(ctx0, ggml_clamp(ctx0, ggml_abs(ctx0, be), -FLT_MAX, 1.0f), 1, H_l, 1);

        ggml_tensor * an   = ggml_mul(ctx0, ggml_repeat_4d(ctx0, lgn, 1, H_l, T, 1), a);
        ggml_tensor * beta = ggml_add(ctx0, ggml_mul(ctx0, ggml_exp(ctx0, an), b1), b0);

        ggml_tensor * q = ggml_mul(ctx0, k, beta);

        ggml_tensor * cur = build_mosaic_mem(inp, q, k, xv, wi, is_cluster, il);
        cur = ggml_reshape_3d(ctx0, cur, d, H_l, T);

        // nothing to read -> 0; exp(min(value_scale, 15)) per head; the gate
        cur = ggml_mul(ctx0, cur, ok);
        cur = ggml_mul(ctx0, cur, ggml_reshape_3d(ctx0, ggml_exp(ctx0, ggml_clamp(ctx0, vs, -FLT_MAX, 15.0f)), 1, H_l, 1));
        cur = ggml_mul(ctx0, cur, gate);

        return build_lora_mm(wo, ggml_reshape_2d(ctx0, cur, d*H_l, T));
    };

    for (int il = 0; il < n_layer; ++il) {
        const auto & L = model.layers[il];

        res->t_layer_inp[il] = inpL;

        // short memory
        ggml_tensor * cur = build_norm(inpL, L.attn_norm, NULL, LLM_NORM_RMS, il);
        cb(cur, "attn_norm", il);
        {
            const int64_t T = cur->ne[1];

            ggml_tensor * q = ggml_reshape_3d(ctx0, build_lora_mm(L.wq, cur), d, H_s, T);
            ggml_tensor * k = ggml_reshape_3d(ctx0, build_lora_mm(L.wk, cur), d, H_s, T);

            ggml_tensor * v = nullptr;
            ggml_tensor * gate = split_gate(build_lora_mm(L.wv, cur), H_s, &v);

            q = ggml_rope_ext(ctx0, q, inp->pos_doc, nullptr, n_rot, rope_type, n_ctx_orig, freq_base, freq_scale,
                    ext_factor, attn_factor, beta_fast, beta_slow);
            k = ggml_rope_ext(ctx0, k, inp->pos_doc, nullptr, n_rot, rope_type, n_ctx_orig, freq_base, freq_scale,
                    ext_factor, attn_factor, beta_fast, beta_slow);

            cb(v, "short_v", il);
            cb(gate, "short_gate", il);
            cur = build_mosaic_short(inp, q, k, v, kq_scale, il);
            cur = ggml_mul(ctx0, ggml_reshape_3d(ctx0, cur, d, H_s, T), gate);
            cur = build_lora_mm(L.wo, ggml_reshape_2d(ctx0, cur, d*H_s, T));
            cb(cur, "mosaic_short", il);
        }
        ggml_tensor * x = ggml_add(ctx0, inpL, cur);

        // long (and cluster) memory
        // its own eps (mosaics.norm_eps), which may differ from the model's rms_norm_eps
        ggml_tensor * h = ggml_mul(ctx0, ggml_rms_norm(ctx0, x, hparams.mosaic_norm_eps), L.mosaic_norm);
        cb(h, "mosaic_norm", il);

        cur = mosaics(h, false, il);
        cb(cur, "mosaic_long", il);
        if (cluster) {
            ggml_tensor * c = mosaics(h, true, il);
            cb(c, "mosaic_cluster", il);
            cur = ggml_add(ctx0, cur, c);
        }

        if (il == n_layer - 1 && inp_out_ids) {
            cur = ggml_get_rows(ctx0, cur, inp_out_ids);
            x   = ggml_get_rows(ctx0, x,   inp_out_ids);
        }
        ggml_tensor * ffn_inp = ggml_add(ctx0, x, cur);
        cb(ffn_inp, "ffn_inp", il);

        cur = build_norm(ffn_inp, L.ffn_norm, NULL, LLM_NORM_RMS, il);
        cur = build_ffn(cur,
                L.ffn_up,   NULL,
                L.ffn_gate, NULL,
                L.ffn_down, NULL,
                NULL,
                LLM_FFN_SILU, LLM_FFN_PAR, il);
        cb(cur, "ffn_out", il);

        cur = ggml_add(ctx0, cur, ffn_inp);
        cur = build_cvec(cur, il);
        cb(cur, "l_out", il);

        inpL = cur;
    }

    ggml_tensor * cur = build_norm(inpL, model.output_norm, NULL, LLM_NORM_RMS, -1);
    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    cur = build_lora_mm(model.output, cur);
    cb(cur, "result_output", -1);
    res->t_logits = cur;
}
