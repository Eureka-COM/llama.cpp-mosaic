#pragma once

#include "llama-kv-cache-iswa.h"

#include <map>
#include <vector>

//
// llama_kv_cache_mosaic
//
// memory of MistralMosaic (Two-stage Memory Mosaics+ on Mistral): every layer has a short memory (attention over the
// last n_swa tokens of the document), a long memory (Mosaics, reads keys at least n_skip back in the document) and,
// optionally, a cluster memory (Mosaics, reads the earlier documents of the sequence).
//
// it is an iSWA cache over "virtual layers", three per model layer:
//   3*il + 0 : short   (SWA cache,  n_head_kv = n_head)
//   3*il + 1 : long    (base cache, n_head_kv = mosaic_n_head_long)
//   3*il + 2 : cluster (base cache, n_head_kv = mosaic_n_head_long; only allocated when the cluster memory is on)
//
// documents: a sequence may hold several documents; llama_mosaic_set_doc_starts() gives the positions where they start
// (position 0 always starts one). the position of a token in its document drives RoPE and the long memory's bandwidth.
//
// the long and cluster values look one token ahead, so the value of the last token of a sequence is completed when
// the next token arrives (its cell is rewritten). removing only a part of a sequence would leave a value completed
// with a removed token, so seq_rm refuses partial removals (like the recurrent memories).
//

struct llama_mosaic_mask_rule;

// the caches keep a reference to their hparams: this base, initialized before the iSWA base, owns them
struct llama_kv_cache_mosaic_hparams {
    llama_hparams hparams_virtual;
};

class llama_kv_cache_mosaic : private llama_kv_cache_mosaic_hparams, public llama_kv_cache_iswa {
public:
    llama_kv_cache_mosaic(
            const llama_model & model,
                         bool   no_alloc,
                    ggml_type   type_k,
                    ggml_type   type_v,
                         bool   offload,
                         bool   swa_full,
                         bool   unified,
                     uint32_t   kv_size,
                     uint32_t   n_seq_max,
                     uint32_t   n_ubatch,
                         bool   cluster);

    ~llama_kv_cache_mosaic() = default;

    // the hparams of the virtual layers, from the model's hparams
    static llama_hparams make_hparams(const llama_hparams & hparams);

    static int32_t il_short  (int32_t il) { return 3*il + 0; }
    static int32_t il_long   (int32_t il) { return 3*il + 1; }
    static int32_t il_cluster(int32_t il) { return 3*il + 2; }

    // is the cluster memory on (from the environment variable LLAMA_MOSAIC_CLUSTER=1)
    static bool cluster_from_env();

    //
    // llama_memory_i
    //

    llama_memory_context_ptr init_batch(
            llama_batch_allocr & balloc,
            uint32_t n_ubatch,
            bool embd_all) override;

    llama_memory_context_ptr init_full() override;

    llama_memory_context_ptr init_update(llama_context * lctx, bool optimize) override;

    bool get_can_shift() const override { return false; }

    void clear(bool data) override;

    bool seq_rm  (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1) override;
    void seq_cp  (llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) override;
    void seq_keep(llama_seq_id seq_id)                                                          override;

    //
    // llama_kv_cache_mosaic specific API
    //

    bool has_cluster() const { return cluster; }

    // starts: positions where documents start in the sequence (sorted, unique; 0 is implied)
    void set_doc_starts(llama_seq_id seq_id, const std::vector<llama_pos> & starts);

    // the document of a position: its index in the sequence and its start position
    int32_t doc_of(llama_seq_id seq_id, llama_pos pos, llama_pos * start) const;

    // C-style lookup for the mask builder
    static int32_t doc_of_cb(const void * ud, llama_seq_id seq_id, llama_pos pos, llama_pos * start);

private:
    const bool cluster;

    // per sequence: document starts, sorted, without 0
    std::map<llama_seq_id, std::vector<llama_pos>> doc_starts;
};

class llama_kv_cache_mosaic_context : public llama_memory_context_i {
public:
    llama_kv_cache_mosaic_context(const llama_kv_cache_mosaic * mem, llama_memory_context_ptr inner);

    virtual ~llama_kv_cache_mosaic_context() = default;

    bool next()  override;
    bool apply() override;

    llama_memory_status  get_status() const override;
    const llama_ubatch & get_ubatch() const override;

    const llama_kv_cache_context * get_base() const;
    const llama_kv_cache_context * get_swa()  const;

    const llama_kv_cache_mosaic * get_mem() const { return mem; }

private:
    const llama_kv_cache_mosaic * mem;

    const llama_memory_context_ptr inner;
};
