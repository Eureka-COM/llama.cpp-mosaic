#include "llama-kv-cache-mosaic.h"

#include "llama-impl.h"
#include "llama-model.h"

#include <algorithm>
#include <climits>
#include <cstdlib>
#include <cstring>

//
// llama_kv_cache_mosaic
//

llama_hparams llama_kv_cache_mosaic::make_hparams(const llama_hparams & hp) {
    llama_hparams res = hp;

    const uint32_t n_layer = hp.n_layer();

    GGML_ASSERT(3*n_layer <= LLAMA_MAX_LAYERS);
    GGML_ASSERT(hp.mosaic_n_head_long > 0);

    res.n_layer_all   = 3*n_layer;
    res.n_kv_per_layer = 3;
    res.n_layer_nextn = 0;

    for (uint32_t il = 0; il < n_layer; ++il) {
        const uint32_t s = il_short(il), l = il_long(il), c = il_cluster(il);

        res.is_swa_impl[s] = 1;
        res.is_swa_impl[l] = 0;
        res.is_swa_impl[c] = 0;

        res.n_head_arr[s]    = hp.n_head(il);
        res.n_head_kv_arr[s] = hp.n_head(il);
        res.n_head_arr[l]    = res.n_head_arr[c]    = hp.mosaic_n_head_long;
        res.n_head_kv_arr[l] = res.n_head_kv_arr[c] = hp.mosaic_n_head_long;

        res.kv_source_impl[s] = s;
        res.kv_source_impl[l] = l;
        res.kv_source_impl[c] = c;
    }

    return res;
}

bool llama_kv_cache_mosaic::cluster_from_env() {
    const char * v = getenv("LLAMA_MOSAIC_CLUSTER");
    return v && strcmp(v, "0") != 0;
}

llama_kv_cache_mosaic::llama_kv_cache_mosaic(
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
                     bool   cluster) :
    llama_kv_cache_mosaic_hparams{ make_hparams(model.hparams) },
    llama_kv_cache_iswa(model, no_alloc, hparams_virtual, type_k, type_v,
            /*v_trans*/ false, offload, swa_full, unified, kv_size, n_seq_max, n_ubatch, nullptr,
            [cluster](int32_t il) { return cluster || il % 3 != 2; }, nullptr, nullptr),
    cluster(cluster) {
    LLAMA_LOG_INFO("%s: mosaic memory, cluster memory %s\n", __func__, cluster ? "on" : "off");
}

llama_memory_context_ptr llama_kv_cache_mosaic::init_batch(llama_batch_allocr & balloc, uint32_t n_ubatch, bool embd_all) {
    return std::make_unique<llama_kv_cache_mosaic_context>(this, llama_kv_cache_iswa::init_batch(balloc, n_ubatch, embd_all));
}

llama_memory_context_ptr llama_kv_cache_mosaic::init_full() {
    return std::make_unique<llama_kv_cache_mosaic_context>(this, llama_kv_cache_iswa::init_full());
}

llama_memory_context_ptr llama_kv_cache_mosaic::init_update(llama_context * lctx, bool optimize) {
    return std::make_unique<llama_kv_cache_mosaic_context>(this, llama_kv_cache_iswa::init_update(lctx, optimize));
}

void llama_kv_cache_mosaic::clear(bool data) {
    llama_kv_cache_iswa::clear(data);
    doc_starts.clear();
}

bool llama_kv_cache_mosaic::seq_rm(llama_seq_id seq_id, llama_pos p0, llama_pos p1) {
    const llama_pos a = p0 < 0 ? 0       : p0;
    const llama_pos b = p1 < 0 ? INT_MAX : p1;

    if (seq_id < 0) {
        // only the removal of everything is supported
        if (a > 0 || b < INT_MAX) {
            return false;
        }
        doc_starts.clear();
        return llama_kv_cache_iswa::seq_rm(seq_id, p0, p1);
    }

    const llama_pos pmin = seq_pos_min(seq_id);
    const llama_pos pmax = seq_pos_max(seq_id);

    // nothing to remove
    if (pmin < 0 || a > pmax || b <= pmin) {
        return true;
    }

    // the whole sequence
    if (a <= pmin && b > pmax) {
        doc_starts.erase(seq_id);
        return llama_kv_cache_iswa::seq_rm(seq_id, p0, p1);
    }

    // a part: the values look one token ahead, see the header
    return false;
}

void llama_kv_cache_mosaic::seq_cp(llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) {
    llama_kv_cache_iswa::seq_cp(seq_id_src, seq_id_dst, p0, p1);

    auto it = doc_starts.find(seq_id_src);
    if (it != doc_starts.end()) {
        doc_starts[seq_id_dst] = it->second;
    } else {
        doc_starts.erase(seq_id_dst);
    }
}

void llama_kv_cache_mosaic::seq_keep(llama_seq_id seq_id) {
    llama_kv_cache_iswa::seq_keep(seq_id);

    for (auto it = doc_starts.begin(); it != doc_starts.end(); ) {
        it = it->first == seq_id ? std::next(it) : doc_starts.erase(it);
    }
}

void llama_kv_cache_mosaic::set_doc_starts(llama_seq_id seq_id, const std::vector<llama_pos> & starts) {
    std::vector<llama_pos> s;
    for (llama_pos p : starts) {
        if (p > 0) {
            s.push_back(p);
        }
    }
    std::sort(s.begin(), s.end());
    s.erase(std::unique(s.begin(), s.end()), s.end());

    if (s.empty()) {
        doc_starts.erase(seq_id);
    } else {
        doc_starts[seq_id] = std::move(s);
    }
}

int32_t llama_kv_cache_mosaic::doc_of(llama_seq_id seq_id, llama_pos pos, llama_pos * start) const {
    auto it = doc_starts.find(seq_id);
    if (it == doc_starts.end()) {
        if (start) {
            *start = 0;
        }
        return 0;
    }

    const auto & s = it->second;

    // number of starts <= pos
    const int32_t d = (int32_t) (std::upper_bound(s.begin(), s.end(), pos) - s.begin());

    if (start) {
        *start = d == 0 ? 0 : s[d - 1];
    }

    return d;
}

int32_t llama_kv_cache_mosaic::doc_of_cb(const void * ud, llama_seq_id seq_id, llama_pos pos, llama_pos * start) {
    return static_cast<const llama_kv_cache_mosaic *>(ud)->doc_of(seq_id, pos, start);
}

//
// llama_kv_cache_mosaic_context
//

llama_kv_cache_mosaic_context::llama_kv_cache_mosaic_context(const llama_kv_cache_mosaic * mem, llama_memory_context_ptr inner) :
    mem(mem), inner(std::move(inner)) {
}

bool llama_kv_cache_mosaic_context::next() {
    return inner->next();
}

bool llama_kv_cache_mosaic_context::apply() {
    return inner->apply();
}

llama_memory_status llama_kv_cache_mosaic_context::get_status() const {
    return inner->get_status();
}

const llama_ubatch & llama_kv_cache_mosaic_context::get_ubatch() const {
    return inner->get_ubatch();
}

const llama_kv_cache_context * llama_kv_cache_mosaic_context::get_base() const {
    return static_cast<const llama_kv_cache_iswa_context *>(inner.get())->get_base();
}

const llama_kv_cache_context * llama_kv_cache_mosaic_context::get_swa() const {
    return static_cast<const llama_kv_cache_iswa_context *>(inner.get())->get_swa();
}
