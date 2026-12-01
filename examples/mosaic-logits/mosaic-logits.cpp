// llama-mosaic-logits: logits of a MistralMosaic model for comparison with a reference
//
//   llama-mosaic-logits -m model.gguf -p prompt.txt [-g gen.txt] [-d 100,250] -o out.bin [-rows all|tail|nll]
//   llama-mosaic-logits -m model.gguf -P cases.tsv [-rows ...]      (one line per case: prompt<TAB>gen<TAB>out[<TAB>starts])
//       [-ub 512] [-t 8] [-ngl 0] [-ctk f32] [-ctv f32] [-fa 1]
//
// prompt / gen files: token ids separated by spaces ("-" for no gen in cases.tsv). the prompt is read in one
// llama_decode (split into ubatches of -ub), then each token of gen is read one at a time (forced).
// -d / starts: positions where documents start (besides 0).
// -rows all  : every prompt row, then one row per forced token (default)
// -rows tail : the last prompt row, then one row per forced token
// -rows nll  : no logits; for every prompt position but the last, the log-probability of the next prompt token and the
//              argmax (2 floats per row)
// out: int32 n_rows, int32 n_cols, then n_rows*n_cols float32.
// per case it prints "case <out> n_prompt <n> n_gen <n> prompt_ms <ms> gen_ms <ms>", and checks that removing a part of
// the sequence is refused ("seq_rm_partial_refused 1").
// MOSAIC_DUMP=<dir>: writes the named tensors of the first evaluation as <dir>/<name>.f32 (int64 ne[4], then data)

#include "llama.h"
#include "ggml-backend.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#if defined(__GNUC__)
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#endif

static std::vector<llama_token> read_ids(const std::string & path) {
    std::vector<llama_token> ids;
    std::ifstream f(path);
    long v;
    while (f >> v) {
        ids.push_back((llama_token) v);
    }
    return ids;
}

static std::vector<llama_pos> parse_starts(const std::string & s) {
    std::vector<llama_pos> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (!item.empty()) {
            out.push_back(std::stoi(item));
        }
    }
    return out;
}

// debug dump of named f32 tensors (first evaluation of each name only)
struct dump_ctx {
    std::string dir;
    std::vector<std::string> done;
};

static bool dump_cb(struct ggml_tensor * t, bool ask, void * ud) {
    auto * d = (dump_ctx *) ud;
    static const char * names[] = { "attn_norm-", "mosaic_short-", "mosaic_norm-", "mosaic_long-", "mosaic_cluster-",
        "ffn_inp-", "ffn_out-", "l_out-", "result_norm", "result_output", "short_v-", "short_gate-", "mosaic_short_out-" };
    bool want = false;
    for (const char * n : names) {
        if (strncmp(t->name, n, strlen(n)) == 0) {
            want = true;
        }
    }
    if (!want || t->type != GGML_TYPE_F32) {
        return ask ? false : true;
    }
    for (const auto & n : d->done) {
        if (n == t->name) {
            return ask ? false : true;
        }
    }
    if (ask) {
        return true;
    }
    d->done.push_back(t->name);
    if (!ggml_is_contiguous(t)) {
        return true;
    }
    std::vector<float> buf(ggml_nelements(t));
    ggml_backend_tensor_get(t, buf.data(), 0, ggml_nbytes(t));
    FILE * f = fopen((d->dir + "/" + t->name + ".f32").c_str(), "wb");
    if (f) {
        int64_t ne[4] = { t->ne[0], t->ne[1], t->ne[2], t->ne[3] };
        fwrite(ne, sizeof(ne), 1, f);
        fwrite(buf.data(), sizeof(float), buf.size(), f);
        fclose(f);
    }
    return true;
}

static ggml_type parse_type(const std::string & s) {
    if (s == "f32")  return GGML_TYPE_F32;
    if (s == "f16")  return GGML_TYPE_F16;
    if (s == "bf16") return GGML_TYPE_BF16;
    if (s == "q8_0") return GGML_TYPE_Q8_0;
    if (s == "q4_0") return GGML_TYPE_Q4_0;
    fprintf(stderr, "unknown cache type %s\n", s.c_str());
    exit(1);
}

struct mcase {
    std::string prompt, gen, out, starts;
};

static bool write_out(const std::string & path, const std::vector<float> & data, int32_t n_cols) {
    FILE * f = fopen(path.c_str(), "wb");
    if (!f) {
        return false;
    }
    const int32_t n_rows = (int32_t) (data.size() / n_cols);
    fwrite(&n_rows, sizeof(n_rows), 1, f);
    fwrite(&n_cols, sizeof(n_cols), 1, f);
    fwrite(data.data(), sizeof(float), data.size(), f);
    fclose(f);
    return true;
}

int main(int argc, char ** argv) {
    std::string model_path, prompt_path, gen_path, out_path, docs, cases_path, rows = "all";
    int n_ubatch = 512, n_threads = 8, ngl = 0, fa = 1;
    std::string ctk = "f32", ctv = "f32";

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() { if (i + 1 >= argc) { fprintf(stderr, "missing value for %s\n", a.c_str()); exit(1); } return std::string(argv[++i]); };
        if      (a == "-m")    model_path  = next();
        else if (a == "-p")    prompt_path = next();
        else if (a == "-g")    gen_path    = next();
        else if (a == "-o")    out_path    = next();
        else if (a == "-d")    docs        = next();
        else if (a == "-P")    cases_path  = next();
        else if (a == "-rows") rows        = next();
        else if (a == "-ub")   n_ubatch    = std::stoi(next());
        else if (a == "-t")    n_threads   = std::stoi(next());
        else if (a == "-ngl")  ngl         = std::stoi(next());
        else if (a == "-ctk")  ctk         = next();
        else if (a == "-ctv")  ctv         = next();
        else if (a == "-fa")   fa          = std::stoi(next());
        else { fprintf(stderr, "unknown argument %s\n", a.c_str()); return 1; }
    }
    if (rows != "all" && rows != "tail" && rows != "nll") {
        fprintf(stderr, "-rows must be all, tail or nll\n");
        return 1;
    }

    std::vector<mcase> cases;
    if (!cases_path.empty()) {
        std::ifstream f(cases_path);
        std::string line;
        while (std::getline(f, line)) {
            if (!line.empty() && line.back() == '\r') {
                line.pop_back();
            }
            if (line.empty()) {
                continue;
            }
            std::vector<std::string> parts;
            std::stringstream ss(line);
            std::string p;
            while (std::getline(ss, p, '\t')) {
                parts.push_back(p);
            }
            if (parts.size() < 3) {
                fprintf(stderr, "bad case line: %s\n", line.c_str());
                return 1;
            }
            cases.push_back({ parts[0], parts[1] == "-" ? "" : parts[1], parts[2], parts.size() > 3 ? parts[3] : "" });
        }
    } else {
        cases.push_back({ prompt_path, gen_path, out_path, docs });
    }
    if (model_path.empty() || cases.empty() || cases[0].prompt.empty() || cases[0].out.empty()) {
        fprintf(stderr, "usage: %s -m model.gguf (-p prompt.txt [-g gen.txt] [-d 100,250] -o out.bin | -P cases.tsv) [-rows all|tail|nll]\n", argv[0]);
        return 1;
    }

    // sizes over all cases
    int max_prompt = 1, max_total = 1;
    for (const auto & c : cases) {
        const int np = (int) read_ids(c.prompt).size();
        const int ng = c.gen.empty() ? 0 : (int) read_ids(c.gen).size();
        max_prompt = std::max(max_prompt, np);
        max_total  = std::max(max_total,  np + ng);
    }

    llama_backend_init();

    auto mparams = llama_model_default_params();
    mparams.n_gpu_layers = ngl;

    const auto t_load0 = std::chrono::steady_clock::now();
    llama_model * model = llama_model_load_from_file(model_path.c_str(), mparams);
    if (!model) {
        fprintf(stderr, "failed to load %s\n", model_path.c_str());
        return 1;
    }

    auto cparams = llama_context_default_params();
    cparams.n_ctx           = (uint32_t) (max_total + 256);
    cparams.n_batch         = (uint32_t) max_prompt;
    cparams.n_ubatch        = (uint32_t) std::min(n_ubatch, max_prompt);
    cparams.n_seq_max       = 1;
    cparams.n_threads       = n_threads;
    cparams.n_threads_batch = n_threads;
    cparams.type_k          = parse_type(ctk);
    cparams.type_v          = parse_type(ctv);
    cparams.flash_attn_type = fa ? LLAMA_FLASH_ATTN_TYPE_ENABLED : LLAMA_FLASH_ATTN_TYPE_DISABLED;

    dump_ctx dump;
    if (const char * dd = getenv("MOSAIC_DUMP")) {
        dump.dir = dd;
        cparams.cb_eval           = dump_cb;
        cparams.cb_eval_user_data = &dump;
    }

    llama_context * ctx = llama_init_from_model(model, cparams);
    if (!ctx) {
        fprintf(stderr, "failed to create the context\n");
        return 1;
    }
    const double load_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_load0).count();
    printf("load_ms %.0f\n", load_ms);

    llama_memory_t mem = llama_get_memory(ctx);

    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));

    for (const auto & c : cases) {
        const auto prompt = read_ids(c.prompt);
        const auto gen    = c.gen.empty() ? std::vector<llama_token>() : read_ids(c.gen);
        const auto starts = parse_starts(c.starts);

        const int n_prompt = (int) prompt.size();

        llama_memory_clear(mem, true);
        if (!llama_memory_mosaic_set_doc_starts(mem, 0, starts.data(), (int32_t) starts.size())) {
            fprintf(stderr, "not a MistralMosaic memory\n");
            return 1;
        }

        std::vector<float> out;
        const int32_t n_cols = rows == "nll" ? 2 : n_vocab;

        auto keep_row = [&](const float * l) {
            out.insert(out.end(), l, l + n_vocab);
        };

        // the prompt
        const auto t0 = std::chrono::steady_clock::now();
        {
            llama_batch batch = llama_batch_init(n_prompt, 0, 1);
            for (int i = 0; i < n_prompt; ++i) {
                batch.token[i]     = prompt[i];
                batch.pos[i]       = i;
                batch.n_seq_id[i]  = 1;
                batch.seq_id[i][0] = 0;
                batch.logits[i]    = rows == "tail" ? (i == n_prompt - 1) : 1;
            }
            batch.n_tokens = n_prompt;
            if (llama_decode(ctx, batch) != 0) {
                fprintf(stderr, "llama_decode failed on the prompt of %s\n", c.out.c_str());
                return 1;
            }
            if (rows == "all") {
                for (int i = 0; i < n_prompt; ++i) {
                    keep_row(llama_get_logits_ith(ctx, i));
                }
            } else if (rows == "tail") {
                keep_row(llama_get_logits_ith(ctx, n_prompt - 1));
            } else {
                for (int i = 0; i + 1 < n_prompt; ++i) {
                    const float * l = llama_get_logits_ith(ctx, i);
                    float mx = l[0];
                    int   am = 0;
                    for (int v = 1; v < n_vocab; ++v) {
                        if (l[v] > mx) { mx = l[v]; am = v; }
                    }
                    double s = 0.0;
                    for (int v = 0; v < n_vocab; ++v) {
                        s += std::exp((double) l[v] - mx);
                    }
                    out.push_back((float) ((double) l[prompt[i + 1]] - mx - std::log(s)));
                    out.push_back((float) am);
                }
            }
            llama_batch_free(batch);
        }
        const auto t1 = std::chrono::steady_clock::now();

        // the forced continuation, one token at a time
        {
            llama_batch batch = llama_batch_init(1, 0, 1);
            for (size_t j = 0; j < gen.size(); ++j) {
                batch.token[0]     = gen[j];
                batch.pos[0]       = n_prompt + (llama_pos) j;
                batch.n_seq_id[0]  = 1;
                batch.seq_id[0][0] = 0;
                batch.logits[0]    = 1;
                batch.n_tokens     = 1;
                if (llama_decode(ctx, batch) != 0) {
                    fprintf(stderr, "llama_decode failed at step %zu of %s\n", j, c.out.c_str());
                    return 1;
                }
                if (rows != "nll") {
                    keep_row(llama_get_logits_ith(ctx, 0));
                }
            }
            llama_batch_free(batch);
        }
        const auto t2 = std::chrono::steady_clock::now();

        const int n_total = n_prompt + (int) gen.size();

        // a partial removal must be refused (the values look one token ahead)
        const bool removed = llama_memory_seq_rm(mem, 0, n_total - 1, -1);
        printf("seq_rm_partial_refused %d\n", removed ? 0 : 1);

        if (!write_out(c.out, out, n_cols)) {
            fprintf(stderr, "cannot write %s\n", c.out.c_str());
            return 1;
        }
        printf("case %s n_prompt %d n_gen %zu prompt_ms %.1f gen_ms %.1f\n", c.out.c_str(), n_prompt, gen.size(),
                std::chrono::duration<double, std::milli>(t1 - t0).count(),
                std::chrono::duration<double, std::milli>(t2 - t1).count());
        fflush(stdout);
    }

    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();

    return 0;
}
