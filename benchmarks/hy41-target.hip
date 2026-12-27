#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "models/hy41/tp_engine.hpp"

using Clock = std::chrono::steady_clock;

int main(int argc, char **argv) try {
    if (argc < 2) {
        std::fprintf(stderr, "usage: engine-hy41-target <model_dir> [--ctx N] [--prompt-ids \"1,2,3\"] [--gen N] [--bench-pp N]\n");
        return 1;
    }
    std::string model_dir = argv[1];
    int max_ctx = 131072;
    int gen_n = 32;
    int bench_pp = 0;
    bool use_spec = false;
    bool serve_mode = false;
    int spec_k = 5;
    float conf_thresh = 0.72f;
    std::vector<int32_t> prompt_ids;

    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--ctx" && i + 1 < argc) {
            max_ctx = std::atoi(argv[++i]);
        } else if (a == "--gen" && i + 1 < argc) {
            gen_n = std::atoi(argv[++i]);
        } else if (a == "--bench-pp" && i + 1 < argc) {
            bench_pp = std::atoi(argv[++i]);
        } else if (a == "--spec") {
            use_spec = true;
        } else if (a == "--spec-k" && i + 1 < argc) {
            use_spec = true;
            spec_k = std::atoi(argv[++i]);
        } else if (a == "--conf-thresh" && i + 1 < argc) {
            conf_thresh = float(std::atof(argv[++i]));
        } else if (a == "--serve") {
            serve_mode = true;
            use_spec = true;
        } else if (a == "--prompt-ids" && i + 1 < argc) {
            std::stringstream ss(argv[++i]);
            std::string tok;
            while (std::getline(ss, tok, ',')) {
                if (!tok.empty()) prompt_ids.push_back(std::atoi(tok.c_str()));
            }
        }
    }

    const auto t_load0 = Clock::now();
    engine::hy41::Hy41Engine eng(model_dir, max_ctx);
    const double load_s = std::chrono::duration<double>(Clock::now() - t_load0).count();
    std::fprintf(serve_mode ? stderr : stdout, "loaded in %.2f s (max_ctx=%d)\n", load_s, max_ctx);
    for (int r = 0; r < 3; ++r) {
        size_t free_b = 0, total_b = 0;
        engine::hy41::hip_check(hipSetDevice(r));
        engine::hy41::hip_check(hipMemGetInfo(&free_b, &total_b));
        std::fprintf(serve_mode ? stderr : stdout, "GPU %d: %.0f / %.0f MiB free\n", r, double(free_b) / (1 << 20), double(total_b) / (1 << 20));
    }

    if (serve_mode) {
        // Resident line-delimited protocol on stdin/stdout:
        //   REQ <max_tokens> <spec_k> <id0>,<id1>,...
        //   QUIT
        // Responses:
        //   READY
        //   TOK <id>
        //   DONE <prompt_tokens> <cached_tokens> <gen_tokens> <stop|length>
        std::printf("READY\n");
        std::fflush(stdout);
        std::string line;
        while (std::getline(std::cin, line)) {
            if (line == "QUIT") break;
            if (line.rfind("REQ ", 0) != 0) {
                std::printf("ERR unknown command\n");
                std::fflush(stdout);
                continue;
            }
            std::istringstream iss(line.substr(4));
            int req_max = 1024;
            int req_k = spec_k;
            std::string ids_str;
            if (!(iss >> req_max >> req_k >> ids_str)) {
                std::printf("ERR malformed request\n");
                std::fflush(stdout);
                continue;
            }
            std::vector<int32_t> ids;
            std::stringstream ss(ids_str);
            std::string tok;
            while (std::getline(ss, tok, ',')) {
                if (!tok.empty()) ids.push_back(std::atoi(tok.c_str()));
            }
            if (ids.empty() || int(ids.size()) >= max_ctx) {
                std::printf("ERR prompt length out of bounds\n");
                std::fflush(stdout);
                continue;
            }
            const int n_p = int(ids.size());
            const int cached = eng.reuse_prefix(ids.data(), n_p);
            const int32_t first_tok = eng.prefill(ids.data() + cached, n_p - cached, true);
            int emitted = 1;
            std::printf("TOK %d\n", first_tok);
            std::fflush(stdout);

            int32_t cur_tok = first_tok;
            bool hit_stop = (cur_tok == 120025);
            const int limit = std::min(req_max, max_ctx - n_p);
            while (!hit_stop && emitted < limit) {
                if (req_k > 0 && eng.has_dfly() && eng.pos() + req_k + 1 <= max_ctx) {
                    std::vector<int32_t> step_toks;
                    cur_tok = eng.speculative_step(cur_tok, step_toks, req_k, conf_thresh);
                    for (int32_t t : step_toks) {
                        std::printf("TOK %d\n", t);
                        ++emitted;
                        if (t == 120025) { hit_stop = true; break; }
                        if (emitted >= limit) break;
                    }
                    std::fflush(stdout);
                } else {
                    cur_tok = eng.forward_tile(&cur_tok, 1, true);
                    std::printf("TOK %d\n", cur_tok);
                    std::fflush(stdout);
                    ++emitted;
                    if (cur_tok == 120025) hit_stop = true;
                }
            }
            eng.save_kv_snapshot();
            std::printf("DONE %d %d %d %s\n", n_p, cached, emitted, hit_stop ? "stop" : "length");
            std::fflush(stdout);
        }
        return 0;
    }

    if (bench_pp > 0) {
        prompt_ids.resize(bench_pp);
        for (int i = 0; i < bench_pp; ++i) prompt_ids[i] = 100 + (i % 5000);
    } else if (prompt_ids.empty()) {
        prompt_ids = {120000, 120006, 15, 20, 25};
    }

    eng.reset_engram_ms();
    const auto t_pp0 = Clock::now();
    const int n_p = int(prompt_ids.size());
    int32_t next_tok = eng.prefill(prompt_ids.data(), n_p, true);
    const double pp_s = std::chrono::duration<double>(Clock::now() - t_pp0).count();
    std::printf("PP %d tokens in %.3f s -> %.1f tok/s (engram=%.1f ms, first_tok=%d)\n",
                n_p, pp_s, double(n_p) / pp_s, eng.engram_ms(), next_tok);

    std::vector<int32_t> generated;
    generated.push_back(next_tok);
    eng.reset_stats();
    const auto t_tg0 = Clock::now();
    if (use_spec && eng.has_dfly()) {
        while (int(generated.size()) < gen_n) {
            std::vector<int32_t> step_toks;
            next_tok = eng.speculative_step(next_tok, step_toks, spec_k, conf_thresh);
            bool hit_eos = false;
            for (int32_t t : step_toks) {
                generated.push_back(t);
                if (t == 120025 || int(generated.size()) >= gen_n) { hit_eos = true; break; }
            }
            if (hit_eos) break;
        }
    } else {
        for (int i = 1; i < gen_n; ++i) {
            next_tok = eng.forward_tile(&next_tok, 1, true);
            generated.push_back(next_tok);
            if (next_tok == 120025) break;
        }
    }
    const double tg_s = std::chrono::duration<double>(Clock::now() - t_tg0).count();
    const int dec_n = int(generated.size()) - 1;
    std::printf("TG %d tokens in %.3f s -> %.2f tok/s (engram=%.1f ms total, %.2f ms/tok)\n",
                dec_n, tg_s, dec_n > 0 ? double(dec_n) / tg_s : 0.0,
                eng.engram_ms(), dec_n > 0 ? eng.engram_ms() / dec_n : 0.0);
    if (use_spec && eng.spec_steps() > 0) {
        std::printf("SPEC steps=%lld emitted=%lld accepted=%lld avg_tok/step=%.2f avg_ver=%.2f (draft=%.1f ms, verify=%.1f ms) slot_acc=[",
                    (long long)eng.spec_steps(), (long long)eng.spec_emitted(), (long long)eng.spec_accepted(),
                    double(eng.spec_emitted()) / double(eng.spec_steps()),
                    double(eng.spec_verified_toks()) / double(eng.spec_steps()),
                    eng.draft_ms(), eng.verify_ms());
        for (int s = 0; s < spec_k; ++s)
            std::printf("%s%.0f%%", s ? "," : "", 100.0 * double(eng.spec_slot_acc()[s]) / double(eng.spec_steps()));
        std::printf("]\n");
    }
    std::printf("generated_ids:");
    for (int32_t id : generated) std::printf(" %d", id);
    std::printf("\n");
    return 0;
} catch (const std::exception &e) {
    std::fprintf(stderr, "HY41 failed: %s\n", e.what());
    return 1;
}
