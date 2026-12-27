#include <chrono>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "models/hy41/tp_engine.hpp"

using Clock = std::chrono::steady_clock;

static volatile sig_atomic_t g_cancel_req = 0;
static void hy41_on_sigusr1(int) { g_cancel_req = 1; }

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
    size_t cache_ram_gb = 4;
    std::vector<int32_t> prompt_ids;
    struct PendingImg { int offset, gh, gw; std::string path; };
    std::vector<PendingImg> cli_images;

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
        } else if (a == "--cache-ram-gb" && i + 1 < argc) {
            cache_ram_gb = size_t(std::max(0, std::atoi(argv[++i])));
        } else if (a == "--serve") {
            serve_mode = true;
            use_spec = true;
        } else if (a == "--image" && i + 1 < argc) {
            std::string spec = argv[++i];
            auto p1 = spec.find(','), p2 = spec.find(',', p1 + 1), p3 = spec.find(',', p2 + 1);
            if (p1 != std::string::npos && p2 != std::string::npos && p3 != std::string::npos) {
                cli_images.push_back({std::atoi(spec.substr(0, p1).c_str()),
                                      std::atoi(spec.substr(p1 + 1, p2 - p1 - 1).c_str()),
                                      std::atoi(spec.substr(p2 + 1, p3 - p2 - 1).c_str()),
                                      spec.substr(p3 + 1)});
            }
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
    eng.set_kv_pool_limit_gb(cache_ram_gb);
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
        //   SAMPLE <temp> <top_p> <top_k> <min_p> <pres_pen> <freq_pen> <rep_pen> <seed> [n_logprobs]
        //   IMG <offset> <gh> <gw> <rgb_path>
        //   REQ <max_tokens> <spec_k> <id0>,<id1>,...
        //   QUIT
        // Responses:
        //   READY / OK
        //   TOK <id>
        //   DONE <prompt_tokens> <cached_tokens> <gen_tokens> <stop|cancel|length> <pp_tok_s> <tg_tok_s>
        {
            struct sigaction sa{};
            sa.sa_handler = hy41_on_sigusr1;
            sa.sa_flags = SA_RESTART;
            sigemptyset(&sa.sa_mask);
            sigaction(SIGUSR1, &sa, nullptr);
        }
        std::printf("READY\n");
        std::fflush(stdout);
        std::string line;
        std::vector<PendingImg> pending_imgs;
        uint64_t last_img_sig = 0;
        int req_n_lp = 0;
        auto emit_tok = [&](int32_t t) {
            if (req_n_lp > 0 && !eng.last_logprobs().empty()) {
                const auto &lps = eng.last_logprobs();
                std::printf("TOK %d %.6f", t, lps[0].second);
                if (lps.size() > 1) {
                    std::printf(" ");
                    for (size_t i = 1; i < lps.size(); ++i)
                        std::printf("%s%d:%.6f", i > 1 ? "," : "", lps[i].first, lps[i].second);
                }
                std::printf("\n");
            } else {
                std::printf("TOK %d\n", t);
            }
        };
        auto read_rgb_hash = [](const std::string &path, int gh, int gw, std::vector<uint8_t> &buf) -> uint64_t {
            const size_t need = size_t(gh) * gw * 16 * 16 * 3;
            buf.resize(need);
            std::ifstream ifs(path, std::ios::binary);
            if (!ifs || !ifs.read(reinterpret_cast<char *>(buf.data()), std::streamsize(need)))
                throw std::runtime_error("failed to read image rgb file: " + path);
            uint64_t h = 14695981039346656037ULL;
            for (size_t i = 0; i < need; i += 17) { h ^= buf[i]; h *= 1099511628211ULL; }
            return h ^ uint64_t(gh * 100003 + gw);
        };
        while (std::getline(std::cin, line)) {
            if (line == "QUIT") break;
            if (line.rfind("SAMPLE ", 0) == 0) {
                pending_imgs.clear();
                std::istringstream iss(line.substr(7));
                engine::hy41::SamplingParams sp{};
                if (!(iss >> sp.temperature >> sp.top_p >> sp.top_k >> sp.min_p
                          >> sp.presence_penalty >> sp.frequency_penalty >> sp.repetition_penalty >> sp.seed)) {
                    std::printf("ERR malformed sample\n");
                    std::fflush(stdout);
                    continue;
                }
                if (!(iss >> sp.n_logprobs)) sp.n_logprobs = 0;
                req_n_lp = sp.n_logprobs;
                eng.set_sampling(sp);
                std::printf("OK\n");
                std::fflush(stdout);
                continue;
            }
            if (line.rfind("IMG ", 0) == 0) {
                std::istringstream iss(line.substr(4));
                PendingImg pi{};
                if (!(iss >> pi.offset >> pi.gh >> pi.gw) || !(std::getline(iss >> std::ws, pi.path)) || pi.path.empty()) {
                    pending_imgs.clear();
                    std::printf("ERR malformed image\n");
                    std::fflush(stdout);
                    continue;
                }
                pending_imgs.push_back(std::move(pi));
                std::printf("OK\n");
                std::fflush(stdout);
                continue;
            }
            if (line.rfind("REQ ", 0) != 0) {
                pending_imgs.clear();
                std::printf("ERR unknown command\n");
                std::fflush(stdout);
                continue;
            }
            std::istringstream iss(line.substr(4));
            int req_max = 1024;
            int req_k = spec_k;
            std::string ids_str;
            if (!(iss >> req_max >> req_k >> ids_str)) {
                pending_imgs.clear();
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
                pending_imgs.clear();
                std::printf("ERR prompt length out of bounds\n");
                std::fflush(stdout);
                continue;
            }
            g_cancel_req = 0;
            const auto t_pp0 = Clock::now();
            const int n_p = int(ids.size());
            int cached = 0;
            int32_t first_tok = -1;
            if (pending_imgs.empty()) {
                last_img_sig = 0;
                cached = eng.reuse_prefix(ids.data(), n_p);
                first_tok = eng.prefill(ids.data() + cached, n_p - cached, true);
            } else {
                std::vector<std::vector<uint8_t>> rgbs(pending_imgs.size());
                uint64_t sig = 0;
                for (size_t i = 0; i < pending_imgs.size(); ++i) {
                    sig ^= read_rgb_hash(pending_imgs[i].path, pending_imgs[i].gh, pending_imgs[i].gw, rgbs[i]) + 0x9e3779b97f4a7c15ULL + (sig << 6) + (sig >> 2);
                }
                if (sig == last_img_sig) {
                    cached = eng.reuse_prefix(ids.data(), n_p, sig);
                } else {
                    eng.reset();
                    cached = 0;
                }
                std::vector<engine::hy41::ImageInput> enc_imgs;
                enc_imgs.reserve(pending_imgs.size());
                for (size_t i = 0; i < pending_imgs.size(); ++i) {
                    const auto &pi = pending_imgs[i];
                    const int count = (pi.gh >> 1) * ((pi.gw >> 1) + 1);
                    engine::hy41::ImageInput img;
                    img.offset = pi.offset;
                    img.gh = pi.gh;
                    img.gw = pi.gw;
                    if (pi.offset + count <= cached) {
                        img.embeds.assign(size_t(count) * 3072, 0.0f); // already in KV cache
                    } else {
                        img.embeds = eng.encode_image(rgbs[i].data(), pi.gh, pi.gw);
                    }
                    enc_imgs.push_back(std::move(img));
                }
                last_img_sig = sig;
                pending_imgs.clear();
                first_tok = eng.prefill_with_images(ids.data(), n_p, cached, enc_imgs, true);
            }
            const double pp_s = std::chrono::duration<double>(Clock::now() - t_pp0).count();
            const double pp_tps = (pp_s > 0.0) ? double(n_p - cached) / pp_s : 0.0;
            int emitted = 1;
            emit_tok(first_tok);
            std::fflush(stdout);

            const auto t_tg0 = Clock::now();
            int32_t cur_tok = first_tok;
            bool hit_stop = (cur_tok == 120025);
            const int limit = std::min(req_max, max_ctx - n_p);
            const int eff_k = (req_n_lp > 0) ? 0 : req_k;
            while (!hit_stop && !g_cancel_req && emitted < limit) {
                if (eff_k > 0 && eng.has_dfly() && eng.pos() + eff_k + 1 <= max_ctx) {
                    std::vector<int32_t> step_toks;
                    cur_tok = eng.speculative_step(cur_tok, step_toks, eff_k, conf_thresh);
                    for (int32_t t : step_toks) {
                        emit_tok(t);
                        ++emitted;
                        if (t == 120025) { hit_stop = true; break; }
                        if (emitted >= limit) break;
                    }
                    std::fflush(stdout);
                } else {
                    cur_tok = eng.forward_tile(&cur_tok, 1, true);
                    emit_tok(cur_tok);
                    std::fflush(stdout);
                    ++emitted;
                    if (cur_tok == 120025) hit_stop = true;
                }
            }
            const double tg_s = std::chrono::duration<double>(Clock::now() - t_tg0).count();
            const double tg_tps = (tg_s > 0.0 && emitted > 1) ? double(emitted - 1) / tg_s : 0.0;
            if (!g_cancel_req) eng.save_kv_snapshot(last_img_sig);
            const char *why = hit_stop ? "stop" : (g_cancel_req ? "cancel" : "length");
            std::printf("DONE %d %d %d %s %.1f %.1f\n", n_p, cached, emitted, why, pp_tps, tg_tps);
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
    int32_t next_tok = -1;
    if (cli_images.empty()) {
        next_tok = eng.prefill(prompt_ids.data(), n_p, true);
    } else {
        std::vector<engine::hy41::ImageInput> enc_imgs;
        for (const auto &pi : cli_images) {
            const size_t need = size_t(pi.gh) * pi.gw * 16 * 16 * 3;
            std::vector<uint8_t> rgb(need);
            std::ifstream ifs(pi.path, std::ios::binary);
            if (!ifs || !ifs.read(reinterpret_cast<char *>(rgb.data()), std::streamsize(need)))
                throw std::runtime_error("failed to read --image file: " + pi.path);
            const auto tv0 = Clock::now();
            engine::hy41::ImageInput img;
            img.offset = pi.offset;
            img.gh = pi.gh;
            img.gw = pi.gw;
            img.embeds = eng.encode_image(rgb.data(), pi.gh, pi.gw);
            const double vit_ms = std::chrono::duration<double, std::milli>(Clock::now() - tv0).count();
            std::printf("VIT %dx%d (%d patches -> %d tokens) encoded in %.1f ms\n",
                        pi.gh * 16, pi.gw * 16, pi.gh * pi.gw, (pi.gh / 2) * (pi.gw / 2 + 1), vit_ms);
            enc_imgs.push_back(std::move(img));
        }
        next_tok = eng.prefill_with_images(prompt_ids.data(), n_p, 0, enc_imgs, true);
    }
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
