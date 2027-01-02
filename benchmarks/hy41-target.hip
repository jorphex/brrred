#include <chrono>
#include <cmath>
#include <condition_variable>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <iostream>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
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
    int max_concurrent = 1;
    int gen_n = 32;
    int bench_pp = 0;
    bool use_spec = false;
    bool serve_mode = false;
    int spec_k = 5;
    float conf_thresh = 0.72f;
    size_t cache_ram_gb = 4;
    engine::hy41::AbliterationConfig ablit_cfg{};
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
        } else if (a == "--max-concurrent" && i + 1 < argc) {
            max_concurrent = std::max(1, std::min(4, std::atoi(argv[++i])));
        } else if (a == "--abliterate" && i + 1 < argc) {
            ablit_cfg.npz_path = argv[++i];
        } else if (a == "--abliterate-strength" && i + 1 < argc) {
            ablit_cfg.strength = float(std::atof(argv[++i]));
        } else if (a == "--abliterate-layers" && i + 1 < argc) {
            std::string spec = argv[++i];
            auto sep = spec.find(':');
            if (sep == std::string::npos) sep = spec.find('-');
            if (sep == std::string::npos) {
                std::fprintf(stderr, "invalid --abliterate-layers (expected min:max): %s\n", spec.c_str());
                return 1;
            }
            ablit_cfg.layer_min = std::atoi(spec.substr(0, sep).c_str());
            ablit_cfg.layer_max = std::atoi(spec.substr(sep + 1).c_str());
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
    engine::hy41::Hy41Engine eng(model_dir, max_ctx, max_concurrent, ablit_cfg);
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
        std::vector<engine::hy41::ImageSpan> last_img_spans;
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
        auto sanitize_err = [](const char *msg) -> std::string {
            std::string s = msg ? msg : "unknown error";
            for (char &c : s) if (c == '\n' || c == '\r') c = ' ';
            return s;
        };
        auto validate_sampling = [](const engine::hy41::SamplingParams &sp) -> bool {
            return std::isfinite(sp.temperature) && sp.temperature >= 0.0f &&
                   std::isfinite(sp.top_p) && sp.top_p > 0.0f && sp.top_p <= 1.0f &&
                   std::isfinite(sp.min_p) && sp.min_p >= 0.0f && sp.min_p <= 1.0f &&
                   std::isfinite(sp.presence_penalty) && std::isfinite(sp.frequency_penalty) &&
                   std::isfinite(sp.repetition_penalty) && sp.repetition_penalty > 0.0f &&
                   sp.n_logprobs >= 0 && sp.n_logprobs <= 64;
        };
        auto validate_img = [](const PendingImg &pi) -> bool {
            return pi.offset >= 0 && pi.gh > 0 && pi.gw > 0 &&
                   pi.gh <= 128 && pi.gw <= 128 &&
                   (pi.gh & 1) == 0 && (pi.gw & 1) == 0 &&
                   (pi.gh * pi.gw) <= 16384 && !pi.path.empty();
        };
        auto parse_ids = [](const std::string &ids_str, std::vector<int32_t> &out) -> bool {
            out.clear();
            const char *p = ids_str.c_str();
            const char *end = p + ids_str.size();
            while (p < end) {
                if (*p == ',') { ++p; continue; }
                char *next = nullptr;
                long v = std::strtol(p, &next, 10);
                if (next == p || (next < end && *next != ',') ||
                    v < 0 || v >= engine::hy41::Hy41Engine::kVocab) {
                    return false;
                }
                out.push_back(int32_t(v));
                p = next;
                if (p < end && *p == ',') ++p;
            }
            return !out.empty();
        };
        auto read_rgb_hash = [&](const std::string &path, int offset, int gh, int gw, std::vector<uint8_t> &buf) -> uint64_t {
            if (gh <= 0 || gw <= 0 || gh > 128 || gw > 128 || (gh & 1) || (gw & 1))
                throw std::runtime_error("invalid image grid dimensions");
            const size_t need = size_t(gh) * size_t(gw) * 16 * 16 * 3;
            buf.resize(need);
            std::ifstream ifs(path, std::ios::binary);
            if (!ifs || !ifs.read(reinterpret_cast<char *>(buf.data()), std::streamsize(need)))
                throw std::runtime_error("failed to read image rgb file: " + path);
            // Hash 100% of RGB bytes in 8-byte words + offset/gh/gw so localized pixel edits never collide.
            uint64_t h = 14695981039346656037ULL ^ (uint64_t(offset) * 0x9e3779b97f4a7c15ULL)
                       ^ (uint64_t(gh) << 32) ^ uint64_t(gw);
            size_t i = 0;
            for (; i + 8 <= need; i += 8) {
                uint64_t w = 0;
                std::memcpy(&w, buf.data() + i, 8);
                h ^= w;
                h *= 1099511628211ULL;
                h ^= h >> 33;
            }
            for (; i < need; ++i) {
                h ^= buf[i];
                h *= 1099511628211ULL;
            }
            return h ? h : 1ULL;
        };
        if (max_concurrent > 1) {
            // Multi-slot tagged concurrent protocol:
            //   SAMPLE <id> <temp> <top_p> <top_k> <min_p> <pres> <freq> <rep> <seed> [n_logprobs]
            //   IMG <id> <offset> <gh> <gw> <rgb_path>
            //   REQ <id> <max_tokens> <spec_k> <id0>,<id1>,...
            //   CANCEL <id>
            //   QUIT
            // Responses:
            //   TOK <id> <tok_id> [lp [alt:lp,...]]
            //   DONE <id> <prompt_tokens> <cached_tokens> <gen_tokens> <stop|cancel|length> <pp_tok_s> <tg_tok_s>
            //   ERR <id> <msg>
            struct QueuedReq {
                int64_t id = 0;
                int req_max = 1024;
                int req_k = 5;
                engine::hy41::SamplingParams sp{};
                std::vector<PendingImg> imgs;
                std::vector<int32_t> ids;
                std::string parse_err;
            };
            struct ActiveSlot {
                int64_t id = 0;
                int n_p = 0;
                int cached = 0;
                int emitted = 0;
                int limit = 0;
                int eff_k = 0;
                int req_n_lp = 0;
                int32_t cur_tok = 0;
                std::vector<engine::hy41::ImageSpan> img_spans;
                double pp_tps = 0.0;
                Clock::time_point t_tg0;
                bool cancelled = false;
                bool prefilling = false;
                std::vector<int32_t> prompt_ids;
                std::vector<engine::hy41::ImageInput> enc_imgs;
                std::vector<int32_t> pos3_full;
                int pp_off = 0;
                Clock::time_point t_pp0;
                int vram_slot = -1; // >=0: resident in VRAM slice (0 ms swap); -1: host-spilled (long_mode)
                engine::hy41::Hy41Engine::SlotKvState kv;
            };

            struct ReaderState {
                std::mutex mu;
                std::condition_variable cv;
                std::deque<QueuedReq> req_q;
                std::unordered_set<int64_t> cancel_set;
                bool quit_req = false;
            };
            auto rstate = std::make_shared<ReaderState>();

            std::thread reader([rstate, validate_sampling, validate_img, parse_ids]() {
                std::unordered_map<int64_t, engine::hy41::SamplingParams> pending_sp;
                std::unordered_map<int64_t, std::string> pending_err;
                std::unordered_map<int64_t, std::vector<PendingImg>> pending_im;
                std::string ln;
                while (std::getline(std::cin, ln)) {
                    if (ln == "QUIT") break;
                    if (ln.rfind("SAMPLE ", 0) == 0) {
                        std::istringstream iss(ln.substr(7));
                        int64_t id = 0;
                        engine::hy41::SamplingParams sp{};
                        if (iss >> id) {
                            if (iss >> sp.temperature >> sp.top_p >> sp.top_k >> sp.min_p
                                    >> sp.presence_penalty >> sp.frequency_penalty >> sp.repetition_penalty >> sp.seed) {
                                if (!(iss >> sp.n_logprobs)) sp.n_logprobs = 0;
                                int hs = 0;
                                if (iss >> hs) sp.has_seed = (hs != 0);
                                else sp.has_seed = (sp.seed != 0);
                                if (validate_sampling(sp)) {
                                    pending_sp[id] = sp;
                                    pending_err.erase(id);
                                } else {
                                    pending_err[id] = "invalid sampling parameters";
                                }
                            } else {
                                pending_err[id] = "malformed SAMPLE command";
                            }
                            pending_im.erase(id);
                            if (pending_sp.size() > 128) pending_sp.clear();
                            if (pending_err.size() > 128) pending_err.clear();
                        }
                    } else if (ln.rfind("IMG ", 0) == 0) {
                        std::istringstream iss(ln.substr(4));
                        int64_t id = 0;
                        PendingImg pi{};
                        if (iss >> id) {
                            if ((iss >> pi.offset >> pi.gh >> pi.gw) && std::getline(iss >> std::ws, pi.path) && validate_img(pi)) {
                                pending_im[id].push_back(std::move(pi));
                            } else {
                                pending_err[id] = "malformed or out-of-bounds IMG command";
                            }
                            if (pending_im.size() > 128) pending_im.clear();
                        }
                    } else if (ln.rfind("CANCEL ", 0) == 0) {
                        int64_t id = std::atoll(ln.c_str() + 7);
                        pending_sp.erase(id);
                        pending_im.erase(id);
                        pending_err.erase(id);
                        std::lock_guard<std::mutex> lk(rstate->mu);
                        rstate->cancel_set.insert(id);
                        rstate->cv.notify_one();
                    } else if (ln.rfind("REQ ", 0) == 0) {
                        std::istringstream iss(ln.substr(4));
                        QueuedReq qr{};
                        std::string ids_str;
                        if (iss >> qr.id) {
                            auto sit = pending_sp.find(qr.id);
                            if (sit != pending_sp.end()) { qr.sp = sit->second; pending_sp.erase(sit); }
                            auto iit = pending_im.find(qr.id);
                            if (iit != pending_im.end()) { qr.imgs = std::move(iit->second); pending_im.erase(iit); }
                            auto eit = pending_err.find(qr.id);
                            if (eit != pending_err.end()) { qr.parse_err = std::move(eit->second); pending_err.erase(eit); }
                            if (qr.parse_err.empty()) {
                                if (!(iss >> qr.req_max >> qr.req_k >> ids_str)) {
                                    qr.parse_err = "malformed REQ command";
                                } else if (qr.req_max <= 0) {
                                    qr.parse_err = "req_max must be positive";
                                } else if (!parse_ids(ids_str, qr.ids)) {
                                    qr.parse_err = "invalid or out-of-range token IDs";
                                } else {
                                    qr.req_k = std::max(0, std::min(engine::hy41::Hy41Engine::kDflyK, qr.req_k));
                                }
                            }
                            std::lock_guard<std::mutex> lk(rstate->mu);
                            rstate->req_q.push_back(std::move(qr));
                            rstate->cv.notify_one();
                        }
                    }
                }
                std::lock_guard<std::mutex> lk(rstate->mu);
                rstate->quit_req = true;
                rstate->cv.notify_one();
            });

            struct ReaderGuard {
                std::thread &t;
                ~ReaderGuard() { if (t.joinable()) t.detach(); }
            } reader_guard{reader};

            auto emit_tok_id = [&](int64_t id, int n_lp, int32_t t) {
                if (n_lp > 0 && !eng.last_logprobs().empty()) {
                    const auto &lps = eng.last_logprobs();
                    std::printf("TOK %lld %d %.6f", (long long)id, t, lps[0].second);
                    if (lps.size() > 1) {
                        std::printf(" ");
                        for (size_t i = 1; i < lps.size(); ++i)
                            std::printf("%s%d:%.6f", i > 1 ? "," : "", lps[i].first, lps[i].second);
                    }
                    std::printf("\n");
                } else {
                    std::printf("TOK %lld %d\n", (long long)id, t);
                }
            };

            std::vector<ActiveSlot> active;
            int64_t resident_id = -1;
            size_t rr_idx = 0;
            bool long_mode = false;

            auto active_vram_mask = [&]() -> uint8_t {
                uint8_t mask = 0;
                for (const auto &s : active)
                    if (s.vram_slot >= 0) mask |= uint8_t(1u << s.vram_slot);
                return mask;
            };

            auto save_resident_if_any = [&]() {
                if (resident_id < 0) return;
                for (auto &s : active) {
                    if (s.id == resident_id) {
                        if (s.vram_slot >= 0) eng.select_vram_slot(s.vram_slot);
                        eng.save_slot_state(s.kv);
                        break;
                    }
                }
                resident_id = -1;
            };

            auto enter_long_mode = [&](int64_t keep_id) {
                if (long_mode) return;
                for (auto &s : active) {
                    if (s.vram_slot >= 0) {
                        if (s.id != keep_id || s.vram_slot != 0) {
                            eng.select_vram_slot(s.vram_slot);
                            eng.save_slot_state(s.kv);
                            s.vram_slot = -1;
                            if (resident_id == s.id && s.id != keep_id) resident_id = -1;
                        }
                    }
                }
                for (int vs = 1; vs < eng.vram_slots(); ++vs) eng.invalidate_vram_slot(vs);
                eng.select_vram_slot(0);
                if (keep_id >= 0) {
                    for (auto &s : active) {
                        if (s.id == keep_id) {
                            if (s.vram_slot != 0) eng.restore_slot_state(s.kv);
                            s.vram_slot = -1;
                            resident_id = s.id;
                            break;
                        }
                    }
                }
                long_mode = true;
            };

            auto maybe_exit_long_mode = [&]() {
                if (!long_mode || !active.empty()) return;
                long_mode = false;
                for (int vs = 1; vs < eng.vram_slots(); ++vs) eng.invalidate_vram_slot(vs);
            };

            while (true) {
                // Pull cancellations & admit new requests up to max_concurrent
                std::deque<QueuedReq> incoming;
                {
                    std::unique_lock<std::mutex> lk(rstate->mu);
                    if (active.empty() && rstate->req_q.empty() && !rstate->quit_req) {
                        rstate->cv.wait(lk, [&]() { return !rstate->req_q.empty() || rstate->quit_req || !rstate->cancel_set.empty(); });
                    }
                    if (rstate->quit_req) {
                        for (auto &s : active) s.cancelled = true;
                        for (auto &qr : rstate->req_q) {
                            std::printf("DONE %lld %d 0 0 cancel 0.0 0.0\n", (long long)qr.id, int(qr.ids.size()));
                        }
                        if (!rstate->req_q.empty()) std::fflush(stdout);
                        rstate->req_q.clear();
                    }
                    if (!rstate->cancel_set.empty()) {
                        for (auto &s : active)
                            if (rstate->cancel_set.count(s.id)) s.cancelled = true;
                        for (auto it = rstate->req_q.begin(); it != rstate->req_q.end(); ) {
                            if (rstate->cancel_set.count(it->id)) {
                                std::printf("DONE %lld %d 0 0 cancel 0.0 0.0\n", (long long)it->id, int(it->ids.size()));
                                std::fflush(stdout);
                                it = rstate->req_q.erase(it);
                            } else {
                                ++it;
                            }
                        }
                        rstate->cancel_set.clear();
                    }
                    while (int(active.size() + incoming.size()) < max_concurrent && !rstate->req_q.empty()) {
                        incoming.push_back(std::move(rstate->req_q.front()));
                        rstate->req_q.pop_front();
                    }
                    if (active.empty() && incoming.empty() && rstate->quit_req) break;
                }

                // Prefill newly admitted requests
                for (auto &qr : incoming) {
                    if (!qr.parse_err.empty()) {
                        std::printf("ERR %lld %s\n", (long long)qr.id, sanitize_err(qr.parse_err.c_str()).c_str());
                        std::fflush(stdout);
                        continue;
                    }
                    const int n_p = int(qr.ids.size());
                    if (n_p == 0 || n_p >= max_ctx) {
                        std::printf("ERR %lld prompt length out of bounds\n", (long long)qr.id);
                        std::fflush(stdout);
                        continue;
                    }
                    const auto t_pp0 = Clock::now();
                    int cached = 0;
                    int32_t first_tok = -1;
                    std::vector<engine::hy41::ImageSpan> req_spans;
                    std::vector<std::vector<uint8_t>> rgbs;
                    int assigned_vs = -1;
                    bool slot_claimed = false;
                    try {
                        if (!qr.imgs.empty()) {
                            std::stable_sort(qr.imgs.begin(), qr.imgs.end(),
                                             [](const PendingImg &a, const PendingImg &b) { return a.offset < b.offset; });
                            rgbs.resize(qr.imgs.size());
                            req_spans.reserve(qr.imgs.size());
                            for (size_t i = 0; i < qr.imgs.size(); ++i) {
                                const auto &pi = qr.imgs[i];
                                const int count = (pi.gh >> 1) * ((pi.gw >> 1) + 1);
                                const uint64_t h = read_rgb_hash(pi.path, pi.offset, pi.gh, pi.gw, rgbs[i]);
                                req_spans.push_back(engine::hy41::ImageSpan{pi.offset, count, pi.gh, pi.gw, h});
                            }
                        }
                        const uint8_t amask = active_vram_mask();
                        if (!long_mode) {
                            assigned_vs = eng.pick_best_vram_slot(qr.ids.data(), n_p, req_spans, amask);
                            if (assigned_vs < 0 || !eng.can_fit_vram_slot(assigned_vs, n_p + 1, amask)) {
                                enter_long_mode(-1);
                                assigned_vs = -1;
                            }
                        }
                        if (!long_mode && assigned_vs >= 0) {
                            eng.select_vram_slot(assigned_vs);
                        } else {
                            save_resident_if_any();
                            eng.select_vram_slot(0);
                        }
                        slot_claimed = true;
                        eng.set_sampling(qr.sp);
                        const uint8_t reuse_mask = (!long_mode && assigned_vs >= 0) ? uint8_t(amask | (1u << assigned_vs)) : 0u;
                        cached = eng.reuse_prefix(qr.ids.data(), n_p, req_spans, reuse_mask);
                        if (!long_mode && assigned_vs >= 0 &&
                            !eng.ensure_slot_blocks(assigned_vs, n_p + 1, reuse_mask)) {
                            enter_long_mode(-1);
                            assigned_vs = -1;
                            eng.set_sampling(qr.sp);
                            cached = eng.reuse_prefix(qr.ids.data(), n_p, req_spans);
                        }
                        std::vector<engine::hy41::ImageInput> enc_imgs;
                        if (!qr.imgs.empty()) {
                            enc_imgs.reserve(qr.imgs.size());
                            for (size_t i = 0; i < qr.imgs.size(); ++i) {
                                const auto &pi = qr.imgs[i];
                                const int count = (pi.gh >> 1) * ((pi.gw >> 1) + 1);
                                engine::hy41::ImageInput img;
                                img.offset = pi.offset; img.gh = pi.gh; img.gw = pi.gw;
                                if (pi.offset + count > cached) img.embeds = eng.encode_image(rgbs[i].data(), pi.gh, pi.gw);
                                enc_imgs.push_back(std::move(img));
                            }
                        }
                        if (!long_mode && assigned_vs >= 0 &&
                            (n_p - cached) > engine::hy41::Hy41Engine::kMaxTile) {
                            ActiveSlot slot{};
                            slot.id = qr.id;
                            slot.n_p = n_p;
                            slot.cached = cached;
                            slot.emitted = 0;
                            slot.limit = std::min(qr.req_max, max_ctx - n_p);
                            slot.eff_k = (qr.sp.n_logprobs > 0) ? 0 : qr.req_k;
                            slot.req_n_lp = qr.sp.n_logprobs;
                            slot.prefilling = true;
                            slot.prompt_ids = std::move(qr.ids);
                            if (!enc_imgs.empty()) {
                                eng.prepare_image_prefill(n_p, cached, enc_imgs, req_spans, slot.pos3_full);
                                slot.enc_imgs = std::move(enc_imgs);
                            }
                            slot.img_spans = std::move(req_spans);
                            slot.pp_off = cached;
                            slot.t_pp0 = t_pp0;
                            slot.vram_slot = assigned_vs;
                            active.push_back(std::move(slot));
                            resident_id = qr.id;
                            continue;
                        }
                        if (enc_imgs.empty()) {
                            first_tok = eng.prefill(qr.ids.data() + cached, n_p - cached, true);
                        } else {
                            first_tok = eng.prefill_with_images(qr.ids.data(), n_p, cached, enc_imgs, true, req_spans);
                        }
                    } catch (const std::exception &e) {
                        const std::string emsg = sanitize_err(e.what());
                        std::fprintf(stderr, "hy41 prefill error (req %lld): %s\n", (long long)qr.id, emsg.c_str());
                        std::printf("ERR %lld %s\n", (long long)qr.id, emsg.c_str());
                        std::fflush(stdout);
                        if (std::strstr(e.what(), "illegal memory access") || std::strstr(e.what(), "launch failure")) std::_Exit(1);
                        if (slot_claimed) {
                            eng.invalidate_vram_slot(assigned_vs >= 0 ? assigned_vs : 0);
                            resident_id = -1;
                        }
                        continue;
                    }
                    const double pp_s = std::chrono::duration<double>(Clock::now() - t_pp0).count();
                    const double pp_tps = (pp_s > 0.0) ? double(n_p - cached) / pp_s : 0.0;
                    emit_tok_id(qr.id, qr.sp.n_logprobs, first_tok);
                    std::fflush(stdout);
                    const int limit = std::min(qr.req_max, max_ctx - n_p);
                    if (first_tok == 120025 || limit <= 1) {
                        try { eng.save_kv_snapshot(req_spans); } catch (const std::exception &e) {
                            std::fprintf(stderr, "hy41 snapshot error (req %lld): %s\n", (long long)qr.id, e.what());
                        }
                        const char *why = (first_tok == 120025) ? "stop" : "length";
                        std::printf("DONE %lld %d %d 1 %s %.1f 0.0\n", (long long)qr.id, n_p, cached, why, pp_tps);
                        std::fflush(stdout);
                        resident_id = -1;
                    } else {
                        ActiveSlot slot{};
                        slot.id = qr.id;
                        slot.n_p = n_p;
                        slot.cached = cached;
                        slot.emitted = 1;
                        slot.limit = limit;
                        slot.eff_k = (qr.sp.n_logprobs > 0) ? 0 : qr.req_k;
                        slot.req_n_lp = qr.sp.n_logprobs;
                        slot.cur_tok = first_tok;
                        slot.img_spans = std::move(req_spans);
                        slot.pp_tps = pp_tps;
                        slot.t_tg0 = Clock::now();
                        slot.vram_slot = assigned_vs;
                        active.push_back(std::move(slot));
                        resident_id = qr.id;
                    }
                }
                if (active.empty()) { maybe_exit_long_mode(); continue; }

                // Sweep any cancelled slots (both decoding and mid-prefill) before scheduling
                {
                    bool removed_any = false;
                    for (int i = int(active.size()) - 1; i >= 0; --i) {
                        if (active[i].cancelled) {
                            const auto &s = active[i];
                            if (s.prefilling) {
                                if (s.vram_slot >= 0 || resident_id == s.id)
                                    eng.invalidate_vram_slot(s.vram_slot >= 0 ? s.vram_slot : 0);
                                std::printf("DONE %lld %d %d 0 cancel 0.0 0.0\n",
                                            (long long)s.id, s.n_p, s.cached);
                            } else {
                                const double tg_s = std::chrono::duration<double>(Clock::now() - s.t_tg0).count();
                                const double tg_tps = (tg_s > 0.0 && s.emitted > 1) ? double(s.emitted - 1) / tg_s : 0.0;
                                std::printf("DONE %lld %d %d %d cancel %.1f %.1f\n",
                                            (long long)s.id, s.n_p, s.cached, s.emitted, s.pp_tps, tg_tps);
                            }
                            std::fflush(stdout);
                            if (resident_id == s.id) resident_id = -1;
                            active.erase(active.begin() + i);
                            removed_any = true;
                        }
                    }
                    if (removed_any) {
                        if (active.empty()) { maybe_exit_long_mode(); continue; }
                    }
                }

                std::vector<size_t> decoding_idxs;
                bool has_prefilling = false;
                for (size_t i = 0; i < active.size(); ++i) {
                    if (active[i].prefilling) has_prefilling = true;
                    else decoding_idxs.push_back(i);
                }

                // Phase 1: Advance decoding slots (batched multi-slot verify or single-slot decode)
                bool ran_batched = false;
                if (decoding_idxs.size() >= 2 && !long_mode) {
                    const uint8_t amask = active_vram_mask();
                    bool can_batch = true;
                    for (size_t idx : decoding_idxs) {
                        const auto &s = active[idx];
                        const int need_toks = std::min(max_ctx, eng.slot_pos(s.vram_slot) + std::max(1, s.eff_k + 1));
                        if (s.vram_slot < 0 || !eng.ensure_slot_blocks(s.vram_slot, need_toks, amask)) {
                            can_batch = false;
                            break;
                        }
                    }
                    if (can_batch) {
                        ran_batched = true;
                        std::vector<engine::hy41::Hy41Engine::BatchSlotReq> breqs(decoding_idxs.size());
                        for (size_t bi = 0; bi < decoding_idxs.size(); ++bi) {
                            const auto &s = active[decoding_idxs[bi]];
                            breqs[bi].vram_slot = s.vram_slot;
                            breqs[bi].anchor_tok = s.cur_tok;
                            breqs[bi].eff_k = s.eff_k;
                        }
                        try {
                            eng.batched_step(breqs, conf_thresh);
                        } catch (const std::exception &e) {
                            const std::string emsg = sanitize_err(e.what());
                            std::fprintf(stderr, "hy41 batched_step error: %s\n", emsg.c_str());
                            for (int bi = int(decoding_idxs.size()) - 1; bi >= 0; --bi) {
                                const auto &s = active[decoding_idxs[bi]];
                                std::printf("ERR %lld %s\n", (long long)s.id, emsg.c_str());
                                if (s.vram_slot >= 0) eng.invalidate_vram_slot(s.vram_slot);
                                active.erase(active.begin() + ptrdiff_t(decoding_idxs[bi]));
                            }
                            std::fflush(stdout);
                            if (std::strstr(e.what(), "illegal memory access") || std::strstr(e.what(), "launch failure")) std::_Exit(1);
                            resident_id = -1;
                            maybe_exit_long_mode();
                            continue;
                        }
                        std::vector<bool> done_flags(active.size(), false);
                        for (size_t bi = 0; bi < decoding_idxs.size(); ++bi) {
                            auto &s = active[decoding_idxs[bi]];
                            const auto &br = breqs[bi];
                            bool hit_stop = false;
                            s.cur_tok = br.next_tok;
                            for (int32_t t : br.out_tokens) {
                                if (s.req_n_lp > 0 && !br.logprobs.empty()) {
                                    std::printf("TOK %lld %d %.6f", (long long)s.id, t, br.logprobs[0].second);
                                    if (br.logprobs.size() > 1) {
                                        std::printf(" ");
                                        for (size_t li = 1; li < br.logprobs.size(); ++li)
                                            std::printf("%s%d:%.6f", li > 1 ? "," : "", br.logprobs[li].first, br.logprobs[li].second);
                                    }
                                    std::printf("\n");
                                } else {
                                    std::printf("TOK %lld %d\n", (long long)s.id, t);
                                }
                                ++s.emitted;
                                if (t == 120025) { hit_stop = true; break; }
                                if (s.emitted >= s.limit) break;
                            }
                            if (hit_stop || s.emitted >= s.limit) {
                                const double tg_s = std::chrono::duration<double>(Clock::now() - s.t_tg0).count();
                                const double tg_tps = (tg_s > 0.0 && s.emitted > 1) ? double(s.emitted - 1) / tg_s : 0.0;
                                try {
                                    eng.select_vram_slot(s.vram_slot);
                                    eng.save_kv_snapshot(s.img_spans);
                                } catch (const std::exception &e) {
                                    std::fprintf(stderr, "hy41 snapshot error (req %lld): %s\n", (long long)s.id, e.what());
                                }
                                const char *why = hit_stop ? "stop" : "length";
                                std::printf("DONE %lld %d %d %d %s %.1f %.1f\n",
                                            (long long)s.id, s.n_p, s.cached, s.emitted, why, s.pp_tps, tg_tps);
                                done_flags[decoding_idxs[bi]] = true;
                            }
                        }
                        std::fflush(stdout);
                        for (int i = int(active.size()) - 1; i >= 0; --i) {
                            if (done_flags[i]) active.erase(active.begin() + i);
                        }
                        resident_id = -1;
                        for (const auto &s : active) {
                            if (s.vram_slot == eng.active_vram_slot()) { resident_id = s.id; break; }
                        }
                        maybe_exit_long_mode();
                        if (!has_prefilling) continue;
                    }
                }

                if (!ran_batched && !decoding_idxs.empty()) {
                    if (!incoming.empty() && resident_id >= 0) {
                        for (size_t di = 0; di < decoding_idxs.size(); ++di) {
                            if (active[decoding_idxs[di]].id == resident_id) { rr_idx = di; break; }
                        }
                    }
                    rr_idx %= decoding_idxs.size();
                    const size_t slot_idx = decoding_idxs[rr_idx];
                    auto &slot = active[slot_idx];
                    bool hit_stop = false;
                    bool decode_err = false;
                    try {
                        if (slot.vram_slot >= 0) {
                            eng.select_vram_slot(slot.vram_slot);
                            resident_id = slot.id;
                            const int need_toks = std::min(max_ctx, eng.pos() + std::max(1, slot.eff_k + 1));
                            if (!long_mode && !eng.ensure_slot_blocks(slot.vram_slot, need_toks, active_vram_mask())) {
                                enter_long_mode(slot.id);
                            }
                        } else if (resident_id != slot.id) {
                            save_resident_if_any();
                            eng.select_vram_slot(0);
                            eng.restore_slot_state(slot.kv);
                            resident_id = slot.id;
                        }

                        const int pos_cur = eng.pos();
                        const int quantum = (active.size() == 1 || slot.vram_slot >= 0 || has_prefilling) ? 1
                            : (slot.eff_k > 0 ? (pos_cur >= 24576 ? 16 : (pos_cur >= 8192 ? 12 : 8)) : 24);
                        for (int q = 0; q < quantum && !hit_stop && !slot.cancelled && slot.emitted < slot.limit; ++q) {
                            if (slot.eff_k > 0 && eng.has_dfly() && eng.pos() + slot.eff_k + 1 <= max_ctx) {
                                std::vector<int32_t> step_toks;
                                slot.cur_tok = eng.speculative_step(slot.cur_tok, step_toks, slot.eff_k, conf_thresh);
                                for (int32_t t : step_toks) {
                                    emit_tok_id(slot.id, slot.req_n_lp, t);
                                    ++slot.emitted;
                                    if (t == 120025) { hit_stop = true; break; }
                                    if (slot.emitted >= slot.limit) break;
                                }
                                std::fflush(stdout);
                            } else {
                                slot.cur_tok = eng.forward_tile(&slot.cur_tok, 1, true);
                                emit_tok_id(slot.id, slot.req_n_lp, slot.cur_tok);
                                std::fflush(stdout);
                                ++slot.emitted;
                                if (slot.cur_tok == 120025) hit_stop = true;
                            }
                            {
                                std::lock_guard<std::mutex> lk(rstate->mu);
                                if (rstate->quit_req || rstate->cancel_set.count(slot.id)) {
                                    slot.cancelled = true;
                                    rstate->cancel_set.erase(slot.id);
                                }
                            }
                        }
                    } catch (const std::exception &e) {
                        const std::string emsg = sanitize_err(e.what());
                        std::fprintf(stderr, "hy41 decode error (req %lld): %s\n", (long long)slot.id, emsg.c_str());
                        std::printf("ERR %lld %s\n", (long long)slot.id, emsg.c_str());
                        std::fflush(stdout);
                        if (std::strstr(e.what(), "illegal memory access") || std::strstr(e.what(), "launch failure")) std::_Exit(1);
                        if (resident_id == slot.id) resident_id = -1;
                        eng.invalidate_vram_slot(slot.vram_slot >= 0 ? slot.vram_slot : 0);
                        active.erase(active.begin() + ptrdiff_t(slot_idx));
                        maybe_exit_long_mode();
                        decode_err = true;
                    }

                    if (!decode_err) {
                        if (hit_stop || slot.cancelled || slot.emitted >= slot.limit) {
                            const double tg_s = std::chrono::duration<double>(Clock::now() - slot.t_tg0).count();
                            const double tg_tps = (tg_s > 0.0 && slot.emitted > 1) ? double(slot.emitted - 1) / tg_s : 0.0;
                            if (!slot.cancelled) {
                                try { eng.save_kv_snapshot(slot.img_spans); } catch (const std::exception &e) {
                                    std::fprintf(stderr, "hy41 snapshot error (req %lld): %s\n", (long long)slot.id, e.what());
                                }
                            }
                            const char *why = hit_stop ? "stop" : (slot.cancelled ? "cancel" : "length");
                            std::printf("DONE %lld %d %d %d %s %.1f %.1f\n",
                                        (long long)slot.id, slot.n_p, slot.cached, slot.emitted, why, slot.pp_tps, tg_tps);
                            std::fflush(stdout);
                            resident_id = -1;
                            active.erase(active.begin() + ptrdiff_t(slot_idx));
                            maybe_exit_long_mode();
                        } else if (decoding_idxs.size() > 1) {
                            rr_idx = (rr_idx + 1) % decoding_idxs.size();
                        }
                    }
                }

                // Phase 2: Advance 1 prefill chunk (<= 1024 tokens) for the prefilling slot with
                // shortest remaining prefill (SRPT), so short follow-ups finish in ~1s instead of
                // waiting behind a long cold prefill.
                if (has_prefilling) {
                    int pp_idx = -1;
                    int best_rem = INT32_MAX;
                    for (size_t i = 0; i < active.size(); ++i) {
                        if (!active[i].prefilling) continue;
                        const int r = active[i].n_p - active[i].pp_off;
                        if (r < best_rem) { best_rem = r; pp_idx = int(i); }
                    }
                    if (pp_idx >= 0) {
                        auto &ps = active[pp_idx];
                        try {
                            if (ps.vram_slot >= 0) {
                                eng.select_vram_slot(ps.vram_slot);
                                resident_id = ps.id;
                            } else if (resident_id != ps.id) {
                                save_resident_if_any();
                                eng.select_vram_slot(0);
                                eng.restore_slot_state(ps.kv);
                                resident_id = ps.id;
                            }
                            const int rem = ps.n_p - ps.pp_off;
                            const int chunk_cap = decoding_idxs.empty() ? engine::hy41::Hy41Engine::kMaxTile : 512;
                            int t = std::min((ps.pp_off == ps.cached) ? 64 : chunk_cap, rem);
                            const int next_ck = ((ps.pp_off / engine::hy41::Hy41Engine::kSwaCkptStep) + 1) * engine::hy41::Hy41Engine::kSwaCkptStep;
                            if (ps.pp_off + t > next_ck) t = next_ck - ps.pp_off;
                            const bool is_final = (ps.pp_off + t == ps.n_p);
                            const int32_t tok = ps.enc_imgs.empty()
                                ? eng.prefill_chunk(ps.prompt_ids.data() + ps.pp_off, t, is_final)
                                : eng.prefill_image_chunk(ps.prompt_ids.data(), ps.pp_off, t, is_final,
                                                          ps.pos3_full, ps.n_p, ps.enc_imgs);
                            ps.pp_off += t;
                            if (is_final) {
                                const double pp_s = std::chrono::duration<double>(Clock::now() - ps.t_pp0).count();
                                ps.pp_tps = (pp_s > 0.0) ? double(ps.n_p - ps.cached) / pp_s : 0.0;
                                ps.prefilling = false;
                                ps.prompt_ids.clear();
                                ps.prompt_ids.shrink_to_fit();
                                ps.enc_imgs.clear();
                                ps.enc_imgs.shrink_to_fit();
                                ps.pos3_full.clear();
                                ps.pos3_full.shrink_to_fit();
                                emit_tok_id(ps.id, ps.req_n_lp, tok);
                                std::fflush(stdout);
                                ps.cur_tok = tok;
                                ps.emitted = 1;
                                ps.t_tg0 = Clock::now();
                                if (tok == 120025 || ps.limit <= 1) {
                                    try { eng.save_kv_snapshot(ps.img_spans); } catch (const std::exception &e) {
                                        std::fprintf(stderr, "hy41 snapshot error (req %lld): %s\n", (long long)ps.id, e.what());
                                    }
                                    const char *why = (tok == 120025) ? "stop" : "length";
                                    std::printf("DONE %lld %d %d 1 %s %.1f 0.0\n",
                                                (long long)ps.id, ps.n_p, ps.cached, why, ps.pp_tps);
                                    std::fflush(stdout);
                                    resident_id = -1;
                                    active.erase(active.begin() + pp_idx);
                                    maybe_exit_long_mode();
                                }
                            }
                        } catch (const std::exception &e) {
                            const std::string emsg = sanitize_err(e.what());
                            std::fprintf(stderr, "hy41 prefill chunk error (req %lld): %s\n", (long long)ps.id, emsg.c_str());
                            std::printf("ERR %lld %s\n", (long long)ps.id, emsg.c_str());
                            std::fflush(stdout);
                            if (std::strstr(e.what(), "illegal memory access") || std::strstr(e.what(), "launch failure")) std::_Exit(1);
                            if (resident_id == ps.id) resident_id = -1;
                            eng.invalidate_vram_slot(ps.vram_slot >= 0 ? ps.vram_slot : 0);
                            active.erase(active.begin() + pp_idx);
                            maybe_exit_long_mode();
                        }
                    }
                }
            }
            if (reader.joinable()) reader.join();
            return 0;
        }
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
                int hs = 0;
                if (iss >> hs) sp.has_seed = (hs != 0);
                else sp.has_seed = (sp.seed != 0);
                if (!validate_sampling(sp)) {
                    std::printf("ERR invalid sampling parameters\n");
                    std::fflush(stdout);
                    continue;
                }
                req_n_lp = sp.n_logprobs;
                eng.set_sampling(sp);
                std::printf("OK\n");
                std::fflush(stdout);
                continue;
            }
            if (line.rfind("IMG ", 0) == 0) {
                std::istringstream iss(line.substr(4));
                PendingImg pi{};
                if (!(iss >> pi.offset >> pi.gh >> pi.gw) || !(std::getline(iss >> std::ws, pi.path)) || !validate_img(pi)) {
                    pending_imgs.clear();
                    std::printf("ERR malformed or out-of-bounds image\n");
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
            if (!(iss >> req_max >> req_k >> ids_str) || req_max <= 0) {
                pending_imgs.clear();
                std::printf("ERR malformed request\n");
                std::fflush(stdout);
                continue;
            }
            req_k = std::max(0, std::min(engine::hy41::Hy41Engine::kDflyK, req_k));
            std::vector<int32_t> ids;
            if (!parse_ids(ids_str, ids) || int(ids.size()) >= max_ctx) {
                pending_imgs.clear();
                std::printf("ERR prompt length or token IDs out of bounds\n");
                std::fflush(stdout);
                continue;
            }
            g_cancel_req = 0;
            try {
                const auto t_pp0 = Clock::now();
                const int n_p = int(ids.size());
                int cached = 0;
                int32_t first_tok = -1;
                if (pending_imgs.empty()) {
                    last_img_spans.clear();
                    cached = eng.reuse_prefix(ids.data(), n_p);
                    first_tok = eng.prefill(ids.data() + cached, n_p - cached, true);
                } else {
                    std::stable_sort(pending_imgs.begin(), pending_imgs.end(),
                                     [](const PendingImg &a, const PendingImg &b) { return a.offset < b.offset; });
                    std::vector<std::vector<uint8_t>> rgbs(pending_imgs.size());
                    std::vector<engine::hy41::ImageSpan> req_spans;
                    req_spans.reserve(pending_imgs.size());
                    for (size_t i = 0; i < pending_imgs.size(); ++i) {
                        const auto &pi = pending_imgs[i];
                        const int count = (pi.gh >> 1) * ((pi.gw >> 1) + 1);
                        const uint64_t h = read_rgb_hash(pi.path, pi.offset, pi.gh, pi.gw, rgbs[i]);
                        req_spans.push_back(engine::hy41::ImageSpan{pi.offset, count, pi.gh, pi.gw, h});
                    }
                    cached = eng.reuse_prefix(ids.data(), n_p, req_spans);
                    std::vector<engine::hy41::ImageInput> enc_imgs;
                    enc_imgs.reserve(pending_imgs.size());
                    for (size_t i = 0; i < pending_imgs.size(); ++i) {
                        const auto &pi = pending_imgs[i];
                        const int count = (pi.gh >> 1) * ((pi.gw >> 1) + 1);
                        engine::hy41::ImageInput img;
                        img.offset = pi.offset;
                        img.gh = pi.gh;
                        img.gw = pi.gw;
                        if (pi.offset + count > cached) {
                            img.embeds = eng.encode_image(rgbs[i].data(), pi.gh, pi.gw);
                        }
                        enc_imgs.push_back(std::move(img));
                    }
                    last_img_spans = req_spans;
                    pending_imgs.clear();
                    first_tok = eng.prefill_with_images(ids.data(), n_p, cached, enc_imgs, true, req_spans);
                }
                const double pp_s = std::chrono::duration<double>(Clock::now() - t_pp0).count();
                const double pp_tps = (pp_s > 0.0) ? double(n_p - cached) / pp_s : 0.0;
                if (g_cancel_req) {
                    std::printf("DONE %d %d 0 cancel %.1f 0.0\n", n_p, cached, pp_tps);
                    std::fflush(stdout);
                    continue;
                }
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
                if (!g_cancel_req) eng.save_kv_snapshot(last_img_spans);
                const char *why = hit_stop ? "stop" : (g_cancel_req ? "cancel" : "length");
                std::printf("DONE %d %d %d %s %.1f %.1f\n", n_p, cached, emitted, why, pp_tps, tg_tps);
                std::fflush(stdout);
            } catch (const std::exception &e) {
                pending_imgs.clear();
                const std::string emsg = sanitize_err(e.what());
                std::fprintf(stderr, "hy41 single-slot error: %s\n", emsg.c_str());
                std::printf("ERR %s\n", emsg.c_str());
                std::fflush(stdout);
                if (std::strstr(e.what(), "illegal memory access") || std::strstr(e.what(), "launch failure")) std::_Exit(1);
                eng.invalidate_vram_slot(0);
            }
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
