#include "core/frames.hpp"
#include "models/glimmer/visibility.hpp"
#include "models/nemochonk/hip/tp_engine.hpp"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <numeric>
#include <poll.h>
#include <sstream>
#include <string>
#include <unistd.h>
#include <vector>

using namespace engine::nemochonk::hip;
namespace control = engine::frames;
using Clock = std::chrono::steady_clock;

namespace {

constexpr int nemo_tile = 8192; // 16 * max_batch (512): 89% 3-GPU pipeline utilization & aligns with checkpoint_step
constexpr int nemo_decode_batch = 8; // Up to 8 decoded tokens per thermal admission (~110 ms)

struct Header {
    uint32_t count, limit;
    int64_t seed;
    float temperature, top_p;
    uint8_t depth, n_logprobs;
    uint16_t top_k;
    float min_p;
};
static_assert(__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__ && sizeof(Header) == 32);
constexpr size_t max_frame_size = 1 + sizeof(Header) + 4 * size_t(max_context - 1);

int env_int(const char *name, int fallback) {
    const char *value = std::getenv(name);
    if (!value || !*value) return fallback;
    int out = 0;
    const auto end = value + std::strlen(value);
    const auto res = std::from_chars(value, end, out);
    control::require(res.ec == std::errc{} && res.ptr == end, "NemoChonk integer setting");
    return out;
}

float env_float(const char *name, float fallback) {
    const char *value = std::getenv(name);
    if (!value || !*value) return fallback;
    char *end = nullptr;
    const float out = std::strtof(value, &end);
    control::require(end && *end == '\0' && std::isfinite(out), "NemoChonk float setting");
    return out;
}

int reply_limit(const char *value) {
    if (!value) return 16384;
    int limit = 0;
    const auto end = value + std::strlen(value);
    const auto res = std::from_chars(value, end, limit);
    control::require(res.ec == std::errc{} && res.ptr == end && limit > 0 && limit < max_context,
                     "NemoChonk production reply ceiling");
    return limit;
}

bool prefix_eq(const std::vector<int> &a, const std::vector<int> &b, size_t n) {
    return a.size() >= n && b.size() >= n && std::equal(a.begin(), a.begin() + n, b.begin());
}

struct ProdRequest {
    std::vector<int> prompt;
    int limit, depth, n_logprobs, top_k;
    int64_t seed;
    float temperature, top_p, min_p;
};

ProdRequest parse_request(std::string_view body, int maximum) {
    Header h;
    control::require(body.size() >= 1 + sizeof(h) && body.front() == 'N', "NemoChonk request header");
    std::memcpy(&h, body.data() + 1, sizeof(h));
    body.remove_prefix(1 + sizeof(h));
    control::require(maximum > 0 && maximum < max_context && h.limit && h.limit <= uint32_t(maximum) &&
                     h.count && h.count <= uint32_t(max_context) - h.limit && body.size() == 4 * size_t(h.count),
                     "NemoChonk request size");
    control::require(h.depth <= 1 && h.n_logprobs <= 21 && h.seed >= -1 && h.seed <= UINT32_MAX &&
                     h.temperature >= 0.01f && h.temperature <= 2.f &&
                     h.top_p >= 0.001f && h.top_p <= 1.f && h.top_k >= 1 && h.top_k <= 64 &&
                     h.min_p >= 0.f && h.min_p <= 1.f,
                     "NemoChonk sampling");
    ProdRequest r{{}, int(h.limit), int(h.depth), int(h.n_logprobs), int(h.top_k), h.seed, h.temperature, h.top_p, h.min_p};
    r.prompt.resize(h.count);
    std::memcpy(r.prompt.data(), body.data(), body.size());
    for (int id : r.prompt) control::require(id >= 0 && id < n_vocab, "NemoChonk prompt ID");
    return r;
}

std::string record_u32(char tag, uint32_t val) {
    std::string body(1, tag);
    body.append(reinterpret_cast<const char *>(&val), sizeof(val));
    return body;
}

bool use_tp3(bool force_pp = false) {
    if (force_pp || env_int("ENGINE_NEMOCHONK_PP", 0) != 0) return false;
    int ndev = 0;
    if (hipGetDeviceCount(&ndev) != hipSuccess || ndev < 3) return false;
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            if (i == j) continue;
            int can = 0;
            if (hipDeviceCanAccessPeer(&can, i, j) != hipSuccess || !can) return false;
        }
    }
    return true;
}

template<class EngineT>
int run_production_impl(const std::string &model_path, const std::string &mtp_path) {
    control::start_production(nullptr);
    const char *bdfs = std::getenv("ENGINE_GLIMMER_BDFS");
    control::require(bdfs, "NemoChonk production requires three BDFs");
    const engine::glimmer::Visibility visibility(bdfs, true, true, true);
    int devices = 0;
    engine::hip::check(hipGetDeviceCount(&devices));
    visibility.verify(devices, [](int ordinal) {
        char bdf[32]{};
        engine::hip::check(hipDeviceGetPCIBusId(bdf, sizeof(bdf), ordinal));
        return std::string(bdf);
    });
    const int maximum = reply_limit(std::getenv("ENGINE_NEMOCHONK_MAX_OUTPUT_TOKENS"));
    const int checkpoint_step = env_int("ENGINE_NEMOCHONK_CHECKPOINT_STEP", 0);
    const int cache_slots = env_int("ENGINE_NEMOCHONK_CACHE_SLOTS", 1);
    const int cache_ram_gb = env_int("ENGINE_NEMOCHONK_CACHE_RAM_GB", 0);
    const bool cache_generated = env_int("ENGINE_NEMOCHONK_CACHE_GENERATED", 0) != 0;
    control::require(checkpoint_step == 0 || checkpoint_step == 4096 || checkpoint_step == 8192, "NemoChonk checkpoint step");
    control::require(cache_slots >= 1 && cache_slots <= 4, "NemoChonk cache slots");
    control::require(cache_ram_gb >= 0 && cache_ram_gb <= 64, "NemoChonk cache RAM GB");
    const uint64_t ram_budget = uint64_t(cache_ram_gb) << 30;
    auto slot_bytes = [](size_t toks, size_t n_cps = 0) -> uint64_t {
        return 31653888ull * (1 + uint64_t(n_cps)) + 10240ull * uint64_t(toks);
    };

    const char *lora_env = std::getenv("ENGINE_NEMOCHONK_LORA");
    const std::string lora_path = lora_env ? lora_env : "";
    const char *lora_scale_env = std::getenv("ENGINE_NEMOCHONK_LORA_SCALE");
    const std::string lora_scales_csv = lora_scale_env ? lora_scale_env : "";
    const float lora_scale = lora_scales_csv.find(',') == std::string::npos ? env_float("ENGINE_NEMOCHONK_LORA_SCALE", 1.f) : 1.f;

    auto make_engine = [&]() {
        if constexpr (std::is_same_v<EngineT, NemoChonkTpEngine>)
            return EngineT(model_path, mtp_path, lora_path, lora_scale, lora_scales_csv);
        else
            return EngineT(model_path, mtp_path, lora_path, lora_scale);
    };
    EngineT engine = make_engine();
    engine::hip::check(hipDeviceSynchronize());
    engine::hip::check(engine::hip::cleanup_status);
    control::quiet();
    control::publish("ready");
    control::admit_production();

    auto check_live = []() {
        control::require(control::regular("ready") && control::regular("go") && !control::present("hold"),
                         "NemoChonk production release");
        engine::hip::check(engine::hip::cleanup_status);
    };
    const int fd = STDIN_FILENO;
    auto quiet = [&]() {
        check_live();
        pollfd in{fd, POLLIN, 0};
        control::require(poll(&in, 1, 0) == 0, "NemoChonk premature command");
    };
    auto respond = [&](std::string_view body) {
        quiet();
        control::send_frame(fd, body, max_frame_size);
    };

    std::vector<int> active_prompt;
    std::vector<int> active_generated;
    bool active_valid = false;
    int active_floor = 0;
    std::map<int, SsmSnapshot> checkpoints;
    std::vector<SlotSnapshot> inactive_slots;

    while (true) {
        pollfd in{fd, POLLIN, 0};
        int n = 0;
        do {
            check_live();
            n = poll(&in, 1, 100);
        } while (!n);
        control::require(n > 0 && (in.revents & POLLIN), "NemoChonk production control");
        const auto body = control::recv_frame(fd, max_frame_size);
        check_live();
        if (body == "Q") break;
        const auto r = parse_request(body, maximum);
        const int prompt = int(r.prompt.size());

        // Plan cache reuse (exact mirror of NemoChonkProgress in frames.py).
        enum class Restore { Reset, LiveGen, Anchor, Checkpoint, Slot, SlotCheckpoint };
        Restore plan = Restore::Reset;
        int cached = 0;
        int slot_idx = -1;
        const int saved = active_valid ? int(active_prompt.size()) : 0;
        if (active_valid && saved > 0) {
            if (cache_generated && active_generated.size() > 1) {
                const int gen_pos = saved + int(active_generated.size()) - 1;
                if (gen_pos < prompt && prefix_eq(active_prompt, r.prompt, size_t(saved)) &&
                    std::equal(active_generated.begin(), active_generated.end() - 1, r.prompt.begin() + saved)) {
                    cached = gen_pos;
                    plan = Restore::LiveGen;
                }
            }
            if (plan == Restore::Reset && saved < prompt && prefix_eq(active_prompt, r.prompt, size_t(saved))) {
                cached = saved;
                plan = Restore::Anchor;
            }
            if (plan == Restore::Reset && checkpoint_step > 0) {
                const int bound = std::min(saved, prompt - 1);
                for (int cp = checkpoint_step; cp <= bound; cp += checkpoint_step) {
                    const int start = cp - checkpoint_step;
                    if (!std::equal(active_prompt.begin() + start, active_prompt.begin() + cp,
                                    r.prompt.begin() + start)) {
                        break;
                    }
                    if (cp > active_floor && checkpoints.count(cp)) {
                        cached = cp;
                        plan = Restore::Checkpoint;
                    }
                }
            }
        }
        for (int i = 0; i < int(inactive_slots.size()); ++i) {
            const auto &sl = inactive_slots[i];
            const int len = int(sl.ids.size());
            if (cached < len && len < prompt && prefix_eq(sl.ids, r.prompt, size_t(len))) {
                cached = len;
                plan = Restore::Slot;
                slot_idx = i;
            } else if (!sl.checkpoints.empty()) {
                for (const auto &kv : sl.checkpoints) {
                    const int cp = kv.first;
                    if (cached < cp && cp < prompt && prefix_eq(sl.ids, r.prompt, size_t(cp))) {
                        cached = cp;
                        plan = Restore::SlotCheckpoint;
                        slot_idx = i;
                    }
                }
            }
        }
        const bool do_spill = saved > 0 &&
                              (plan == Restore::Slot || plan == Restore::SlotCheckpoint || cached < saved) &&
                              (ram_budget ? slot_bytes(size_t(saved), checkpoints.size()) <= ram_budget : cache_slots > 1);
        respond(record_u32('K', uint32_t(cached)));

        int pos = cached, emitted = 0, anchor = -1, last_h_row = 0, accepted = 0;
        bool cancelled = false, prepared = false;
        int new_floor = (plan == Restore::Slot || plan == Restore::SlotCheckpoint)
                            ? cached
                            : std::min(active_floor, cached);
        std::vector<int> generated;
        control::require(r.depth == 0 || engine.has_mtp(), "NemoChonk MTP unavailable");
        const bool use_mtp = r.depth == 1 && r.n_logprobs == 0;
        std::mt19937 rng(r.seed >= 0 ? uint32_t(r.seed) : 0u);
        std::mt19937 *rng_ptr = r.seed >= 0 ? &rng : nullptr;

        while (emitted < r.limit && anchor != 2) {
            const auto cmd = control::recv_frame(fd, 1);
            quiet();
            if (cmd == "C") {
                engine.sync_output();
                cancelled = true;
                break;
            }
            control::require(cmd == "G", "NemoChonk production release");
            const auto start = Clock::now();
            const bool prefill = pos < prompt;
            const int remaining = r.limit - emitted;
            const int width = prefill ? std::min(prompt - pos, nemo_tile)
                                      : std::min(nemo_decode_batch, remaining);
            std::vector<int> drawn;
            std::vector<std::pair<uint32_t, float>> lp_buf;
            if (prefill) {
                if (!prepared) {
                    prepared = true;
                    SlotSnapshot spilled;
                    if (do_spill) {
                        engine.spill_slot(active_prompt, spilled);
                        spilled.checkpoints = std::move(checkpoints);
                        checkpoints.clear();
                    }
                    if (plan == Restore::Slot) {
                        SlotSnapshot target_slot = std::move(inactive_slots[slot_idx]);
                        inactive_slots.erase(inactive_slots.begin() + slot_idx);
                        engine.restore_slot(target_slot);
                        checkpoints.clear();
                    } else if (plan == Restore::SlotCheckpoint) {
                        SlotSnapshot target_slot = std::move(inactive_slots[slot_idx]);
                        inactive_slots.erase(inactive_slots.begin() + slot_idx);
                        engine.restore_slot_checkpoint(target_slot, cached);
                        checkpoints.clear();
                    } else if (plan == Restore::LiveGen) {
                        engine.set_pos_keep_live(cached);
                    } else if (plan == Restore::Anchor) {
                        engine.restore_anchor(cached);
                    } else if (plan == Restore::Checkpoint) {
                        const auto &cp_map = do_spill ? spilled.checkpoints : checkpoints;
                        engine.restore_ssm(cp_map.at(cached), cached);
                        if (do_spill) {
                            for (const auto &kv : spilled.checkpoints) {
                                if (kv.first <= cached) checkpoints.emplace(kv.first, kv.second);
                            }
                        } else {
                            for (auto it = checkpoints.upper_bound(cached); it != checkpoints.end(); ) {
                                it = checkpoints.erase(it);
                            }
                        }
                    } else {
                        engine.reset();
                        checkpoints.clear();
                    }
                    if (do_spill) {
                        inactive_slots.insert(inactive_slots.begin(), std::move(spilled));
                        if (ram_budget) {
                            uint64_t total = 0;
                            size_t keep = 0;
                            for (const auto &sl : inactive_slots) {
                                const uint64_t b = slot_bytes(sl.ids.size(), sl.checkpoints.size());
                                if (total + b > ram_budget) break;
                                total += b;
                                ++keep;
                            }
                            inactive_slots.resize(keep);
                        } else if (int(inactive_slots.size()) > cache_slots - 1) {
                            inactive_slots.resize(size_t(cache_slots - 1));
                        }
                    }
                }
                int last_n = 0;
                int done = 0;
                while (done < width) {
                    int step = width - done;
                    if (checkpoint_step > 0) {
                        const int next_cp = ((pos / checkpoint_step) + 1) * checkpoint_step;
                        if (next_cp <= pos + step) step = next_cp - pos;
                    }
                    last_n = engine.prefill_slice(r.prompt.data() + pos, step);
                    pos += step;
                    done += step;
                    if (checkpoint_step > 0 && pos % checkpoint_step == 0) {
                        engine.capture_ssm(checkpoints[pos]);
                    }
                }
                if (pos == prompt) {
                    engine.save_anchor();
                    anchor = engine.project_row(last_n - 1, rng_ptr, r.temperature, r.top_p, r.top_k, r.min_p,
                                                r.n_logprobs, r.n_logprobs ? &lp_buf : nullptr);
                    last_h_row = 0;
                    drawn.push_back(anchor);
                } else {
                    engine.sync_output();
                }
            } else {
                while (int(drawn.size()) < width && anchor != 2) {
                    const int left = width - int(drawn.size());
                    if (use_mtp && left >= 3) {
                        engine.decode_mtp2_round(anchor, last_h_row, drawn, width, accepted,
                                                 rng_ptr, r.temperature, r.top_p, r.top_k, r.min_p);
                    } else if (use_mtp && left >= 2) {
                        engine.decode_mtp_round(anchor, last_h_row, drawn, width, accepted,
                                                rng_ptr, r.temperature, r.top_p, r.top_k, r.min_p);
                    } else {
                        anchor = engine.decode_one(anchor, rng_ptr, r.temperature, r.top_p, r.top_k, r.min_p,
                                                   r.n_logprobs, r.n_logprobs ? &lp_buf : nullptr);
                        last_h_row = 0;
                        drawn.push_back(anchor);
                    }
                }
            }
            const auto elapsed = std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count();
            const uint64_t ns = std::max<int64_t>(elapsed, 1);
            std::string reply = record_u32(prefill ? 'P' : 'D', uint32_t(width));
            reply.append(reinterpret_cast<const char *>(&ns), sizeof(ns));
            for (int id : drawn) {
                const uint32_t u = uint32_t(id);
                reply.append(reinterpret_cast<const char *>(&u), sizeof(u));
                generated.push_back(id);
            }
            if (r.n_logprobs > 0) {
                for (const auto &[lid, lval] : lp_buf) {
                    reply.append(reinterpret_cast<const char *>(&lid), sizeof(lid));
                    reply.append(reinterpret_cast<const char *>(&lval), sizeof(lval));
                }
            }
            emitted += int(drawn.size());
            respond(reply);
        }
        respond(cancelled ? "C" : "F");
        if (emitted > 0) {
            active_prompt = r.prompt;
            active_valid = true;
            active_floor = new_floor;
            active_generated = (!cancelled && cache_generated) ? std::move(generated) : std::vector<int>{};
        } else if (prepared) {
            active_valid = false;
            active_prompt.clear();
            active_generated.clear();
            active_floor = 0;
            checkpoints.clear();
        }
    }
    engine.sync_output();
    NemoChonkEngine::log_minp_stats("close");
    control::publish("closed");
    printf("NemoChonk passed\n");
    fflush(stdout);
    return 0;
}

int run_production(const std::string &model_path, const std::string &mtp_path) {
    if (use_tp3()) return run_production_impl<NemoChonkTpEngine>(model_path, mtp_path);
    return run_production_impl<NemoChonkEngine>(model_path, mtp_path);
}

template<class EngineT>
int run_cli_impl(const std::string &model_path, const std::string &mtp_path,
                 const std::string &lora_path, float lora_scale, const std::string &lora_scales_csv,
                 const std::vector<std::pair<std::string, std::vector<int>>> &cases,
                 int gen_tokens, int show_top, const char *mode_name) {
    const auto t_load0 = Clock::now();
    auto make_engine = [&]() {
        if constexpr (std::is_same_v<EngineT, NemoChonkTpEngine>)
            return EngineT(model_path, mtp_path, lora_path, lora_scale, lora_scales_csv);
        else
            return EngineT(model_path, mtp_path, lora_path, lora_scale);
    };
    EngineT engine = make_engine();
    const double load_s = std::chrono::duration<double>(Clock::now() - t_load0).count();
    printf("Loaded NemoChonk 95B MXFP4%s%s (%s) across 3 GPUs in %.2f s\n",
           engine.has_mtp() ? " + MTP blk.40" : "", lora_path.empty() ? "" : " + LoRA", mode_name, load_s);
    fflush(stdout);

    for (const auto &[label, prompt] : cases) {
        engine.reset();
        const auto t_pp0 = Clock::now();
        int tok = engine.prefill(prompt);
        const double pp_s = std::chrono::duration<double>(Clock::now() - t_pp0).count();
        printf("[%s] Prefill %zu tokens in %.3f s (%.1f tok/s), first=%d\n",
               label.c_str(), prompt.size(), pp_s, double(prompt.size()) / pp_s, tok);

        if (show_top > 0) {
            std::vector<float> logits;
            engine.read_logits(logits);
            std::vector<int> idx(logits.size());
            std::iota(idx.begin(), idx.end(), 0);
            std::partial_sort(idx.begin(), idx.begin() + show_top, idx.end(),
                              [&](int a, int b) { return logits[a] > logits[b]; });
            printf("[%s] Top-%d:", label.c_str(), show_top);
            for (int i = 0; i < show_top; ++i) printf(" %d(%.4f)", idx[i], logits[idx[i]]);
            printf("\n");
        }

        std::vector<int> out = {tok};
        if (engine.has_mtp()) {
            int last_h_row = 0, accepted = 0, rounds = 0;
            if (gen_tokens > 1 && tok != 2) {
                if (gen_tokens - int(out.size()) >= 3) {
                    engine.decode_mtp2_round(tok, last_h_row, out, gen_tokens, accepted);
                } else {
                    engine.decode_mtp_round(tok, last_h_row, out, gen_tokens, accepted);
                }
                ++rounds;
            }
            const int before = int(out.size());
            const int acc_before = accepted, rnd_before = rounds;
            const auto t_tg0 = Clock::now();
            while (int(out.size()) < gen_tokens && tok != 2) {
                if (gen_tokens - int(out.size()) >= 3) {
                    engine.decode_mtp2_round(tok, last_h_row, out, gen_tokens, accepted);
                } else {
                    engine.decode_mtp_round(tok, last_h_row, out, gen_tokens, accepted);
                }
                ++rounds;
            }
            const double tg_s = std::chrono::duration<double>(Clock::now() - t_tg0).count();
            const int timed = int(out.size()) - before;
            const int tr = rounds - rnd_before, ta = accepted - acc_before;
            if (timed > 0) {
                printf("[%s] MTP Decode %d timed tokens in %.3f s (%.2f tok/s, accept=%d/%d = %.1f%%)\n",
                       label.c_str(), timed, tg_s, double(timed) / tg_s, ta, tr, tr ? 100.0 * ta / tr : 0.0);
            }
        } else {
            if (gen_tokens > 1 && tok != 2) {
                tok = engine.decode_one(tok);
                out.push_back(tok);
            }
            const auto t_tg0 = Clock::now();
            for (int i = 2; i < gen_tokens && tok != 2; ++i) {
                tok = engine.decode_one(tok);
                out.push_back(tok);
            }
            const double tg_s = std::chrono::duration<double>(Clock::now() - t_tg0).count();
            const int timed = int(out.size()) - 2;
            if (timed > 0) {
                printf("[%s] Decode %d timed tokens in %.3f s (%.2f tok/s)\n",
                       label.c_str(), timed, tg_s, double(timed) / tg_s);
            }
        }
        printf("[%s] IDs:", label.c_str());
        for (int id : out) printf(" %d", id);
        printf("\n");
        fflush(stdout);
    }
    return 0;
}

std::vector<int> parse_ids(const std::string &s) {
    std::vector<int> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (!item.empty()) out.push_back(std::stoi(item));
    }
    return out;
}

std::vector<int> load_ids_file(const std::string &path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("Cannot open prompt file: " + path);
    std::vector<int> out;
    int id;
    while (in >> id) out.push_back(id);
    return out;
}

} // namespace

int main(int argc, char **argv) {
    if (argc >= 3 && std::string(argv[1]) == "--serve-production") {
        const std::string model_path = argv[2];
        const std::string mtp_path = argc >= 4 ? argv[3] : "";
        return run_production(model_path, mtp_path);
    }
    if (argc < 2) {
        fprintf(stderr, "Usage: %s <model.gguf> [--mtp mtp.gguf] [--lora lora.gguf] [--lora-scale S] [--pp] [--prompt-ids 1,2,...] [--prompt-file path]... [--gen N] [--top-k K]\n", argv[0]);
        return 1;
    }
    const std::string model_path = argv[1];
    std::string mtp_path, lora_path, lora_scales_csv;
    float lora_scale = 1.f;
    std::vector<std::pair<std::string, std::vector<int>>> cases;
    int gen_tokens = 64;
    int show_top = 0;
    bool force_pp = false;

    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--prompt-ids" && i + 1 < argc) cases.push_back({"inline", parse_ids(argv[++i])});
        else if (a == "--prompt-file" && i + 1 < argc) {
            std::string p = argv[++i];
            cases.push_back({p, load_ids_file(p)});
        }
        else if (a == "--mtp" && i + 1 < argc) mtp_path = argv[++i];
        else if (a == "--lora" && i + 1 < argc) {
            if (!lora_path.empty()) lora_path += ",";
            lora_path += argv[++i];
        }
        else if (a == "--lora-scale" && i + 1 < argc) {
            const std::string sv = argv[++i];
            if (!lora_scales_csv.empty()) lora_scales_csv += ",";
            lora_scales_csv += sv;
            if (sv.find(',') == std::string::npos) lora_scale = std::stof(sv);
        }
        else if (a == "--pp") force_pp = true;
        else if (a == "--gen" && i + 1 < argc) gen_tokens = std::stoi(argv[++i]);
        else if (a == "--top-k" && i + 1 < argc) show_top = std::stoi(argv[++i]);
    }
    if (cases.empty()) {
        cases.push_back({"default", {1, 36, 3745, 69242, 1322, 7435, 1719, 1449, 1557, 1418, 2358, 23665, 37, 3, 14603, 1460, 1032, 1050, 1677, 1032, 1050, 1063, 110870, 1724, 3756, 1327, 3824, 1046, 4}});
    }

    if (use_tp3(force_pp)) return run_cli_impl<NemoChonkTpEngine>(model_path, mtp_path, lora_path, lora_scale, lora_scales_csv, cases, gen_tokens, show_top, "TP=3");
    return run_cli_impl<NemoChonkEngine>(model_path, mtp_path, lora_path, lora_scale, lora_scales_csv, cases, gen_tokens, show_top, "PP=3");
}
