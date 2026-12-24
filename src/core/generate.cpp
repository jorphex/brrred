#include "models/qwen4/dflash.hpp"
#include "models/deepseek/cpu.hpp"

#include <type_traits>

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <optional>
#include <random>
#include <unicode/regex.h>

namespace {

using namespace engine;

struct Tokenizer {
    std::array<int, 256> bytes;
    Strings pieces;
    std::vector<int> controls;
    std::map<std::pair<int, int>, std::pair<size_t, int>> ranks;
    size_t eos;
    bool marks, whole;
    std::array<std::string, 256> symbols;
    std::map<std::string, int> words;

    explicit Tokenizer(const File &file) {
        const std::string p = "tokenizer.ggml.";
        const auto &pre = file.get<std::string>(p+"pre");
        marks = pre != "qwen2";
        whole = pre == "qwen4";
        require(file.get<std::string>(p+"model") == "gpt2" && (!marks || pre == "qwen35" || whole) &&
                !file.get<bool>(p+"add_bos_token") && !file.get<bool>(p+"add_eos_token"),
                "expected a rendered byte-BPE prompt");
        const auto &vocab = file.get<Strings>(p+"tokens");
        const auto &types = file.get<Numbers>(p+"token_type");
        eos = file.get<uint64_t>(p+"eos_token_id");
        require(types.size() == vocab.size() && eos < types.size() && types[eos] == 3, "invalid token types");
        pieces.resize(vocab.size());
        std::map<std::string, int> ids;
        for (size_t i = 0; i < vocab.size(); ++i) {
            require(!vocab[i].empty() && ids.emplace(vocab[i], i).second, "bad vocabulary");
            if (types[i] == 3 || types[i] == 4) {
                controls.push_back(int(i));
                pieces[i] = vocab[i];
            } else require(types[i] == 1, "unsupported token type");
        }
        std::array<int, 512> alphabet;
        alphabet.fill(-1);
        unsigned extra = 256;
        for (unsigned i = 0; i < 256; ++i) {
            unsigned c = ((i >= 33 && i <= 126) || (i >= 161 && i <= 172) || i >= 174) ? i : extra++;
            alphabet[c] = i;
        }
        bytes.fill(-1);
        for (size_t i = 0; i < vocab.size(); ++i) {
            if (types[i] != 1) continue;
            const auto &token = vocab[i];
            for (int32_t j = 0; j < int32_t(token.size());) {
                UChar32 c;
                U8_NEXT(token.data(), j, int32_t(token.size()), c);
                require(c >= 0 && c < int(alphabet.size()) && alphabet[c] >= 0, "bad byte symbol");
                pieces[i] += char(alphabet[c]);
            }
            if (pieces[i].size() == 1) {
                auto byte = uint8_t(pieces[i][0]);
                bytes[byte] = int(i);
                symbols[byte] = token;
            }
        }
        require(std::ranges::find(bytes, -1) == bytes.end(), "incomplete byte alphabet");
        for (const auto &pair : file.get<Strings>(p+"merges")) {
            auto split = pair.find(' ');
            require(split != std::string::npos, "invalid merge");
            auto left = pair.substr(0, split), right = pair.substr(split+1);
            int a = ids.at(left), b = ids.at(right), out = ids.at(left + right);
            require(types[a] == 1 && types[b] == 1 && types[out] == 1 &&
                    ranks.emplace(std::pair{a, b}, std::pair{ranks.size(), out}).second, "invalid merge");
        }
        if (whole) words = std::move(ids);
    }

    void merge(std::string_view piece, std::vector<int> &ids) const {
        if (whole) {
            std::string word;
            for (unsigned char c : piece) word += symbols[c];
            if (auto it = words.find(word); it != words.end()) {
                ids.push_back(it->second);
                return;
            }
        }
        size_t start = ids.size();
        for (unsigned char c : piece) ids.push_back(bytes[c]);
        while (ids.size() > start+1) {
            size_t rank = ranks.size(), best = 0;
            int merged = 0;
            for (size_t j = start+1; j < ids.size(); ++j) {
                auto it = ranks.find({ids[j-1], ids[j]});
                if (it != ranks.end() && it->second.first < rank) {
                    rank = it->second.first;
                    best = j;
                    merged = it->second.second;
                }
            }
            if (!best) break;
            ids[best-1] = merged;
            ids.erase(ids.begin()+best);
        }
    }

    std::vector<int> encode(std::string_view text) const {
        require(text.size() <= 4096, "prompt exceeds tiny tokenizer budget");
        const std::string letters = marks ? R"(\p{L}\p{M})" : R"(\p{L})";
        const auto pattern = R"('(?:[sStTmMdD]|[rR][eE]|[vV][eE]|[lL][lL])|[^\r\n\p{L}\p{N}]?[)" + letters +
            R"(]+|\p{N}| ?[^\s\p{N})" + letters + R"(]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)";
        UErrorCode status = U_ZERO_ERROR;
        icu::RegexMatcher matcher(icu::UnicodeString::fromUTF8(pattern), 0, status);
        std::vector<int> ids;
        while (!text.empty()) {
            size_t offset = text.size();
            int control = -1;
            for (int id : controls) {
                size_t pos = text.find(pieces[id]);
                if (pos < offset || (pos == offset && control >= 0 && pieces[id].size() > pieces[control].size())) {
                    offset = pos;
                    control = id;
                }
            }
            if (offset) {
                auto part = icu::UnicodeString::fromUTF8({text.data(), int32_t(offset)});
                matcher.reset(part);
                size_t consumed = 0;
                while (matcher.find(status)) {
                    std::string piece;
                    matcher.group(status).toUTF8String(piece);
                    require(text.substr(consumed, piece.size()) == piece, "invalid prompt UTF-8");
                    merge(piece, ids);
                    consumed += piece.size();
                }
                require(U_SUCCESS(status) && consumed == offset, "invalid pre-tokenization");
                text.remove_prefix(offset);
            }
            if (control >= 0) {
                ids.push_back(control);
                text.remove_prefix(pieces[control].size());
            }
        }
        return ids;
    }
};

class Sampler {
    std::vector<int> order;
    std::optional<std::mt19937> rng;

public:
    Sampler(size_t vocab, std::optional<unsigned> seed) : order(vocab) {
        if (seed) rng.emplace(*seed);
    }

    int next(Input logits) {
        if (!rng) return int(std::ranges::max_element(logits) - logits.begin());
        std::iota(order.begin(), order.end(), 0);
        size_t n = std::min<size_t>(20, order.size());
        std::partial_sort(order.begin(), order.begin()+n, order.end(), [&](int a, int b) {
            return logits[a] == logits[b] ? a < b : logits[a] > logits[b];
        });
        float p[20] = {}, total = 0;
        for (size_t i = 0; i < n; ++i) total += p[i] = std::exp(logits[order[i]] - logits[order[0]]);
        double mass = 0;
        float cumulative = 0;
        size_t keep = 0;
        do {
            mass += p[keep];
            cumulative += p[keep++] / total;
        } while (keep < n && cumulative < 0.95f);
        double target = std::generate_canonical<double, 53>(*rng) * mass;
        double running = 0;
        for (size_t i = 0; i < keep; ++i) {
            running += p[i];
            if (running >= target) return order[i];
        }
        return order[keep-1];
    }
};

unsigned number(std::string_view value) {
    unsigned result;
    auto end = value.data()+value.size();
    auto parsed = std::from_chars(value.data(), end, result);
    require(parsed.ec == std::errc{} && parsed.ptr == end, "expected unsigned integer");
    return result;
}

} // namespace

int main(int argc, char **argv) {
    try {
        require(argc >= 3, "usage: engine-cpu FILE PROMPT [--tokens N] [--seed N] [--trace] "
                "[--drafter FILE [--depth 1..7]] or FILE PROMPT --tokenize");
        if (argc == 4 && std::string_view(argv[3]) == "--tokenize") {
            const Tokenizer tokenizer{File(argv[1])};
            std::cout << "prompt";
            for (int id : tokenizer.encode(argv[2])) std::cout << ' ' << id;
            std::cout << '\n';
            return std::cout ? 0 : 1;
        }
        unsigned budget = 12;
        std::optional<unsigned> seed, depth;
        std::optional<std::filesystem::path> draft_path;
        bool trace = false;
        for (int i = 3; i < argc; ++i) {
            std::string_view arg(argv[i]);
            if (arg == "--trace") trace = true;
            else if (arg == "--tokens" && i+1 < argc) budget = number(argv[++i]);
            else if (arg == "--seed" && i+1 < argc) seed = number(argv[++i]);
            else if (arg == "--drafter" && i+1 < argc) draft_path = argv[++i];
            else if (arg == "--depth" && i+1 < argc) depth = number(argv[++i]);
            else throw std::invalid_argument("invalid argument");
        }
        require(!seed || *seed != UINT32_MAX, "need a fixed seed");
        require(!depth || (draft_path && *depth && *depth < qwen4::Draft::block),
                "depth requires a drafter and must be 1..7");
        File file(argv[1]);
        const Tokenizer tokenizer(file);
        const auto prompt = tokenizer.encode(argv[2]);
        auto *sink = trace ? &std::cout : nullptr;
        auto generate = [&]<class S>(S &session, size_t context) {
            require(!prompt.empty() && budget && prompt.size()+budget <= context, "invalid context length");
            std::cout << std::setprecision(9) << "prompt";
            for (int id : prompt) std::cout << ' ' << id;
            std::cout << '\n';
            Sampler sampler(tokenizer.pieces.size(), seed);
            session.prefill(prompt);
            std::vector<int> output, pending;
            size_t accepted = 0, proposed = 0;
            output.reserve(budget);
            while (output.size() < budget) {
                int token = sampler.next(session.logits());
                // Only target draws advance the sampler. A correction or bonus
                // anchors a new block before the target consumes that token.
                if constexpr (std::is_same_v<S, qwen4::Session>) if (draft_path) {
                    if (!pending.empty() && pending.front() == token) {
                        ++accepted;
                        pending.erase(pending.begin());
                    } else if (size_t(token) != tokenizer.eos && output.size()+1 < budget) {
                        const auto count = std::min<size_t>(depth.value_or(6), budget-output.size()-1);
                        pending = session.propose(token, count);
                        proposed += pending.size();
                        if (trace) {
                            std::cout << "draft.anchor " << token << "\ndraft.proposal";
                            for (int id : pending) std::cout << ' ' << id;
                            std::cout << '\n';
                        }
                    }
                }
                output.push_back(token);
                if (size_t(token) == tokenizer.eos || output.size() == budget) break;
                session.prefill({&token, 1});
            }
            if (draft_path) std::cout << "proposed " << proposed << "\naccepted " << accepted << '\n';
            std::cout << "output";
            for (int id : output) std::cout << ' ' << id;
            std::cout << "\nbytes";
            for (int id : output)
                for (unsigned char c : tokenizer.pieces[id]) std::cout << ' ' << unsigned(c);
            std::cout << "\neos " << (size_t(output.back()) == tokenizer.eos) << '\n';
            return std::cout ? 0 : 1;
        };
        if (file.get<std::string>("general.architecture") == "deepseek41") {
            require(!draft_path, "DeepSeek does not support a Qwen4 drafter");
            const deepseek::Model model(std::move(file));
            deepseek::Session session(model, sink);
            return generate(session, model.context);
        }
        const qwen4::Model model(std::move(file));
        std::optional<qwen4::Draft> draft;
        if (draft_path) draft.emplace(model, *draft_path);
        auto session = draft ? qwen4::Session(*draft, sink) : qwen4::Session(model, sink);
        return generate(session, model.context);
    } catch (const std::exception &e) {
        std::cerr << "engine-cpu: " << e.what() << '\n';
        return 1;
    }
}
