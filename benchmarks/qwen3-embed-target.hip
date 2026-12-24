// Resident native HIP Qwen3-Embedding-8B Q8_0 worker (packed multi-sequence batching).
// Binary stdin/stdout protocol:
//   input:  uint32_t n_seqs (0 = clean exit),
//           uint32_t lengths[n_seqs],
//           int32_t  ids[sum(lengths)]
//   output: float32  embeddings[n_seqs * 4096]

#include "models/qwen3_embed/hip/engine.hpp"

#include <cstdio>
#include <cstdlib>
#include <vector>

using namespace engine::qwen3_embed::hip;

static bool read_exact(void *dst, size_t n) {
    return std::fread(dst, 1, n, stdin) == n;
}

int main(int argc, char **argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: %s <Qwen3-Embedding-8B-Q8_0.gguf>\n", argv[0]);
        return 2;
    }
    try {
        Qwen3EmbedEngine engine(argv[1]);
        std::fprintf(stderr, "READY\n");
        std::fflush(stderr);

        std::vector<uint32_t> lengths;
        std::vector<int> ids;
        std::vector<float> out;
        uint32_t n_seqs = 0;
        while (read_exact(&n_seqs, sizeof(n_seqs))) {
            if (n_seqs == 0) break;
            lengths.resize(n_seqs);
            if (!read_exact(lengths.data(), size_t(n_seqs) * sizeof(uint32_t))) return 1;
            size_t total = 0;
            for (uint32_t l : lengths) total += l;
            ids.resize(total);
            if (!read_exact(ids.data(), total * sizeof(int))) return 1;
            out.resize(size_t(n_seqs) * n_embd);

            // Pack sequences into chunks of <= max_seq tokens.
            size_t seq_off = 0, tok_off = 0;
            while (seq_off < n_seqs) {
                size_t chunk_seqs = 0, chunk_toks = 0;
                while (seq_off + chunk_seqs < n_seqs &&
                       chunk_toks + lengths[seq_off + chunk_seqs] <= size_t(max_seq)) {
                    chunk_toks += lengths[seq_off + chunk_seqs];
                    ++chunk_seqs;
                }
                if (chunk_seqs == 0) return 1;
                engine.embed_batch(ids.data() + tok_off, lengths.data() + seq_off,
                                   int(chunk_seqs), out.data() + seq_off * n_embd);
                seq_off += chunk_seqs;
                tok_off += chunk_toks;
            }

            const size_t n_floats = size_t(n_seqs) * n_embd;
            if (std::fwrite(out.data(), sizeof(float), n_floats, stdout) != n_floats) return 1;
            std::fflush(stdout);
        }
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
