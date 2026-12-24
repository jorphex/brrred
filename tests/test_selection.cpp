#include "swift-io.hpp"
#include "hip/sample.hpp"
#include "hip/request.hpp"
#include "hip/draft.hpp"
#include <sstream>
#include <cmath>
#include <stdexcept>

using namespace engine::swift;

static Pick entry(float x, int id) {
    uint32_t bits;
    std::memcpy(&bits, &x, sizeof(bits));
    return score(bits, id);
}

static void require(bool value) {
    if (!value) throw std::runtime_error("Swift selection mismatch");
}

static void seeded_ties() {
    // Pinned llama.cpp with libstdc++, k=20, p=.95. ID ordering gives 2 instead of 3.
    std::vector<float> logits(vocab, -100.f);
    for (int i=0; i<20; ++i) logits[(7+i)%20] = -.001f*(i==16 ? 15 : i);
    std::mt19937 rng(42);
    require(sample(logits, &rng)==3);
    std::fill_n(logits.begin(), 21, 0.f);
    rng.seed(42);
    require(sample(logits, &rng)==9);
    logits[75]=100.f;
    rng.seed(42);
    require(sample(logits, &rng)==75);
    std::mt19937 expected(42);
    std::uniform_real_distribution<double>()(expected);
    require(rng==expected);
}

static void contexts() {
    require(Context{}.target==96 && Context{}.draft==64);
    for (int n : {96,128,256,512,1024,2048,4096,8192,16384,32768}) {
        std::istringstream cfg(std::to_string(n)+(n>4096 ? " 14" : ""));
        auto c=read_context(cfg);
        require(c.target==n && c.draft==n && c.stride()==std::max(n,256));
        require(c.indexed()==(n>=4096));
        for (int total : {n-1,n,n+1,n+2}) {
            std::ostringstream text;
            text<<"1 "<<total-8<<" 8 42";
            for (int i=0;i<total-8;++i) text<<" 0";
            std::istringstream in(text.str()), depth("6");
            try {
                auto batch=requests(in,c);
                require(total<=n+1);
                try {
                    require(draft_depth(depth,batch,c)==6 && total<=n);
                } catch (const std::invalid_argument &) { require(total>n); }
            } catch (const std::invalid_argument &) { require(total>n+1); }
        }
    }
    for (int width=1;width<=7;++width) {
        std::istringstream cfg("4096 "+std::to_string(width));
        const auto c=read_context(cfg);
        for (int length=1;length<=c.target;++length) {
            int i=0;
            while (i<length) {
                int count=c.prompt_width(i,length-i);
                require(count==(i==0 ? (length>=7 ? 7 : 1) : std::min(width,length-i)));
                i+=count;
            }
            require(i==length);
        }
    }
    std::istringstream wide("4096 14");
    const auto c=read_context(wide);
    for (int length=1;length<=c.target;++length) {
        int i=0;
        while (i<length) {
            int n=c.prompt_width(i,length-i);
            require(n==(!i ? (length<7 ? 1 : 7) : length-i>=14 ? 14 : std::min(7,length-i)));
            i+=n;
        }
        require(i==length);
    }
    std::istringstream config("4096 28");
    const auto wide28=read_context(config);
    for (int length=1;length<=wide28.target;++length) {
        int i=0, boundary=245;
        while (i<length) {
            if (i==boundary) boundary+=238;
            const int remaining=(length>512 ? std::min(length,boundary) : length)-i;
            const int n=wide28.prompt_width(i,length-i);
            require(n==(!i ? (length<7 ? 1 : 7) : remaining>=28 ? 28 : remaining>=14 ? 14 : std::min(7,remaining)));
            i+=n;
        }
        require(i==length);
    }
    for (int length : {512,513,2052,4095,4096,4097}) {
        std::ostringstream text;
        text<<"2 1 1 -1 0 s .7 .8 1.5 "<<length<<" 1 42";
        for (int i=0;i<length;++i) text<<" 0";
        std::istringstream input(text.str()), legacy(text.str()), depth("4");
        if (length>4096) {
            try { requests(input,wide28); require(false); } catch (const std::invalid_argument &) {}
            continue;
        }
        require(requests(legacy,c).size()==2);
        const auto batch=requests(input,wide28);
        require(batch.size()==2);
        try {
            require(draft_depth(depth,batch,wide28)==4 && length<4096);
        } catch (const std::invalid_argument &) { require(length==4096); }
    }
    for (auto word : {"8192","8192 1","8192 7","8192 28","8193 14","12288 14","16384","16384 7","16384 28","16385 14","262144 14","32768","32768 7","32768 28","32769 14","2048 28","512 28","4096 27","4096 29","128 13","128 15","","0","64","95","97","2049","2052","128 0","128 8","128 -1","128 1 2","128 abc","-1","2147483648"}) {
        std::istringstream in(word);
        try { read_context(in); require(false); } catch (const std::invalid_argument &) {}
    }
}

int main() {
    contexts();
    std::istringstream adjacent("7+8");
    int parsed;
    require(!read_number(adjacent,parsed));
    std::istringstream valid("2 1 96 -1 0 2 1 4294967295 248319 1");
    auto batch = requests(valid);
    require(batch.size()==2 && batch[0].limit==96 && batch[0].seed==-1 &&
            batch[1].seed==UINT32_MAX && batch[1].prompt==std::vector<int>({248319,1}));
    for (auto *text : {"0","5","1 0 1 -1","1 2 96 -1 3 4","1 1 1 -2 9","1 1 1 4294967296 9",
                       "1 1 0 -1 7","1 1 1 -1 248320","1 1 1 -1 -1","1 1 1 -1+7","1 1 1 -1 0 x","2 1 1 -1 7"}) {
        std::istringstream bad(text);
        try { requests(bad); require(false); } catch (const std::invalid_argument &) {}
    }
    require(end_token(248046) && end_token(248063) && !end_token(248045) && !end_token(248068));
    for (int d : {2,4,6}) {
        std::istringstream in(std::to_string(d));
        require(draft_depth(in,{{{0},63,-1}})==d);
    }
    for (auto text : {"", "0", "3", "8", "2 6", "2x"}) {
        std::istringstream in(text);
        try { draft_depth(in,{{{1},1,-1}}); require(false); } catch (const std::invalid_argument &) {}
    }
    std::istringstream depth("2");
    try { draft_depth(depth,batch); require(false); } catch (const std::invalid_argument &) {}
    DraftPath path;
    path.rows[0].ids[2]=42;
    path.rows[1].ids[5]=91;
    path.scores[0][0][2]=1;
    path.scores[1][2][5]=1;
    path.walk(9,3);
    require(path.ids[0]==9 && path.ids[1]==42 && path.ids[2]==91);
    path.scores[1][2][4]=1;
    try { path.walk(9,3); require(false); } catch (const DraftTie &) {}
    seeded_ties();
    std::istringstream custom("2 s .7 .8 1.5 1 1 0 1 1 1 -1 2");
    auto parsed_batch=requests(custom);
    require(parsed_batch[0].sampling.temperature==.7f && parsed_batch[0].sampling.top_p==.8f &&
            parsed_batch[0].sampling.presence==1.5f && parsed_batch[1].sampling.presence==0);
    for (auto *text : {"s nan .8 1", "s 0 .8 1", "s 1 1.1 0", "s .7 .8 -1", "s .7 .8 1x"}) {
        std::istringstream in(std::string("1 ")+text+" 1 1 0 0");
        try { requests(in); require(false); } catch (const std::invalid_argument &) {}
    }
    Sampler sampler{parsed_batch[0].sampling,{}};
    std::vector<float> logits(vocab,-100);
    logits[0]=1.4f; logits[1]=1;
    for (int i=0;i<64;++i) sampler.accept(i);
    sampler.settings.top_p=.1f;
    std::mt19937 rng(7);
    require(sample(logits,&rng,sampler)==0);
    sampler.accept(0);
    sampler.accept(0);
    require(sample(logits,&rng,sampler)==1);
    for (const char *invalid : {"2147483648", "1 +", "-1", "248320", "3 x", "1+2"}) {
        std::istringstream input(invalid);
        try { read_mask(input); } catch (const std::runtime_error &) { continue; }
        require(false);
    }
    std::istringstream empty("  "), ids("0 248319");
    require(read_mask(empty).empty() && read_mask(ids) == std::vector<int>({0, 248319}));
    bool failed = false;
    try { marker("."); } catch (const std::runtime_error &) { failed = true; }
    require(failed);

    failed = false;
    try { present("."); } catch (const std::runtime_error &) { failed = true; }
    require(failed);

    auto zero = merge_pick(entry(-0.0f, 0), entry(0.0f, 1));
    require(zero.id == 0 && greedy(zero, {}) == Fallback::tie);
    auto best = merge_pick(zero, entry(1, 2));
    require(best.id == 2 && greedy(best, {}) == Fallback::none);
    require(greedy(best, {2}) == Fallback::suppressed);
    require(greedy(merge_pick(best, entry(-INFINITY, 3)), {}) == Fallback::nonfinite);

    Tile data[tiles];
    for (int i = 0; i < tiles; ++i)
        for (int j = 0; j <= kept; ++j) data[i].rank[j] = entry(-100, i+j*tiles);
    Shortlist out{};
    for (int i = 0; i < top_k; ++i) data[i].rank[0] = entry(19-i, i);
    require(shortlist(data, {}, out) == Fallback::none);
    for (int i = 0; i < top_k; ++i) require(out.ids[i] == i && out.logits[i] == 19-i);
    require(shortlist(data, {19}, out) == Fallback::suppressed);
    data[20].rank[0] = entry(-0.f, 20);
    require(shortlist(data, {}, out) == Fallback::tie);
    for (int i = 1; i <= kept; ++i) data[0].rank[i] = entry(19.5f-i, i*tiles);
    require(shortlist(data, {}, out) == Fallback::bound);
    data[tiles-1].rank[0] = entry(NAN, vocab-1);
    require(shortlist(data, {}, out) == Fallback::nonfinite);
}
