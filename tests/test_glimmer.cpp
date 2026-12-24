#include "models/glimmer/draft.hpp"
#include "models/glimmer/packed.hpp"
#include "models/glimmer/request.hpp"
#include "models/glimmer/visibility.hpp"
#include <sstream>
#include <cstring>
#include <stdexcept>

using namespace engine::glimmer;

static void check(bool ok) {
    if (!ok) throw std::runtime_error("Glimmer reference mismatch");
}

int main() {
    // Expected rows from f78cebff8 dequantize_row_q4_K and the generic Q4_K x Q8_K dot.
    Q4 w[2]{};
    Q8 y[2]{};
    float x[512]{}, decoded[512]{};
    const Q8 zero{};
    auto packed = pack(x);
    check(!std::memcmp(&zero, &packed, sizeof zero));
    for (int b = 0; b < 2; ++b) {
        w[b].d = _Float16(.015625f*(b+1));
        w[b].minimum = _Float16(.0625f);
        for (int i = 0; i < 140; ++i) {
            auto v = uint8_t(i*29 + 7*b + 41);
            if (i < 12) w[b].scales[i] = v;
            else w[b].qs[i-12] = v;
        }
        for (int i = 256*b; i < 256*(b+1); ++i) x[i] = ((i*37)%255-127)/128.f;
        unpack(w[b], decoded+256*b);
        y[b] = pack(x+256*b);
        check(y[b].d == (b ? -1 : 1)/128.f);
        for (int i = 0; i < 256; ++i) check(y[b].qs[i]*y[b].d == x[256*b+i]);
    }
    check(decoded[0] == 0x1.64p+0f && decoded[33] == -0x1.58p+1f && decoded[97] == -0x1.ap+1f);
    check(decoded[132] == -0x1.ecp+0f && decoded[173] == -0x1.7p-1f && decoded[255] == 0x1.58p+2f);
    check(decoded[266] == 0x1.2cp+4f && decoded[491] == 0x1.6ap+3f);
    check(dot(w, y, 1) == -0x1.beb58p+4f && dot(w, y, 2) == -0x1.f9ddcp+5f);
    float ties[256]{127, -127, 1.5f, 2.5f};
    packed = pack(ties);
    check(packed.d == -1 && packed.qs[2] == -2 && packed.qs[3] == -2 && packed.sums[0] == -4);
    for (float v : {NAN, INFINITY, -INFINITY, 0x1p-140f}) {
        float input[256]{v};
        try { (void)pack(input); }
        catch (const std::domain_error &) { continue; }
        check(false);
    }

    // Glimmer block 0, position 4, head 0. Captured before and after each
    // operation with the generic CPU backend of f78cebff8 and FP32 KV.
    Row q(dim);
    q[0] = 0x1.a4f874p+0f;
    q[1] = -0x1.92e2f0p+2f;
    q[126] = -0x1.d1e624p-1f;
    q[127] = 0x1.01470cp+2f;
    rotate(q, 4);
    check(q[0] == -0x1.75b258p+2f && q[1] == 0x1.6f648p+1f);
    check(q[126] == -0x1.d1eb50p-1f && q[127] == 0x1.0146e6p+2f);
    float scores[]{0x1.c8de0cp+5f, -0x1.de921ep+4f, 0x1.918342p+6f, 0x1.0ace48p+7f, 0x1.8510d2p+6f};
    softmax(scores, 5);
    float expected[]{0x1.19d2f6p-10f, 0x1.079946p-21f, 0x1.9376fap-5f, 0x1.d3146ep-1f, 0x1.327296p-5f};
    check(!std::memcmp(scores, expected, sizeof scores));

    // The first visible key after eviction occupies lane one of the first SSE2 sum.
    float shifted[]{0x1.2f8p+5f,-0x1.8e8p+5f,0x1.4cp+5f,0x1.9ap+3f,0x1.3bp+5f};
    softmax(shifted,5,1);
    float masked[]{0x1.1b4ce8p-2f,0x1.f0cdfp-14f,0x1.842658p-2f,0x1.ebee72p-6f,0x1.41aeccp-2f};
    check(!std::memcmp(shifted,masked,sizeof masked));

    // Packed bytes retain the reference j % 8 accumulator order. Negative
    // sums are reconstructed from an unsigned low and a signed high byte.
    for (int b = 0; b < 2; ++b) {
        const auto weight = transpose(w[b]);
        const auto activation = transpose(y[b]);
        check(!std::memcmp(&weight.header, &w[b], 16));
        check(activation.d == y[b].d);
        for (int g = 0; g < 8; ++g) {
            const int shift = (g % 4) * 8;
            const int sum = uint8_t(activation.lo[g/4] >> shift)
                            + 256 * int8_t(activation.hi[g/4] >> shift);
            check(sum == y[b].sums[2*g] + y[b].sums[2*g+1]);
            for (int j = 0; j < 32; ++j) {
                const int at = 8 * (j / 8);
                auto codes = weight.lane[j%8].word[g/2];
                check(int((codes >> (at + 4*(g%2))) & 15) == code(w[b], g, j));
                auto values = activation.lane[j%8][g/4].word[g%4];
                check(int8_t(values >> at) == y[b].qs[32*g+j]);
            }
        }
    }
    double powers[32];
    for (int i = 0; i < 32; ++i) powers[i] = std::exp2(double(i)/32);
    for (float value : {-106.f, -100.f, -1.125f, -0.5f, 0.f, 1.25f, 4.125f, 89.f})
        check(gate_exp(value, powers) == std::exp(value));

    for(int end : {1, 2047, 2048, 2049, 2208, 2209, 4095, 4096, 4097, 8191, 8192, 8193,
                   16383, 16384, 16385, 32767, 32768}) {
        check(end-visible(end,true)==std::max(0,end-2048));
        check(visible(end,false)==end);
    }
    for(int n=1;n<=block_size;++n) {
        std::vector<int> ids(n);
        std::iota(ids.begin(),ids.end(),100);
        for(int i=0;i<n;++i) {
            for(int mode=0;mode<3;++mode) {
                Prefix cache;
                cache.begin(3,32);
                cache.commit(3);
                cache.begin(n,32);
                std::mt19937 rng(42), expected(42);
                auto tokens=accept(ids,mode==2?i+1:n,[&](int row){
                    rng();
                    return row==i && mode==0 ? 999 : 101+row;
                },[&](int id){return mode==1 && id==101+i;});
                expected.discard(i+1);
                check(rng==expected && int(tokens.size())==i+1);
                check(tokens.back()==(mode==0?999:101+i));
                cache.commit(tokens.size());
                check(cache.size()==4+i);
                cache.begin(1,32);
                cache.commit(0);
                check(cache.size()==4+i);
                cache.reset();
                check(!cache.size());
            }
        }
    }
    for(int cap:{32,64,4096,8192,16384,32768}) {
        int rows=0;
        for(int i=0;i<52;++i) {
            check(cache_rows(i,cap)==rows);
            rows+=i%4==3?cap:std::min(cap,2208);
        }
        check(cache_rows(52,cap)==rows);
    }
    // A head read starts at its first slice, then steps through the tile.
    for(int slot=0;slot<target_capacity;++slot)
        for(int j=0;j<kv;++j) {
            int at=key_offset(slot,j);
            check(at==(slot/16)*16*kv+((j/4)*16+slot%16)*4+j%4);
            check(at==key_offset(slot,j/dim*dim)+key_offset(0,j%dim));
        }
    check(target_capacity==32768 && ring_size==2208);
    Prefix history;
    std::array<int,ring_size> cache{};
    for(int pos=0;pos<=target_capacity-32;++pos) {
        history.begin(32,target_capacity);
        const int start=cache_slot(pos,true), first=contiguous_rows(start,32,true);
        std::iota(cache.begin()+start,cache.begin()+start+first,pos);
        std::iota(cache.begin(),cache.begin()+32-first,pos+first);
        // Even a write across slot zero must leave the full committed window intact.
        const int oldest=std::max(0,pos-2048), n=pos+32-oldest;
        const int slot=cache_slot(oldest,true), before_wrap=contiguous_rows(slot,n,true);
        check(contiguous_rows(0,pos+32,false)==pos+32);
        for(int j=0;j<n;++j) {
            int at=j<before_wrap?slot+j:j-before_wrap;
            check(at==cache_slot(oldest+j,true) && cache[at]==oldest+j);
            check(cache_slot(oldest+j,false)==oldest+j);
        }
        history.commit(1);
        check(history.size()==pos+1);
    }
    Prefix prefix;
    auto rejected=[](auto f) {
        try { f(); } catch(const std::runtime_error &) {return true;}
        return false;
    };
    {
        const char *first="0000:01:00.0", *pair="0000:01:00.0,0000:02:00.0";
        const char *all="0000:01:00.0,0000:02:00.0,0000:03:00.0";
        auto bdf=[&](int i){return std::string(all+13*i,12);};
        const Visibility single(first,true,false,false),mirror(pair,true,true,false),triple(all,true,true,true);
        single.verify(1,bdf);
        mirror.verify(2,bdf);
        triple.verify(3,bdf);
        check(rejected([&]{single.verify(2,bdf);}));
        check(rejected([&]{single.verify(1,[&](int){return bdf(1);});}));
        check(rejected([&]{mirror.verify(2,[&](int i){return bdf(1-i);});}));
        check(rejected([&]{triple.verify(3,[&](int i){return bdf(i%2);});}));
        check(rejected([&]{Visibility(first,false,false,false);}));
        check(rejected([&]{Visibility(first,true,true,false);}));
        check(rejected([&]{Visibility(pair,true,true,true);}));
        check(rejected([&]{Visibility("0000:01:00.0,0000:01:00.0",true,true,false);}));
        check(rejected([&]{Visibility("0000:01:00.0 0000:02:00.0",true,true,false);}));
        for(auto invalid:{"","0000:01:00.0,","0000:2g:00.0","0000:01:20.0","0000:01:00.8",pair})
            check(rejected([&]{Visibility(invalid,true,false,false);}));
        const Visibility legacy(nullptr,false,false,false);
        auto unused=[](int)->std::string {throw std::runtime_error("legacy BDF lookup");};
        legacy.verify(2,unused);
        Visibility(nullptr,true,true,true).verify(3,unused);
        check(rejected([&]{legacy.verify(1,bdf);}));
    }
    auto parse=[](const char *wire) {
        std::istringstream in(wire);
        return requests(in,false);
    };
    check(parse("1 1 1 1 -1 1 .95 0 20 7")[0].tokens[0]==7);
    check(parse("1 1 1 1 42 2 .5 0 64 7")[0].top_k==64);
    check(rejected([&]{parse("1 1 1 1 -1 2 .5 0 64 7");}));
    check(rejected([&]{parse("1 2 1 1 -1 1 .95 0 20 7");}));
    check(rejected([&]{parse("1 1 1 1 -1 1 .95 0 20 7 8");}));
    auto chat_request=[](int n,int limit,int gates,bool draft=false,int depth=0) {
        std::ostringstream wire;
        wire<<"1 "<<gates<<" "<<n<<" "<<limit<<" 42 1 .95 "<<depth<<" 64";
        for(int i=0;i<n;++i) wire<<" 1";
        std::istringstream input(wire.str());
        return requests(input,draft,true);
    };
    auto paired_request=[](int n,int gates,bool draft,bool tag=true,bool paired=true) {
        std::ostringstream wire;
        if(tag) wire<<"chat32-v1 ";
        wire<<"1 "<<gates<<" "<<n<<" 65 42 1 .95 "<<(draft?4:0)<<" 64";
        for(int i=0;i<n;++i) wire<<" 1";
        std::istringstream input(wire.str());
        return requests(input,draft,true,paired);
    };
    for(int n:{1,16,17,31,32,33,48,49,63,64,157,2047,2048,2081,4031,4032,4096,8127,16319,16320,32703}) {
        int gates=n/32+(n%32+15)/16+8;
        for(bool draft:{false,true}) {
            check(int(paired_request(n,gates,draft).front().tokens.size())==n);
            check(rejected([&]{paired_request(n,gates-1,draft);}));
            check(rejected([&]{paired_request(n,gates+1,draft);}));
        }
    }
    check(rejected([&]{
        std::istringstream input("chat128-v1 1 1 1 1 42 1 .95 4 64 1");
        requests(input,true,true,true);
    }));
    check(rejected([&]{paired_request(16,9,false,false);}));
    check(rejected([&]{paired_request(16,9,false,true,false);}));
    check(prompt_width(32,false)==16 && prompt_width(32,true)==32 && prompt_width(31,true)==16);
    check(chat_request(1,1,1).front().limit==1);
    check(chat_request(16,8,1).front().limit==8);
    check(chat_request(17,9,3).front().limit==9);
    check(chat_request(2048,65,136).front().tokens.size()==2048);
    check(chat_request(1985,128,140).front().limit==128);
    check(rejected([&]{chat_request(17,9,2);}));
    check(rejected([&]{chat_request(17,9,4);}));
    check(rejected([&]{chat_request(1,1,1,true);}));
    check(rejected([&]{chat_request(1,1,1,false,4);}));
    check(rejected([&]{chat_request(1,1,1,true,6);}));
    check(paired_request(8128,262,true).front().tokens.size()==8128);
    check(rejected([&]{paired_request(32704,1030,true);}));
    for(bool draft:{false,true}) {
        const int depth=draft?4:0;
        check(chat_request(4095,1,256,draft,depth).front().tokens.size()==4095);
        check(chat_request(8191,1,512,draft,depth).front().tokens.size()==8191);
        check(chat_request(8064,128,519,draft,depth).front().limit==128);
        check(chat_request(16383,1,1024,draft,depth).front().tokens.size()==16383);
        check(chat_request(16256,128,1031,draft,depth).front().limit==128);
        check(chat_request(16384,1,1024,draft,depth).front().tokens.size()==16384);
        check(chat_request(16383,2,1024,draft,depth).front().limit==2);
        check(chat_request(16257,128,1032,draft,depth).front().limit==128);
        check(chat_request(32767,1,2048,draft,depth).front().tokens.size()==32767);
        check(chat_request(32640,128,2055,draft,depth).front().limit==128);
        check(rejected([&]{chat_request(32768,1,2048,draft,depth);}));
        check(rejected([&]{chat_request(32767,2,2048,draft,depth);}));
        check(rejected([&]{chat_request(32641,128,2056,draft,depth);}));
        auto prior=chat_request(157,8,10,draft,draft?4:0).front();
        auto next=chat_request(157,64,17,draft,draft?4:0).front();
        next.seed=7;
        for(bool paired:{false,true}) {
            check(reusable_prompt(prior,next,paired)==144);
            for(int i:{0,15,16,20,31,32,143,144,156}) {
                next.tokens[i]=2;
                const int expected=i>=144?144:paired?i/32*32:i/16*16;
                check(reusable_prompt(prior,next,paired)==expected);
                next.tokens[i]=1;
            }
            auto longer=next;
            longer.tokens.resize(160,1);
            check(reusable_prompt(prior,longer,paired)==(paired?128:144));
            check(reusable_prompt(longer,prior,paired)==(paired?128:144));
            longer.tokens.resize(144);
            check(reusable_prompt(prior,longer,paired)==128);
            check(reusable_prompt(longer,prior,paired)==128);
            longer.tokens.resize(16);
            check(reusable_prompt(prior,longer,paired)==0);
            auto edge=chat_request(2048,33,132,draft,draft?4:0).front();
            check(reusable_prompt(edge,edge,paired)==(paired?2016:2032));
            edge.limit=128;
            check(reusable_prompt(edge,edge,paired)==(paired?2016:2032));
            check(reusable_prompt(prior,edge,paired)==(paired?128:144));
            for(int cap:{8192,16384,32768}) {
                auto long_chat=chat_request(cap-128,128,cap/16+7,draft,depth).front();
                auto extended=long_chat;
                extended.tokens.resize(cap-64,1);
                extended.limit=64;
                const int keep=cap-128-(paired?32:16);
                check(reusable_prompt(long_chat,extended,paired)==keep);
                check(reusable_prompt(extended,long_chat,paired)==0);
                extended.tokens[cap-161]=2;
                check(reusable_prompt(long_chat,extended,paired)==0);
                // Even if every speculative slot was written, the preceding window survives.
                for(int i=0;i<cap-1;++i) cache[cache_slot(i,true)]=i;
                for(int i=keep-window;i<keep;++i) check(cache[cache_slot(i,true)]==i);
            }
        }
    }
    auto spec=chat_request(2048,65,136,true,4).front();
    for(int limit=2;limit<=128;++limit) {
        spec.limit=limit;
        for(int emitted=1;emitted<limit;++emitted) {
            int n=round_width(spec,emitted,true);
            check(n>=1 && n<=5 && emitted+n<=limit && (emitted+n-1)/8==emitted/8);
            check(n==5 || emitted+n==limit || (emitted+n)%8==0);
            check(round_width(spec,emitted,false)==std::min(5,limit-emitted));
        }
    }
    check(rejected([&]{chat_request(1,129,17);}));
    check(chat_request(2049,1,129).front().tokens.size()==2049);
    check(rejected([&]{
        std::istringstream input("2 2 1 1 -1 1 .95 0 20 7 1 1 -1 1 .95 0 20 7");
        requests(input,false,true);
    }));
    check(rejected([&]{parse("1 1 1 10 -1 1 .95 0 20 7");}));
    auto draft_request=[](int n,int depth) {
        std::ostringstream wire;
        wire<<"1 4 "<<n<<" 9 42 1 .95 "<<depth<<" 64";
        for(int i=0;i<n;++i) wire<<" 1";
        std::istringstream input(wire.str());
        return requests(input,true);
    };
    for(int depth:{0,4,6}) {
        check(draft_request(56,depth)[0].tokens.size()==56);
        check(rejected([&]{draft_request(57,depth);}));
    }
    Prefix prefill;
    check(rejected([&]{prefill.begin(32,draft_capacity);}));
    for(int i=0;i<target_capacity/32;++i) {
        prefill.begin(32,target_capacity);
        prefill.commit(32);
    }
    check(rejected([&]{prefill.begin(32,target_capacity);}));
    check(prefill.size()==target_capacity && rejected([&]{prefill.begin(1,target_capacity);}));
    check(rejected([&]{prefix.commit(0);}));
    check(rejected([&]{prefix.begin(17,32);}));
    check(rejected([&]{prefix.rewind(1);}));
    prefix.begin(2,2);
    check(rejected([&]{prefix.rewind(0);}));
    check(rejected([&]{prefix.begin(1,2);}));
    check(rejected([&]{prefix.commit(3);}));
    prefix.commit(2);
    check(rejected([&]{prefix.begin(1,2);}));

    check(rejected([&]{prefix.rewind(-1);}));
    prefix.rewind(1);
    check(prefix.size()==1);
    prefix.begin(1,2);
    prefix.commit(1);
    check(prefix.size()==2);

    check(expand(0xbf80u)==-1.f && round_bf(1.f)==0x3f80);
    check(round_bf(0x1.01p0f)==0x3f80 && round_bf(0x1.03p0f)==0x3f82);
    std::vector<uint16_t> weights(bf_codes+1);
    std::iota(weights.begin(),weights.end(),0);
    check(rejected([&]{pack_bf(weights);}));
    weights.back()=weights[1];
    auto codes=pack_bf(weights);
    for(unsigned i=0;i<weights.size();++i) check(read_bf(codes.data(),i)==weights[i]);
    Row inputs(2*hidden),base(4*hidden),mix(2*coefficients);
    inputs[16]=3;
    inputs[hidden+16]=5;
    base[2*hidden+16]=2;
    base[3*hidden+16]=1;
    mix[2*groups+1]=4;
    mix[coefficients+3*groups+1]=-2;
    check(convolve(inputs.data(),base.data(),mix.data(),0,16,1)==18);
    check(convolve(inputs.data(),base.data(),mix.data(),1,16,1)==7);
}
