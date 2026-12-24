#pragma once
#include "request.hpp"
#include <cmath>
#include <numeric>
#include <random>
#include <stdexcept>
#include <type_traits>

namespace engine::swift {

struct Sampler {
    Sampling settings;
    std::vector<int> recent;

    void accept(int id) {
        if (!settings.presence) return;
        if (recent.size()==64) recent.erase(recent.begin());
        recent.push_back(id);
    }
};

template<class Candidates>
inline int sample_prefix(const Candidates &top, int count, std::mt19937 &rng, Sampling settings) {
    constexpr int capacity=std::extent_v<decltype(top.ids)>;
    static_assert(capacity>0 && capacity==std::extent_v<decltype(top.logits)>);
    if (count<1 || count>capacity) throw std::invalid_argument("invalid sampling count");
    float p[capacity], sum=0;
    for (int i=0; i<count; ++i) {
        p[i]=std::exp(top.logits[i]-top.logits[0]);
        sum+=p[i];
    }
    float mass=0;
    int n=0;
    // llama.cpp truncates before temperature and skips truncation at p=1.
    while (n<count && (settings.top_p==1 || mass<settings.top_p)) mass+=p[n++]/sum;
    double total=0;
    const float peak=top.logits[0]/settings.temperature;
    for (int i=0; i<n; ++i) {
        if (settings.temperature!=1) p[i]=std::exp(top.logits[i]/settings.temperature-peak);
        total+=p[i];
    }
    if (!std::isfinite(total)) throw std::runtime_error("Swift invalid sampling mass");
    // The stock sampler advances once even if the nucleus contains just one id.
    const double draw=std::uniform_real_distribution<double>()(rng)*total;
    double cumulative=0;
    for (int i=0; i<n; ++i) {
        cumulative+=p[i];
        if (cumulative>=draw) return top.ids[i];
    }
    throw std::logic_error("Swift sampling mass");
}

template<class Candidates>
inline int sample_top(const Candidates &top, std::mt19937 &rng, Sampling settings={}) {
    return sample_prefix(top, std::extent_v<decltype(top.ids)>, rng, settings);
}

inline int sample(const std::vector<float> &scores, std::mt19937 *rng, const Sampler &sampler={}) {
    if (scores.size()!=vocab || !std::all_of(scores.begin(), scores.end(), [](float v){return std::isfinite(v);}))
        throw std::runtime_error("Swift invalid logits");
    if (!rng) return int(std::max_element(scores.begin(),scores.end())-scores.begin());
    std::vector<float> adjusted;
    if (!sampler.recent.empty()) {
        adjusted=scores;
        // Presence is charged once even when an ID occurs multiple times.
        for (int id:sampler.recent) adjusted[id]=scores[id]-sampler.settings.presence;
    }
    const auto &logits=adjusted.empty()?scores:adjusted;
    std::vector<int> ids(vocab);
    std::iota(ids.begin(), ids.end(), 0);
    // Match the pinned llama.cpp heap size and input order, including ties.
    std::partial_sort(ids.begin(), ids.begin()+top_k, ids.end(),
                      [&](int a,int b){return logits[a]>logits[b];});
    Shortlist top;
    for (int i=0; i<top_k; ++i) {
        top.ids[i]=ids[i];
        top.logits[i]=logits[ids[i]];
    }
    return sample_top(top, *rng, sampler.settings);
}
} // namespace engine::swift
