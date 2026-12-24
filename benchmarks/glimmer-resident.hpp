#pragma once
#include "models/glimmer/request.hpp"
#include "core/frames.hpp"
#include <chrono>
#include <cstdio>
#include <filesystem>
#include "hip/runtime.hpp"
#include <poll.h>
#include <sys/stat.h>
#include <unistd.h>

namespace resident {
using namespace engine::glimmer;
namespace fs=std::filesystem;
using Clock=std::chrono::steady_clock;
using namespace std::chrono_literals;
using engine::frames::present;
using engine::frames::regular;
using engine::frames::publish;
using engine::frames::quiet;
using engine::frames::bind_parent;

inline void flush() {
    require(!std::fflush(stdout) && !std::ferror(stdout),"output");
}

inline bool next_request(bool service) {
    auto end=Clock::now()+(service?120s:15s);
    pollfd in{STDIN_FILENO,POLLIN,0};
    bool closing=false;
    do {
        require(!present("hold"),"hold");
        int n=poll(&in,1,100);
        require(n>=0,"control poll");
        if(service && Clock::now()>=end) break;
        if(n) {
            char c;
            const auto bytes=read(STDIN_FILENO,&c,1);
            require(regular("go"),"session admission");
            require(!present("hold"),"hold");
            if(closing) {
                require(bytes==0,"trailing command");
                return false;
            }
            require(bytes==1 && (c=='R' || c=='Q'),"control command");
            if(c=='R') return true;
            if(service) end=Clock::now()+15s;
            closing=true;
        }
    } while(Clock::now()<end);
    throw std::runtime_error("idle timeout");
}

inline void start(bool service) {
    bind_parent();
    alarm(service?600:135);
    struct stat status{};
    require(fstat(STDIN_FILENO,&status)==0 && S_ISFIFO(status.st_mode),"control pipe");
    for(auto key:{"ready","go","closed","hold","requests.txt"})
        require(!present(key),"stale session");
    for(const auto &entry:fs::directory_iterator(".")) {
        const auto name=entry.path().filename().string();
        require(name=="0" || name.find_first_not_of("0123456789")!=std::string::npos,"stale request");
    }
    for(int k=0;k<chat_gates;++k)
        require(!present("permit"+std::to_string(k)) && !present("done"+std::to_string(k)),"stale marker");
    quiet();
}

#ifdef ENGINE_GLIMMER_LONG
inline void start_production() {engine::frames::start_production("layout.txt");}
using engine::frames::admit_production;
#endif

inline void synchronize() {
    engine::hip::check(hipDeviceSynchronize());
    engine::hip::check(engine::hip::cleanup_status);
}

class Exchange {
    const fs::path path;
    const int poll_ms;
    int next=0;
    void check_staging() const {
        require(fs::is_directory(fs::symlink_status(path)) && regular(path/"requests.txt"),"request");
        for(const auto &entry:fs::directory_iterator(path))
            require(entry.path().filename()=="requests.txt","stale request marker");
    }
public:
    Exchange(int seq,bool service):path(std::to_string(seq)),poll_ms(service?1:50) {}

    Request read_request(bool draft,bool paired_prompt) {
        quiet();
        check_staging();
#ifdef ENGINE_GLIMMER_LONG
        require(fs::file_size(path/"requests.txt")<=2*1024*1024,"oversized Glimmer request");
#endif
        std::ifstream input(path/"requests.txt");
        auto batch=requests(input,draft,true,paired_prompt);
        return std::move(batch.front());
    }
    void ready() const {
        check_staging();
        quiet();
        publish(path/"ready");
    }
    void done() const {
        synchronize();
        flush();
        quiet();
        require(regular("go") && regular(path/"go"),"release");
        require(!present(path/("permit"+std::to_string(next))),"premature release");
        publish(path/("done"+std::to_string(next-1)));
    }
    void next_release() {
        if(next) done();
        const int k=next++;
        const auto end=Clock::now()+15s;
        auto permit=path/("permit"+std::to_string(k));
        while(!present(permit) && Clock::now()<end) quiet(poll_ms);
        quiet();
        require(Clock::now()<end && regular("go") && regular(path/"go") && regular(permit),"release");
        require(!present(path/("done"+std::to_string(k))) &&
                !present(path/("permit"+std::to_string(next))),"premature release");
    }
};
}
