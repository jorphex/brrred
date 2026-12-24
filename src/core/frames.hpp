#pragma once
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <fcntl.h>
#include <filesystem>
#include <poll.h>
#include <signal.h>
#include <stdexcept>
#include <string>
#include <string_view>
#include <sys/prctl.h>
#include <sys/socket.h>
#include <unistd.h>
#include <type_traits>

namespace engine::frames {
inline void require(bool pass,const char *message) {
    if(!pass) throw std::runtime_error(message);
}

namespace fs=std::filesystem;
inline bool present(const fs::path &p) {return fs::exists(fs::symlink_status(p));}
inline bool regular(const fs::path &p) {return fs::is_regular_file(fs::symlink_status(p));}

inline void publish(const fs::path &p) {
    require(!present("hold"),"hold");
    int fd=open(p.c_str(),O_CREAT|O_EXCL|O_WRONLY|O_CLOEXEC,0600);
    require(fd>=0 && close(fd)==0,"marker");
}

inline void quiet(int milliseconds=0) {
    pollfd in{STDIN_FILENO,POLLIN,0};
    require(!present("hold"),"hold");
    require(poll(&in,1,milliseconds)==0,"supervisor lost or early command");
}

inline void bind_parent() {
    const auto parent=getppid();
    require(parent>1 && prctl(PR_SET_PDEATHSIG,SIGKILL)==0 && getppid()==parent,"supervisor");
}

inline void start_production(const char *layout) {
    bind_parent();
    int type;
    socklen_t size=sizeof(type);
    sockaddr_storage peer{};
    socklen_t length=sizeof(peer);
    require(getsockopt(STDIN_FILENO,SOL_SOCKET,SO_TYPE,&type,&size)==0 && type==SOCK_STREAM &&
            getpeername(STDIN_FILENO,reinterpret_cast<sockaddr *>(&peer),&length)==0 &&
            peer.ss_family==AF_UNIX,"production socket");
    for(const auto &entry:fs::directory_iterator(".")) {
        const auto name=entry.path().filename();
        require((name==layout || name=="draft.txt") && regular(name),"stale production session");
    }
    quiet();
}

inline void admit_production() {
    using Clock=std::chrono::steady_clock;
    const auto end=Clock::now()+std::chrono::seconds(15);
    while(!present("go")) {
        pollfd in{STDIN_FILENO,POLLIN,0};
        const int n=poll(&in,1,10);
        require(n>=0 && (!n || present("go")) && !present("hold") && Clock::now()<end,
                "production admission");
    }
}

// A single deadline covers the length and body, including short transfers.
struct Transfer {
    int fd;
    using Clock=std::chrono::steady_clock;
    Clock::time_point deadline=Clock::now()+std::chrono::seconds(15);

    template<class Byte> void exact(Byte *data,size_t size) const {
        constexpr bool writing=std::is_const_v<Byte>;
        pollfd socket{fd,writing?POLLOUT:POLLIN,0};
        while(size) {
            const auto wait=std::chrono::ceil<std::chrono::milliseconds>(deadline-Clock::now());
            require(wait.count()>0,"production frame timeout");
            const int ready=poll(&socket,1,wait.count());
            if(ready<0 && errno==EINTR) continue;
            require(ready!=0,"production frame timeout");
            require(ready>0 && (socket.revents & socket.events),"production socket closed");
            ssize_t n;
            if constexpr(writing) n=send(fd,data,size,MSG_DONTWAIT|MSG_NOSIGNAL);
            else n=recv(fd,data,size,MSG_DONTWAIT);
            if(n<0 && (errno==EINTR || errno==EAGAIN || errno==EWOULDBLOCK)) continue;
            require(n>0,"production frame transfer");
            data+=n;
            size-=n;
        }
        require(Clock::now()<deadline,"production frame timeout");
    }
};

inline std::string recv_frame(int fd,size_t max_size) {
    Transfer reader{fd};
    uint32_t size;
    reader.exact(reinterpret_cast<char *>(&size),sizeof(size));
    require(size && size<=max_size,"production frame size");
    std::string body(size,'\0');
    reader.exact(body.data(),size);
    return body;
}

inline void send_frame(int fd,std::string_view body,size_t max_size) {
    require(!body.empty() && body.size()<=max_size,"production frame size");
    Transfer writer{fd};
    const uint32_t size=body.size();
    writer.exact(reinterpret_cast<const char *>(&size),sizeof(size));
    writer.exact(body.data(),size);
}
}
