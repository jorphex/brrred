#pragma once
#include "target.hpp"
#include <string_view>

namespace engine::glimmer {
class Visibility {
    int count;
    std::vector<std::string> expected;
public:
    Visibility(const char *selection,bool service,bool mirror,bool triple) : count(triple?3:2) {
        // Legacy profiles expose two cards even for a single-card worker.
        if(!selection) return;
        require(service,"Glimmer BDF selection requires guarded serving");
        if(!mirror) count=1;
        const std::string_view list(selection);
        require(list.size()==size_t(13*count-1),"Glimmer BDF count");
        for(int i=0;i<count;++i) {
            const auto id=list.substr(13*i,12);
            require((i==0 || list[13*i-1]==',') && id[4]==':' && id[7]==':' && id[10]=='.' &&
                    id[8]<='1' && id[11]<='7',"Glimmer PCI BDF");
            for(int pos:{0,1,2,3,5,6,8,9,11})
                require(std::string_view("0123456789abcdef").find(id[pos])!=std::string_view::npos,"Glimmer PCI BDF");
            require(std::find(expected.begin(),expected.end(),id)==expected.end(),"duplicate Glimmer BDF");
            expected.emplace_back(id);
        }
    }

    template<class Lookup> void verify(int visible,Lookup bdf) const {
        require(visible==count,"visibility");
        for(size_t i=0;i<expected.size();++i)
            require(bdf(i)==expected[i],"Glimmer HIP ordinal mismatch");
    }
};
}
