// Live state reception only. No command publisher, no mode changes.
#include "status.hpp"
using namespace stand;
int main() try {
    connect();
    uint64_t frames=0;
    for (int i=0;i<200;++i) {
        auto s=std::make_shared<Stream>();
        {
            InputChannel<State> rx(state_topic,[s](const void* data){
                s->observe(*static_cast<const State*>(data));
            });
            auto deadline=Clock::now()+2s;
            while (s->get().count<12 && Clock::now()<deadline)
                std::this_thread::sleep_for(1ms);
            if (s->get().count<12) return 2;
            std::this_thread::sleep_for(std::chrono::microseconds((i*137)%1000));
            if (i%2==0) { rx.close(); rx.close(); }
        }
        auto last=s->get();
        std::this_thread::sleep_for(3ms);
        if (s->get().count!=last.count || last.bad_crc || s.use_count()!=1) return 3;
        frames+=last.count;
    }
    std::cout<<"PASS 200 shutdowns, frames="<<frames<<std::endl;
    return 0;
} catch (...) {return 4;}
