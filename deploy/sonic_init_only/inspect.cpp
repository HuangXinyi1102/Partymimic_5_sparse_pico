// No motor publisher in this executable.
#include "control.hpp"
using namespace stand;
int main() try {
    connect();
    Inputs link;
    std::this_thread::sleep_for(2s);
    const bool free=link.mode_free();
    auto s=link.stream->get();
    const bool other=link.stream->conflict;
    auto why=check(s,other,free,true,Clock::now());
    auto telemetry=check(s,false,true,true,Clock::now());
    link.close();
    std::cout<<"READ ONLY: count="<<s.count<<" crc_errors="<<s.bad_crc<<" backwards="<<s.backwards
             <<" duplicate="<<s.repeated<<" faults="<<s.faults<<" max_gap_ms="<<s.max_gap_ms
             <<" enabled="<<enabled_count(s.state)<<"/29"<<" other_lowcmd="<<other<<" mode_pr="<<int(s.state.mode_pr())
             <<" mode_machine="<<int(s.state.mode_machine())<<" tick="<<s.state.tick()<<std::endl;
    if (telemetry) std::cout<<"状态检查未通过  "<<telemetry<<std::endl;
    if (other) std::cout<<"检测到其他关节指令，禁止启动。"<<std::endl;
    if (why) { std::cout<<"BLOCKED  "<<why<<"。未发送电机指令。"<<std::endl; return 3; }
    std::cout<<"CHECK_OK  只读检查通过。仍需现场核实吊挂、净空、急停和控制权。"<<std::endl;
    return 0;
} catch (...) { std::cerr<<"BLOCKED  无法完成只读检查。"<<std::endl; return 1; }
