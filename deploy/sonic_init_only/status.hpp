#pragma once
#include <unitree/idl/hg/LowState_.hpp>
#include <unitree/idl/hg/LowCmd_.hpp>
#include <unitree/robot/b2/motion_switcher/motion_switcher_client.hpp>
#include <unitree/robot/channel/channel_factory.hpp>
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <cstdio>
#include <iostream>
#include <memory>
#include <mutex>
#include <thread>
#include <net/if.h>
#include "init_only.hpp"

namespace stand {
using State = unitree_hg::msg::dds_::LowState_;
using Command = unitree_hg::msg::dds_::LowCmd_;
using Clock = std::chrono::steady_clock;
using namespace std::chrono_literals;
constexpr int N = 29;
constexpr const char* net = "eno1";
constexpr const char* state_topic = "rt/lowstate";
constexpr const char* cmd_topic = "rt/lowcmd";

// SDK wire checksum, HG LowState/LowCmd, excluding the final uint32_t.
template<class T> uint32_t checksum(const T& packet) {
    static_assert(sizeof(T)%4==0);
    uint32_t crc = 0xffffffffu;
    for (size_t i=0; i<sizeof(T)-4; i+=4) {
        uint32_t v;
        std::memcpy(&v, reinterpret_cast<const unsigned char*>(&packet)+i, 4);
        crc ^= v;
        for (int j=0; j<32; ++j)
            crc = (crc<<1) ^ ((crc>>31) ? 0x04c11db7u : 0u);
    }
    return crc;
}

struct Snapshot {
    State state{};
    Clock::time_point stamp{};
    uint64_t count=0, bad_crc=0, backwards=0, repeated=0, faults=0;
    double max_gap_ms=0;
    Clock::time_point still_since{};
    const char* invalid=nullptr;
    const char* moving=nullptr;
};

inline init_only::Joints positions(const State& state) {
    init_only::Joints out;
    for (int j=0;j<N;++j) out[j]=state.motor_state()[j].q();
    return out;
}

inline int enabled_count(const State& state) {
    int count=0;
    for (int j=0;j<N;++j) count+=state.motor_state()[j].mode()==1;
    return count;
}
inline const char* validate(const State& state,bool before) {
    if (state.mode_machine()!=5 || state.mode_pr()!=0) return "机型或关节模式不匹配";
    const auto& quat=state.imu_state().quaternion();
    double norm=0;
    for (float x:quat) norm+=x*x;
    if (!std::isfinite(norm) || std::abs(norm-1.)>.05) return "姿态数据无效";
    if (1.-2.*(quat[1]*quat[1]+quat[2]*quat[2])/norm < std::cos(.26))
        return "机身倾斜超过测试范围";
    for (float x:state.imu_state().gyroscope())
        if (!std::isfinite(x) || std::abs(x)>(before ? .25f : 2.f)) return "机身角速度异常";
    init_only::Joints dq;
    for (int j=0;j<N;++j) {
        const auto& m=state.motor_state()[j];
        if (m.motorstate()) return "电机报告故障码";
        if (!std::isfinite(m.tau_est())) return "电机力矩反馈无效";
        if (m.mode()>1) return "未知电机模式";
        for (int t:m.temperature()) if (t>=65 || t<0) return "电机温度超出测试范围";
        dq[j]=m.dq();
    }
    if (before && enabled_count(state)!=0 && enabled_count(state)!=N) return "接管前电机使能状态不一致";
    return init_only::check_joints(positions(state),dq,before);
}

struct Stream {
    std::mutex mutex;
    Snapshot sample;
    std::atomic<bool> conflict{false};
    std::array<uint32_t, 128> recent{};
    unsigned written=0;
    std::array<bool,N> seen_enabled{};
    Clock::time_point last_foreign{};
    bool acknowledge_previous_owner() {
        std::lock_guard<std::mutex> lock(mutex);
        if (written || Clock::now()-last_foreign<2s) return false;
        conflict=false;
        return true;
    }

    void observe(const State& input) {
        auto t=Clock::now();
        bool valid=checksum(input)==input.crc();
        std::lock_guard<std::mutex> lock(mutex);
        if (!valid) { ++sample.bad_crc; return; }
        if (sample.count) {
            const auto step=uint32_t(input.tick()-sample.state.tick());
            if (!step) { ++sample.repeated; return; }
            if (step>0x7fffffffu) { ++sample.backwards; return; }
            sample.max_gap_ms=std::max(sample.max_gap_ms,
                std::chrono::duration<double,std::milli>(t-sample.stamp).count());
        }
        sample.state=input;
        sample.stamp=t;
        ++sample.count;
        if (auto reason=validate(input,false)) {
            ++sample.faults;
            if (!sample.invalid) sample.invalid=reason;
        }
        // Only latch loss of enable after our first outgoing command.
        if (written) {
            for (int j=0;j<N;++j) {
                if (input.motor_state()[j].mode()==1) seen_enabled[j]=true;
                else if (seen_enabled[j]) {
                    ++sample.faults;
                    if (!sample.invalid) sample.invalid="接管后电机失去使能";
                    break;
                }
            }
        }
        sample.moving=validate(input,true);
        if (sample.moving || sample.count==1) sample.still_since=t;
    }
    Snapshot get() {
        std::lock_guard<std::mutex> lock(mutex);
        return sample;
    }
    void remember(uint32_t crc) {
        std::lock_guard<std::mutex> lock(mutex);
        if (!written) for (int j=0;j<N;++j)
            seen_enabled[j]=sample.state.motor_state()[j].mode()==1;
        recent[written++ % recent.size()]=crc;
    }
    void detect(const Command& other) {
        std::lock_guard<std::mutex> lock(mutex);
        for (unsigned i=0; i<std::min<unsigned>(written,recent.size()); ++i)
            if (other.crc()==recent[i]) return;
        last_foreign=Clock::now();
        conflict=true;
    }
};

// Keep both the SDK listener and the reader alive until CycloneDDS has
// drained its callbacks on the owning thread. Dropping the last shared
// reference in a callback can deadlock EntityDelegate::prevent_callbacks.
template<class Message> class InputChannel {
    unitree::robot::ChannelPtr<Message> channel;
public:
    template<class Handler> InputChannel(const char* name, Handler handler)
        : channel(unitree::robot::ChannelFactory::Instance()->
              CreateRecvChannel<Message>(name,handler,0)) {}
    InputChannel(const InputChannel&)=delete;
    InputChannel& operator=(const InputChannel&)=delete;
    void close() {
        if (!channel) return;
        auto reader=channel->GetReader()->GetNative();
        reader.close();
        channel.reset();
    }
    ~InputChannel() noexcept {
        try { close(); }
        catch (...) { std::fputs("DDS reader shutdown failed\n",stderr); }
    }
};
struct Inputs {
    std::shared_ptr<Stream> stream=std::make_shared<Stream>();
    unitree::robot::b2::MotionSwitcherClient service;
    InputChannel<State> states;
    InputChannel<Command> monitor;
    void close() {
        states.close();
        monitor.close();
    }
    Inputs():
        states(state_topic,[s=stream](const void* v){s->observe(*static_cast<const State*>(v));}),
        monitor(cmd_topic,[s=stream](const void* v){s->detect(*static_cast<const Command*>(v));}) {
        service.SetTimeout(2.f);
        service.Init();
    }
    bool mode_free() {
        std::string form, name;
        const int rc=service.CheckMode(form,name);
        std::cout << "CheckMode rc=" << rc << " form=[" << form << "] mode=[" << name << "]" << std::endl;
        return rc==0 && name.empty();
    }
};
inline void connect() {
    if (!if_nametoindex(net)) throw std::runtime_error("eno1 unavailable");
    unitree::robot::ChannelFactory::Instance()->Init(0,net);
}
}
