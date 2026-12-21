#pragma once
#include "status.hpp"

namespace stand {
static_assert(N==init_only::joints);
inline const char* check(const Snapshot& s, bool other, bool free, bool before, Clock::time_point now, bool enabling=false) {
    if (!free) return "控制模式未空闲，或未能确认控制权";
    if (other) return "检测到其他关节指令";
    if (s.count<500) return "有效状态帧不足";
    if (s.bad_crc || s.backwards) return "状态校验错误或时间倒退";
    if (s.faults) return s.invalid ? s.invalid : "状态故障";
    if (now<s.stamp || now-s.stamp>20ms || s.max_gap_ms>20.) return "状态超时或中断";
    if (auto why=validate(s.state,before)) return why;
    if (!before && !enabling && enabled_count(s.state)!=N) return "接管后未确认全部电机使能";
    if (before && (s.moving || s.stamp-s.still_since<500ms)) return "起始姿势未稳定满 0.5 秒";
    return nullptr;
}

// Construct in place so the checksum also covers initialized SDK padding.
inline void pack(Command& out, const init_only::Setpoint& ref) {
    out.mode_pr()=0;
    out.mode_machine()=5;
    for (int j=0;j<N;++j) {
        auto& m=out.motor_cmd()[j];
        m.mode()=1;
        m.q()=ref.q[j];
        m.kp()=ref.kp[j];
        m.kd()=ref.kd[j];
        m.tau()=0;
        m.dq()=0;
    }
    out.crc()=checksum(out);
}

struct Result {
    const char* issue=nullptr;
    uint64_t held=0;
    int targets=0, active=0, damped=0;
    float max_error=0, end_error=0;
};

// The same control loop is tested with a virtual clock and an in-memory sink.
// Never send a cleanup packet on preflight failure or after losing valid state.
template<class IO> Result run(IO& io) {
    Result ret;
    init_only::Setpoint ref{};
    Command packet{};
    const auto start=io.now();
    int last=-1;
    bool enabling=false;
    try {
        for (int k=0;k<1500;++k) {
            const auto scheduled=start+k*2ms;
            io.until(scheduled);
            const auto s=io.read();
            const auto now=io.now();
            if (io.cancelled()) { ret.issue="操作员取消或终端断开"; break; }
            // SONIC sends mode=1 with its first target. Require feedback before target 2.
            if (!ret.active) enabling=enabled_count(s.state)==0;
            if (enabled_count(s.state)==N) enabling=false;
            if ((ret.issue=check(s,io.other(),true,!ret.active,now,enabling && now<start+20ms))) break;
            if (now<scheduled || now-scheduled>4ms || now>=start+3s) {
                ret.issue="发送循环超时"; break;
            }
            // Skip missed repetitions, never replay a backlog of position targets.
            k=int((now-start)/2ms);
            const int tick=k/10;
            const auto q=positions(s.state);
            if (tick!=last) {
                if (tick!=last+1) { ret.issue="初始化目标丢帧"; break; }
                ref=init_only::ramp(q,tick);
                pack(packet,ref);
                last=tick;
                ++ret.targets;
                if (!io.record(std::chrono::duration<double>(now-start).count(),false,ref.q,q)) {
                    ret.issue="角度记录失败"; break;
                }
            }
            if (!init_only::tracking(q,ref)) { ret.issue="关节跟踪偏差超限"; break; }
            for (int j=0;j<N;++j) ret.max_error=std::max(ret.max_error,std::abs(q[j]-ref.q[j]));
            if (io.other() || io.cancelled() || io.now()-now>2ms || !io.send(packet)) {
                ret.issue="指令发送取消、超时或失败"; break;
            }
            ++ret.active;
        }
        if (!ret.issue) {
            io.until(start+3s);
            const auto s=io.read();
            ret.issue=check(s,io.other(),true,false,io.now());
            if (!ret.issue) {
                auto q=positions(s.state);
                for (int j=0;j<N;++j)
                    ret.end_error=std::max(ret.end_error,std::abs(q[j]-ref.q[j]));
                if (io.cancelled() || ret.targets!=150 || !init_only::tracking(q,ref) ||
                    io.now()>start+3s+4ms) ret.issue="初始化结束检查未通过";
            }
        }
        // SONIC WAIT_FOR_CONTROL: the low-level writer keeps the final command
        // unchanged. No policy transition in this initialization-only program.
        const auto hold=start+3s;
        auto next_record=hold;
        for (auto due=hold; !ret.issue; due+=2ms) {
            io.until(due);
            const auto s=io.read();
            const auto now=io.now();
            if ((ret.issue=check(s,io.other(),true,false,now))) break;
            if (now<due || now-due>4ms) {ret.issue="保持发送超时"; break;}
            const auto q=positions(s.state);
            if (!init_only::tracking(q,ref)) {ret.issue="保持时跟踪偏差超限"; break;}
            if (now>=next_record) {
                if (!io.record(std::chrono::duration<double>(now-start).count(),true,ref.q,q)) {
                    ret.issue="角度记录失败"; break;
                }
                next_record+=20ms;
            }
            if (io.stop_hold()) break;
            if (io.cancelled() || io.other() || io.now()-now>2ms || !io.send(packet)) {
                ret.issue="保持中止或发送失败"; break;
            }
            ++ret.held;
            due=hold+((now-hold)/2ms)*2ms;
        }
    } catch (...) { ret.issue="初始化异常"; }

    if (!ret.active) return ret;
    try {
        pack(packet,init_only::damping());
        const auto begin=io.now();
        for (int k=0;k<500;++k) {
            io.until(begin+k*2ms);
            const auto s=io.read();
            const auto now=io.now();
            auto why=check(s,io.other(),true,false,now);
            if (why || now>=begin+1s || now-(begin+k*2ms)>4ms ||
                io.other() || !io.send(packet)) {
                if (!ret.issue) ret.issue=why ? why : "阻尼发送未完成";
                break;
            }
            k=int((now-begin)/2ms);
            ++ret.damped;
        }
    } catch (...) { if (!ret.issue) ret.issue="阻尼阶段异常"; }
    return ret;
}
}
