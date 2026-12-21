#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <vector>
#include "policy_parameters.hpp"

// No network, policy, hand or other command source in this controller.
// SONIC InitControl: 150 position targets, re-evaluated from measured q.
namespace init_only {
constexpr int joints=29;
constexpr int ticks=150;
using Joints = std::array<float,joints>;
struct Setpoint { Joints q{},kp{},kd{}; };
inline Setpoint damping() {
    Setpoint out;
    out.kd.fill(8.f);
    return out;
}
inline Setpoint ramp(const Joints& q, int tick) {
    if (tick < 0 || tick >= ticks) return damping();
    Setpoint out;
    out.kp=kps;
    out.kd=kds;
    const double ratio=static_cast<double>(tick+1)/ticks;
    for (int j=0;j<joints;++j)
        out.q[j]=static_cast<float>(q[j]*(1.-ratio)+default_angles[j]*ratio);
    return out;
}
// Joint bounds from the tested G1 29-DOF model, in hardware order (radians).
constexpr Joints lo={-2.5307f,-.5236f,-2.7576f,-.087267f,-.87267f,-.2618f,
    -2.5307f,-2.9671f,-2.7576f,-.087267f,-.87267f,-.2618f,-2.618f,-.52f,-.52f,
    -3.0892f,-1.5882f,-2.618f,-1.0472f,-1.97222f,-1.61443f,-1.61443f,
    -3.0892f,-2.2515f,-2.618f,-1.0472f,-1.97222f,-1.61443f,-1.61443f};
constexpr Joints hi={2.8798f,2.9671f,2.7576f,2.8798f,.5236f,.2618f,
    2.8798f,.5236f,2.7576f,2.8798f,.5236f,.2618f,2.618f,.52f,.52f,
    2.6704f,2.2515f,2.618f,2.0944f,1.97222f,1.61443f,1.61443f,
    2.6704f,1.5882f,2.618f,2.0944f,1.97222f,1.61443f,1.61443f};
inline const char* check_joints(const Joints& q,const Joints& dq,bool before) {
    for (int j=0;j<joints;++j) {
        if (!std::isfinite(q[j]) || !std::isfinite(dq[j]) ||
            q[j] < lo[j]+.01f || q[j] > hi[j]-.01f) return "关节角度无效或过于接近限位";
        if (std::abs(dq[j]) > (before ? .35f : 4.f)) return "关节速度过高";
        if (before && std::abs(q[j]-default_angles[j]) > ((j==18 || j==25) ? 1.05 : .55))
            return "起始姿势偏离本次吊挂测试范围";
    }
    return nullptr;
}
inline bool tracking(const Joints& q,const Setpoint& command) {
    for (int j=0;j<joints;++j) {
        if (!std::isfinite(command.q[j]) || !std::isfinite(q[j]) ||
            command.q[j] < lo[j]+.01f || command.q[j] > hi[j]-.01f ||
            std::abs(command.q[j]-q[j]) > .25f) return false;
    }
    return true;
}
}
