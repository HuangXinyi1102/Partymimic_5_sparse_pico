// Read-only G1 DDS diagnostics. No command publisher or control-mode changes.
#include <unitree/idl/hg/LowState_.hpp>
#include <unitree/robot/channel/channel_subscriber.hpp>
#include <net/if.h>
#include <chrono>
#include <cmath>
#include <iostream>
#include <mutex>
#include <string>
#include <thread>

using State = unitree_hg::msg::dds_::LowState_;
using Clock = std::chrono::steady_clock;

int main(int argc, char** argv) {
    bool stream = argc == 3 && std::string(argv[2]) == "--stream";
    if ((!stream && argc != 2) || !if_nametoindex(argv[1])) {
        std::cerr << "Usage: g1_read_state <network-interface>\n";
        return 2;
    }
    std::mutex mutex;
    State latest;
    Clock::time_point first, last;
    double max_gap = 0;
    int count = 0, invalid = 0;
    unitree::robot::ChannelFactory::Instance()->Init(0, argv[1]);
    unitree::robot::ChannelSubscriber<State> sub("rt/lowstate");
    sub.InitChannel([&](const void* message) {
        std::lock_guard<std::mutex> lock(mutex);
        latest = *static_cast<const State*>(message);
        auto now = Clock::now();
        if (count == 0) first = now;
        else max_gap = std::max(max_gap, std::chrono::duration<double>(now - last).count());
        last = now;
        ++count;
        double norm = 0;
        for (float q : latest.imu_state().quaternion()) norm += q * q;
        bool valid = std::isfinite(norm) && std::abs(norm - 1) < 0.05;
        for (float v : latest.imu_state().gyroscope()) valid &= std::isfinite(v);
        for (int i = 0; i < 29; ++i) {
            const auto& motor = latest.motor_state()[i];
            valid &= std::isfinite(motor.q()) && std::isfinite(motor.dq());
        }
        if (!valid) ++invalid;
    });
    if (stream) {
        for (int k = 0; k < 60000; ++k) {
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
            std::lock_guard<std::mutex> lock(mutex);
            if (!count || invalid || Clock::now()-last > std::chrono::milliseconds(30)) continue;
            std::cout << std::chrono::duration_cast<std::chrono::nanoseconds>(last.time_since_epoch()).count();
            for (int i=0;i<29;++i) std::cout << ' ' << latest.motor_state()[i].q();
            for (int i=0;i<29;++i) std::cout << ' ' << latest.motor_state()[i].dq();
            for (auto x: latest.imu_state().quaternion()) std::cout << ' ' << x;
            for (auto x: latest.imu_state().gyroscope()) std::cout << ' ' << x;
            std::cout << std::endl;
        }
    } else std::this_thread::sleep_for(std::chrono::seconds(5));
    sub.CloseChannel();
    std::lock_guard<std::mutex> lock(mutex);
    if (stream) return invalid ? 1 : 0;
    if (count < 2) {
        std::cerr << "Insufficient rt/lowstate samples: " << count << "\n";
        return 1;
    }
    std::cout << "samples=" << count << " Hz=" << (count-1)/std::chrono::duration<double>(last-first).count()
              << " max_gap_ms=" << max_gap*1000 << " invalid=" << invalid
              << " mode_machine=" << int(latest.mode_machine()) << "\njoint positions (rad):";
    for (int i = 0; i < 29; ++i) std::cout << ' ' << latest.motor_state()[i].q();
    std::cout << "\nvelocities:";
    for (int i=0;i<29;++i) std::cout << ' ' << latest.motor_state()[i].dq();
    std::cout << "\nIMU:";
    for (auto x: latest.imu_state().quaternion()) std::cout << ' ' << x;
    for (auto x: latest.imu_state().gyroscope()) std::cout << ' ' << x;
    std::cout << std::endl;
    return invalid ? 1 : 0;
}
