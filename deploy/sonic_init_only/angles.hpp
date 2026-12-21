#pragma once
#include "init_only.hpp"
#include <atomic>
#include <chrono>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <thread>
#include <unistd.h>

namespace stand {
// Single producer, single consumer. No terminal or file writes in the servo loop.
class Angles {
    using Joints=init_only::Joints;
    struct Row { double seconds; bool hold; Joints command,actual; };
    std::array<Row,512> queue{};
    std::atomic<size_t> head{0},tail{0};
    std::atomic<bool> done{false},failed{false};
    bool announce;
    FILE* file=nullptr;
    std::thread worker;
    void drain() {
        Joints start{};
        bool announced=false;
        for (;;) {
            auto r=tail.load();
            if (r==head.load()) {
                if (done && r==head.load()) break;
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
                continue;
            }
            const auto& frame=queue[r%queue.size()];
            if (r==0) start=frame.actual;
            if (announce && frame.hold && !announced) {
                announced=true;
                std::puts("WAIT_FOR_CONTROL  正在持续保持初始化姿态，回车结束。");
                std::fflush(stdout);
            }
            static constexpr const char* names[]={
                "left_hip_pitch_joint",
                "left_hip_roll_joint",
                "left_hip_yaw_joint",
                "left_knee_joint",
                "left_ankle_pitch_joint",
                "left_ankle_roll_joint",
                "right_hip_pitch_joint",
                "right_hip_roll_joint",
                "right_hip_yaw_joint",
                "right_knee_joint",
                "right_ankle_pitch_joint",
                "right_ankle_roll_joint",
                "waist_yaw_joint",
                "waist_roll_joint",
                "waist_pitch_joint",
                "left_shoulder_pitch_joint",
                "left_shoulder_roll_joint",
                "left_shoulder_yaw_joint",
                "left_elbow_joint",
                "left_wrist_roll_joint",
                "left_wrist_pitch_joint",
                "left_wrist_yaw_joint",
                "right_shoulder_pitch_joint",
                "right_shoulder_roll_joint",
                "right_shoulder_yaw_joint",
                "right_elbow_joint",
                "right_wrist_roll_joint",
                "right_wrist_pitch_joint",
                "right_wrist_yaw_joint",
            };
            static_assert(sizeof(names)/sizeof(*names)==init_only::joints);
            constexpr double deg=180./3.141592653589793;
            for (int j=0;j<init_only::joints;++j) {
                if (std::fprintf(file,"%.6f,%s,%d,%s,%.5f,%.5f,%.5f,%.5f,%.5f\n",
                    frame.seconds,frame.hold?"WAIT_FOR_CONTROL":"INIT",j,names[j],
                    start[j]*deg,default_angles[j]*deg,frame.command[j]*deg,frame.actual[j]*deg,
                    (frame.actual[j]-start[j])*deg)<0) failed=true;
            }
            if (std::fflush(file)) failed=true;
            ++tail;
        }
    }
public:
    explicit Angles(const std::string& path,bool live=false):announce(live) {
        file=std::fopen(path.c_str(),"wx");
        if (!file) throw std::runtime_error("angle log");
        if (std::fputs("seconds,phase,index,joint,start_deg,target_deg,command_deg,actual_deg,change_deg\n",file)<0 ||
            std::fflush(file)) { std::fclose(file); throw std::runtime_error("angle header"); }
        worker=std::thread([this]{drain();});
    }
    bool record(double seconds,bool hold,const Joints& cmd,const Joints& q) {
        auto w=head.load();
        if (failed || w-tail.load()>=queue.size()) return false;
        queue[w%queue.size()]={seconds,hold,cmd,q};
        ++head;
        return true;
    }
    bool finish() {
        done=true;
        if (worker.joinable()) worker.join();
        if (file && std::fclose(file)) failed=true;
        file=nullptr;
        return !failed;
    }
    ~Angles() { finish(); }
};
}
