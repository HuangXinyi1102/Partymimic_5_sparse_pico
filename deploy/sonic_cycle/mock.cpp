
#include <iostream>
#include <vector>
#include <memory>
#include <algorithm>
#include "policy_parameters.hpp"
constexpr int G1_NUM_MOTOR=29;
struct Motor {float pos;float q() const{return pos;}};
struct LowState_ {std::array<Motor,29> a;const auto& motor_state()const{return a;}};
struct MotorCommand {std::array<float,29> q_target,dq_target,kp,kd,tau_ff;};
struct {std::shared_ptr<LowState_> data;auto& GetDataWithTime(){return *this;}} low_state_buffer_;
struct {MotorCommand cmd;void SetData(MotorCommand m){cmd=m;}} motor_command_buffer_;
struct {void open(bool){} void close(bool){}} dex3_hands_;
enum class ProgramState{INIT,WAIT_FOR_CONTROL};
ProgramState program_state_=ProgramState::INIT;
double time_=0,control_dt_=.02,duration_=3;
    bool InitControl() {
      auto low_state_data = low_state_buffer_.GetDataWithTime();
      const std::shared_ptr<const LowState_> ls = low_state_data.data;
      if (!ls) {
        return false;
      }
      MotorCommand motor_command_tmp;
      for (int i = 0; i < G1_NUM_MOTOR; ++i) {
        motor_command_tmp.tau_ff.at(i) = 0.0;
        motor_command_tmp.q_target.at(i) = static_cast<float>(default_angles[i]);
        motor_command_tmp.dq_target.at(i) = 0.0;
        motor_command_tmp.kp.at(i) = kps[i];
        motor_command_tmp.kd.at(i) = kds[i];
      }
      time_ += control_dt_;
      if (time_ < duration_) {
        for (int i = 0; i < G1_NUM_MOTOR; i++) {
          double ratio = std::clamp(time_ / duration_, 0.0, 1.0);
          double current_pos = ls->motor_state()[i].q();
          motor_command_tmp.q_target.at(i) =
              static_cast<float>(current_pos * (1.0 - ratio) + default_angles[i] * ratio);
        }
        dex3_hands_.close(true);
        dex3_hands_.close(false);
      } else {
        program_state_ = ProgramState::WAIT_FOR_CONTROL;
        dex3_hands_.open(true);
        dex3_hands_.open(false);
        std::cout << "Init Done" << std::endl;
      }
      motor_command_buffer_.SetData(motor_command_tmp);
      return true;
    }    void CreateDampingCommand() {
      MotorCommand motor_command_tmp;
      const std::shared_ptr<const LowState_> ls = low_state_buffer_.GetDataWithTime().data;

      for (int i = 0; i < G1_NUM_MOTOR; ++i) {
        motor_command_tmp.tau_ff.at(i) = 0.0;
        motor_command_tmp.q_target.at(i) = 0.0;
        motor_command_tmp.dq_target.at(i) = 0.0;
        motor_command_tmp.kp.at(i) = 0;
        motor_command_tmp.kd.at(i) = 8;
      }
      motor_command_buffer_.SetData(motor_command_tmp);
    }
extern "C" int step(int mode,double* q,double* out){
 if(mode==0){time_=0;program_state_=ProgramState::INIT;low_state_buffer_.data.reset();return InitControl()?1:0;}
 if(mode==2)CreateDampingCommand();
 else if(program_state_==ProgramState::INIT){
  auto s=std::make_shared<LowState_>();
  for(int i=0;i<29;i++)s->a[i].pos=q[i];
  low_state_buffer_.data=s; InitControl();
 }
 auto &m=motor_command_buffer_.cmd;
 for(int i=0;i<29;i++){out[i]=m.q_target[i];out[i+29]=m.kp[i];out[i+58]=m.kd[i];}
 return program_state_==ProgramState::INIT?1:2;
}
