#include "angles.hpp"
// No network or DDS initialization. Tests use SDK message objects in memory only.
#include "control.hpp"
#include <cassert>
#include <stdexcept>
using namespace stand;
struct Fake {
    Clock::time_point t=Clock::time_point{}+4s;
    Snapshot s;
    int writes=0, trigger=100000;
    enum Fault {none, cancel, owner, stale, late, bad_mode, bad_crc, missed, error, fail, throws, jump} fault=none;
    int stop_at=2000, records=0, hold_records=0;
    bool stop_hold() const { return writes>=stop_at; }
    bool record(double t,bool holding,const init_only::Joints& cmd,const init_only::Joints&) {
        assert(holding==(t>=3.));
        if (holding) {
            ++hold_records;
            for(int j=0;j<N;++j) assert(std::abs(cmd[j]-default_angles[j])<1e-6);
        } else ++records;
        return true;
    }
    bool damping=false;
    int enable_at=-1, drop_at=-1;
    Fake() {
        s.count=2000;
        s.state.mode_machine()=5;
        s.state.imu_state().quaternion()[0]=1;
        for (int i=0;i<N;++i) {
            auto& m=s.state.motor_state()[i];
            m.q()=default_angles[i];
            m.mode()=1;
        }
    }
    Clock::time_point now() const {return t;}
    void until(Clock::time_point time) {
        t=time;
        if (trip(late)) {t+=10ms; fault=none;}
        if (trip(missed)) {t+=3ms; fault=none;}
    }
    bool trip(Fault f) const {return fault==f && writes>=trigger;}
    bool other() const {return trip(owner);}
    bool cancelled() const {return trip(cancel);}
    Snapshot read() {
        if (enable_at>=0) for (int j=0;j<N;++j)
            s.state.motor_state()[j].mode()=writes>=enable_at;
        if (drop_at>=0 && writes>=drop_at) s.state.motor_state()[2].mode()=0;
        s.stamp=trip(stale) ? t-50ms : t;
        if (trip(bad_mode)) s.state.mode_machine()=4;
        if (trip(bad_crc)) ++s.bad_crc;
        if (trip(error)) s.state.motor_state()[0].motorstate()=1;
        if (trip(jump)) s.state.motor_state()[1].q()=.4;
        return s;
    }
    bool send(const Command& p) {
        if (trip(throws)) throw std::runtime_error("mock");
        if (trip(fail)) return false;
        assert(p.mode_pr()==0 && p.mode_machine()==5 && checksum(p)==p.crc());
        assert(!cancelled() || p.motor_cmd()[0].kp()==0);
        assert(!other());
        damping=damping || p.motor_cmd()[0].kp()==0;
        for (size_t j=0;j<p.motor_cmd().size();++j) {
            const auto& m=p.motor_cmd()[j];
            assert(m.mode()==(j<N) && !m.tau() && !m.dq());
            if (j>=N) { assert(!m.kp() && !m.kd() && !m.q()); continue; }
            if (damping) { assert(!m.kp() && m.kd()==8 && !m.q()); continue; }
            assert(m.kp()==kps[j] && m.kd()==kds[j] && std::abs(m.q()-default_angles[j])<1e-6);
        }
        ++writes;
        return true;
    }
};
// A timing run on the target CPU, still using fake telemetry and no publisher.
struct TimedFake: Fake {
    Angles* log=nullptr;
    bool record(double t,bool holding,const init_only::Joints& cmd,const init_only::Joints& q) {
        return Fake::record(t,holding,cmd,q) && (!log || log->record(t,holding,cmd,q));
    }
    Clock::time_point now() const {return Clock::now();}
    void until(Clock::time_point next) const {std::this_thread::sleep_until(next);}
    Snapshot read() {
        t=now();
        return Fake::read();
    }
};
int main(int argc,char** argv) {
    if ((argc==2 || argc==3) && std::string(argv[1])=="--timing") {
        TimedFake timed;
        std::unique_ptr<Angles> file;
        if (argc==3) {
            file=std::make_unique<Angles>(argv[2]);
            timed.log=file.get();
        }
        auto start=timed.now();
        auto result=run(timed);
        std::cout<<"NO DDS | elapsed_ms="<<std::chrono::duration<double,std::milli>(timed.now()-start).count()
                 <<" targets="<<result.targets<<" positions="<<result.active<<" hold="<<result.held<<" damping="<<result.damped
                 <<" result="<<(result.issue ? result.issue : "PASS")<<std::endl;
        return result.issue || !result.held || (file && !file->finish()) ? 1 : 0;
    }
    if (argc!=1) return 2;
    Fake long_hold; long_hold.stop_at=16500;
    auto held=run(long_hold);
    assert(!held.issue && held.held==15000 && held.damped==500);
    assert(long_hold.records==150 && long_hold.hold_records==1501);
    for(auto f:{Fake::owner,Fake::stale,Fake::error,Fake::cancel,Fake::jump}) {
        Fake sim; sim.fault=f; sim.trigger=1700;
        auto r=run(sim);
        assert(r.issue && r.held==200 && r.damped==((f==Fake::cancel||f==Fake::jump)?500:0));
    }
    for (int at:{1,5,9,11,100}) {
        Fake sim; sim.enable_at=at;
        auto r=run(sim);
        if (at<10) assert(!r.issue && r.active==1500 && r.damped==500);
        else assert(r.issue && r.active==10 && r.targets==1 && !r.damped);
    }
    for(int at:{0,3,156,1510}) {
        Fake sim; sim.drop_at=at;
        auto r=run(sim);
        assert(r.issue && sim.writes==at);
    }
    for(int at:{0,3}) {
        Fake sim; sim.enable_at=6; sim.trigger=at; sim.fault=Fake::error;
        auto r=run(sim);
        assert(r.issue && sim.writes==at);
    }
    Fake normal;
    auto snapshot=normal.read();
    assert(!check(snapshot,false,true,true,normal.now()));
    assert(check(snapshot,true,true,true,normal.now()));
    assert(check(snapshot,false,false,true,normal.now()));
    auto outcome=run(normal);
    assert(!outcome.issue && outcome.targets==150 && outcome.active==1500 && outcome.damped==500);
    for (auto fault:{Fake::cancel,Fake::owner,Fake::stale,Fake::late,Fake::bad_mode,
                     Fake::bad_crc,Fake::error,Fake::fail,Fake::throws}) {
        for (int at:{0,507}) {
            Fake sim;
            sim.fault=fault; sim.trigger=at;
            auto r=run(sim);
            assert(r.issue && r.active==at);
            assert(r.damped==(at && (fault==Fake::cancel || fault==Fake::late) ? 500 : 0));
            assert(sim.writes==r.active+r.damped);
        }
    }
    for (auto fault:{Fake::jump,Fake::missed,Fake::owner}) {
        Fake sim; sim.fault=fault; sim.trigger=(fault==Fake::owner?1550:609);
        auto r=run(sim);
        if (fault==Fake::jump) assert(r.issue && r.active==609 && r.damped==500);
        if (fault==Fake::missed) assert(!r.issue && r.active==1499 && r.targets==150);
        if (fault==Fake::owner) assert(r.issue && r.active==1500 && r.held==50 && !r.damped);
    }
    for (int i=0;i<10;++i) {
        auto s=snapshot;
        switch(i) {
        case 0: s.count=25; break;
        case 1: s.backwards=1; break;
        case 2: s.max_gap_ms=21; break;
        case 3: s.state.imu_state().quaternion()[0]=NAN; break;
        case 4: s.state.motor_state()[0].temperature()[0]=70; break;
        case 5: s.state.motor_state()[25].q()=-1.f; break;
        case 6: s.state.motor_state()[11].dq()=NAN; break;
        case 7: s.still_since=s.stamp; break;
        case 8: s.state.imu_state().quaternion()={0,1,0,0}; break;
        case 9: s.state.motor_state()[0].mode()=0; break;
        }
        assert(check(s,false,true,true,s.stamp));
    }
    Stream stream;
    auto state=snapshot.state;
    state.tick()=100;
    state.crc()=checksum(state);
    stream.observe(state); stream.observe(state);
    auto a=stream.get();
    assert(a.repeated==1 && a.count==1);
    state.tick()=99; state.crc()=checksum(state);
    stream.observe(state); state.crc()^=1; stream.observe(state);
    auto b=stream.get();
    assert(b.backwards==1 && b.bad_crc==1 && a.stamp==b.stamp);
    Stream transitions;
    auto feedback=snapshot.state;
    auto sample=[&](){
        ++feedback.tick(); feedback.crc()=checksum(feedback); transitions.observe(feedback);
    };
    sample();
    for (int j=0;j<N;++j) feedback.motor_state()[j].mode()=0;
    sample();
    assert(!transitions.get().faults && !transitions.get().moving);
    transitions.remember(123);
    sample();
    for (int j=0;j<N;++j) feedback.motor_state()[j].mode()=1;
    sample();
    assert(!transitions.get().faults);
    feedback.motor_state()[25].mode()=0; sample();
    feedback.motor_state()[25].mode()=1; sample();
    assert(transitions.get().faults);
    Stream previous;
    Command foreign{};
    previous.detect(foreign);
    assert(previous.conflict && !previous.acknowledge_previous_owner());
    previous.last_foreign-=3s;
    assert(previous.acknowledge_previous_owner() && !previous.conflict);
    previous.detect(foreign);
    assert(previous.conflict);
    previous.last_foreign-=3s;
    previous.remember(1);
    assert(!previous.acknowledge_previous_owner());
    Command packet{};
    pack(packet,init_only::damping());
    stream.remember(packet.crc()); stream.detect(packet); assert(!stream.conflict);
    packet.crc()^=2; stream.detect(packet); assert(stream.conflict);
    std::cout<<"PASS offline, 150 targets / 1500 init / 15000 hold / 500 damping, refusal and interruption tests"<<std::endl;
}
