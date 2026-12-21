#include "angles.hpp"
#include "handover.hpp"
#include "control.hpp"
#include <unitree/robot/channel/channel_publisher.hpp>
#include <csignal>
#include <fcntl.h>
#include <poll.h>
#include <random>
#include <sys/file.h>
#include <termios.h>
#include <unistd.h>

using namespace stand;
namespace {
volatile std::sig_atomic_t interrupted=0;
extern "C" void interrupt_handler(int) { interrupted=1; }

bool foreground() {
    return isatty(STDIN_FILENO) && isatty(STDOUT_FILENO) &&
           tcgetpgrp(STDIN_FILENO)==getpgrp();
}
bool cancelled() {
    pollfd f{STDIN_FILENO,POLLIN,0};
    return interrupted || !foreground() || poll(&f,1,0)!=0;
}
bool confirm(bool release=false) {
    termios settings{};
    if (!foreground() || interrupted || tcgetattr(STDIN_FILENO,&settings) ||
        !(settings.c_lflag&ICANON) || !(settings.c_lflag&ISIG) ||
        tcflush(STDIN_FILENO,TCIFLUSH)) return false;
    constexpr int seconds=50;
    const auto token=std::string(release ? "release " : "init ")+std::to_string(1000+std::random_device{}()%9000);
    std::cout<<"【真机】确认吊架全程承重，双脚悬空且活动范围无障碍，人员已远离。\n"
             <<"另一人手持已验证的独立急停，现场确认只有目标 G1，其他外部控制器均已停用。"<<std::endl;
    if (release)
        std::cout<<"确认后释放 ai，可能立即失去支撑、四肢下垂。不会自动恢复 ai。复查后还需确认 init。"<<std::endl;
    else
        std::cout<<"复查通过立即动作。3 秒初始化后持续保持，回车结束保持，再约 1 秒阻尼。全程保持吊挂。"<<std::endl;
    std::cout<<"回车或 Ctrl+C 请求中止，异常立即使用独立急停。"<<std::endl
             <<"全部满足才在 "<<seconds<<" 秒内输入 "<<token<<" 并回车，直接回车取消。"<<std::endl;
    pollfd f{STDIN_FILENO,POLLIN,0};
    if (poll(&f,1,seconds*1000)!=1 || f.revents!=POLLIN || interrupted) return false;
    char buf[64];
    auto n=read(STDIN_FILENO,buf,sizeof(buf));
    for (ssize_t i=0;i<n;++i)
        if (buf[i]>='A' && buf[i]<='Z') buf[i]+='a'-'A';
    return n>0 && std::string(buf,size_t(n))==token+"\n" && !cancelled();
}
struct Transfer {
    Inputs& link;
    Clock::time_point approved{};
    Owner owner() {
        if (cancelled()) return Owner::unknown;
        std::string form,name;
        const int rc=link.service.CheckMode(form,name);
        std::cout<<"CheckMode rc="<<rc<<" form=["<<form<<"] mode=["<<name<<"]"<<std::endl;
        if (rc || cancelled()) return Owner::unknown;
        if (name.empty()) return Owner::idle;
        return (form=="0" && name=="ai") ? Owner::ai : Owner::unknown;
    }
    bool stable() {
        auto state=link.stream->get();
        if (auto why=check(state,false,true,true,Clock::now())) {
            std::cerr<<"BLOCKED  "<<why<<std::endl;
            return false;
        }
        return !cancelled();
    }
    bool approve() {
        if (!confirm(true)) return false;
        approved=Clock::now();
        return true;
    }
    bool fresh() const { return !cancelled() && Clock::now()-approved<2s; }
    bool release_once() {
        if (!fresh()) return false;
        int rc=link.service.ReleaseMode();
        std::cout<<"ReleaseMode rc="<<rc<<"。保持吊挂，程序不会恢复 ai。"<<std::endl;
        return rc==0;
    }
    bool settle() {
        auto end=Clock::now()+5s;
        while (Clock::now()<end) {
            if (cancelled()) return false;
            std::this_thread::sleep_for(20ms);
        }
        return !cancelled();
    }
    bool quiet() {
        if (!link.stream->acknowledge_previous_owner()) {
            std::cerr<<"BLOCKED  仍检测到其他关节指令。"<<std::endl;
            return false;
        }
        return !cancelled();
    }
};
bool preflight(Inputs& link) {
    if (cancelled()) return false;
    const bool free=link.mode_free();
    const auto s=link.stream->get();
    if (auto why=check(s,link.stream->conflict,free,true,Clock::now())) {
        std::cerr<<"BLOCKED  "<<why<<std::endl;
        return false;
    }
    return !cancelled();
}

struct OnsiteIO {
    Angles& log;
    bool record(double seconds,bool hold,const init_only::Joints& cmd,const init_only::Joints& q) {
        return log.record(seconds,hold,cmd,q);
    }
    bool stop_hold() const {
        pollfd input{STDIN_FILENO,POLLIN,0};
        return !interrupted && foreground() && poll(&input,1,0)==1 && input.revents==POLLIN;
    }
    Stream& stream;
    unitree::robot::ChannelPublisher<Command>& publisher;
    Clock::time_point now() const {return Clock::now();}
    void until(Clock::time_point time) const {std::this_thread::sleep_until(time);}
    bool cancelled() const {return ::cancelled();}
    bool other() const {return stream.conflict;}
    Snapshot read() const {return stream.get();}
    bool send(const Command& packet) {
        stream.remember(packet.crc());
        if (other() || (packet.motor_cmd()[0].kp()>0 && cancelled())) return false;
        return publisher.Write(packet);
    }
};
}

int main(int argc,char** argv) try {
    const bool transfer=argc==2 && std::string(argv[1])=="--release-ai";
    if (argc!=2 || (!transfer && std::string(argv[1])!="--onsite") || !foreground()) {
        std::cerr<<"拒绝启动。只读检查请运行 /home/orin/partymimic/sonic_init_only/inspect。"<<std::endl;
        return 2;
    }
    for (int sig:{SIGINT,SIGHUP,SIGTERM,SIGQUIT,SIGTSTP,SIGPIPE})
        if (std::signal(sig,interrupt_handler)==SIG_ERR) return 2;
    const int lock=open("/home/orin/partymimic/sonic_init_only",O_RDONLY|O_DIRECTORY|O_CLOEXEC);
    if (lock<0 || flock(lock,LOCK_EX|LOCK_NB)!=0) {
        std::cerr<<"无法独占测试程序，取消。"<<std::endl;
        return 2;
    }
    connect();
    Inputs link;
    std::this_thread::sleep_for(2s);
    if (transfer) {
        Transfer session{link};
        if (!release_ai(session)) {
            std::cerr<<"交接停止。未发送初始化指令。保持吊挂，复核模式，勿假定 ai 仍在。"<<std::endl;
            return 3;
        }
        std::cout<<"ai 已退出，保持吊挂。以下确认将启动初始化。"<<std::endl;
    }
    if (!preflight(link) || !confirm()) {
        std::cerr<<"取消，未发送电机指令。"<<std::endl;
        return 3;
    }
    const auto confirmed=Clock::now();
    const auto path="/home/orin/partymimic/sonic_init_only/joints_"+
        std::to_string(std::chrono::system_clock::now().time_since_epoch().count())+".csv";
    Angles log(path,true);
    std::cout<<"关节角度记录  "<<path<<std::endl;
    unitree::robot::ChannelPublisher<Command> publisher(cmd_topic);
    publisher.InitChannel();
    std::this_thread::sleep_for(500ms);
    if (!preflight(link) || Clock::now()-confirmed>2s || cancelled()) {
        std::cerr<<"最终检查失败或确认过期，未发送电机指令。"<<std::endl;
        return 3;
    }
    OnsiteIO io{log,*link.stream,publisher};
    auto result=run(io);
    publisher.CloseChannel();
    link.close();
    if (!log.finish() && !result.issue) result.issue="角度记录未完整写入";
    std::cout<<"保持包 "<<result.held<<"，角度文件 "<<path<<std::endl;
    std::cout<<"目标数 "<<result.targets<<"/150，位置包 "<<result.active<<"，阻尼包 "<<result.damped
             <<"，初始化峰值跟踪偏差 "<<result.max_error/ONE_DEGREE<<" 度。"<<std::endl;
    if (result.issue) {
        std::cerr<<"中止  "<<result.issue<<"。请保持吊挂，由现场确认机器人已安全停止。"<<std::endl;
        return 4;
    }
    std::cout<<"发送结束。初始化末帧最大关节误差 "<<result.end_error/ONE_DEGREE
             <<" 度。继续保持吊挂，确认机器人安全。"<<std::endl;
    return 0;
} catch (...) {
    std::cerr<<"程序异常。现场立即核实独立急停和机器人状态，保持吊挂。"<<std::endl;
    return 1;
}
