#pragma once
namespace stand {
enum class Owner { ai, idle, unknown };
// This gate never starts motion. Normal INIT checks and confirmation follow.
template<class T> bool release_ai(T& s) {
    if (s.owner()!=Owner::ai || !s.stable() || !s.approve()) return false;
    if (s.owner()!=Owner::ai || !s.stable() || !s.fresh()) return false;
    if (!s.release_once() || !s.settle()) return false;
    return s.owner()==Owner::idle && s.stable() && s.quiet();
}
}
