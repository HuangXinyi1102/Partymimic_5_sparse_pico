#include "handover.hpp"
#include <cassert>
#include <iostream>
using namespace stand;
struct Mock {
    int fault, queries=0, releases=0, checks=0;
    Owner owner() {
        ++queries;
        if (fault==queries) return Owner::unknown;
        if (queries<3) return fault==queries+3 ? Owner::idle : Owner::ai;
        return fault==6 ? Owner::ai : Owner::idle;
    }
    bool stable() { return ++checks+6!=fault; }
    bool approve() {return fault!=10;}
    bool fresh() {return fault!=11;}
    bool release_once() {++releases;return fault!=12;}
    bool settle() {return fault!=13;}
    bool quiet() {return fault!=14;}
};
int main() {
    for (int n=0;n<=14;++n) {
        Mock m{n};
        assert(release_ai(m)==(n==0));
        assert(m.releases==int(n==0 || n==3 || n==6 || n==9 || n>=12));
    }
    std::cout<<"PASS mock handover and 14 refusal cases; no retries\n";
}
