#ifndef MINIGCP_CIRCUIT
#define MINIGCP_CIRCUIT

#include <utility>
#include "MiniGCP/model/Allocator.hpp"
#include "MiniGCP/solver/Context.hpp"
#include "MiniGCP/state/IntVar.hpp"
#include "MiniGCP/state/Ptr.hpp"
#include "MiniGCP/utils/coordination.hpp"

namespace cp {

    /**
     * @brief Constraint : the graph represented by the successor of each node doesn't contain any cycles that don't involve all nodes
     * @tparam Succ Type of the successors
     * @tparam parallel Whether to parallelize the propagation.
     */
    template<IntVarPtr Succ, bool _parallel = true>
    class Circuit {
    public:
        constexpr static bool parallel = _parallel;

        Circuit(Allocator& allocator, Succ succ, uint32_t n) :
            succ(succ),
            notFixed(allocator, n),
            pathEnd(allocator, n),
            n(allocator, n) {
            for (uint32_t i = 0; i < n; i++) {
                notFixed[allocator, i] = i;
                pathEnd[allocator, i] = i;
                succ[allocator, i][allocator].removeBelow(0);
                succ[allocator, i][allocator].removeAbove(n - 1);
                succ[allocator, i][allocator].remove(i);
            }
            if (parallel) allocator.temporary<uint32_t>(1);
        }


        DomainChange propagate(Context ctx) const requires (!parallel) {
            uint32_t n = this->n[ctx];
            uint32_t* notFixed = this->notFixed[ctx];
            uint32_t* pathEnd = this->pathEnd[ctx];
            DomainChange change = DomainChange::none;

            for (uint32_t i = 0; i < n; i++) {
                uint32_t u = notFixed[i];
                std::optional<int32_t> v = succ[ctx, u][ctx].value();
                if (v) {
                    std::swap(notFixed[i--], notFixed[--n]);
                    if (n > 1) { // Prevent cycle
                        uint32_t src = pathEnd[u];
                        uint32_t dst = pathEnd[*v];
                        pathEnd[src] = dst;
                        pathEnd[dst] = src;
                        change |= succ[ctx, dst][ctx].remove(src);
                    }
                }
            }

            this->n[ctx] = n;
            return change;
        }


        DomainChange propagate(Context ctx) const requires parallel {
            uint32_t n = this->n[ctx];
            uint32_t* notFixed = this->notFixed[ctx];
            uint32_t* pathEnd = this->pathEnd[ctx];
            DomainChange change = DomainChange::none;

            for (uint32_t b = 0; b < n; b += ctx.item.get_local_range(0)) {
                uint32_t i = b + ctx.item.get_local_id(0);
                std::optional<uint32_t> fixed;
                do {
                    // Broadcast any fixed variable
                    uint32_t u;
                    std::optional<int32_t> v;
                    std::optional<uint32_t> broadcast;
                    if (i < n) {
                        u = notFixed[i];
                        v = succ[ctx, u][ctx].value();
                        if (v) broadcast = i;
                    }
                    fixed = consensus(ctx, broadcast, ctx.getTemporary<uint32_t>());
                    
                    if (fixed) {
                        n--;
                        if (i == *fixed) {
                            u = notFixed[i];
                            std::swap(notFixed[i], notFixed[n]);
                            if (n > 1) { // Prevent cycle
                                uint32_t src = pathEnd[u];
                                uint32_t dst = pathEnd[*v];
                                pathEnd[src] = dst;
                                pathEnd[dst] = src;
                                change |= succ[ctx, dst][ctx].remove(src);
                            }
                        }
                        sycl::group_barrier(ctx.item.get_group());
                    }
                } while (fixed);
            }
            
            if (ctx.item.get_local_id(0) == 0) this->n[ctx] = n;
            return change;
        }


    private:
        Succ succ;
        Ptr<uint32_t, Scope::local> notFixed; // Indices of the unfixed variables
        Ptr<uint32_t, Scope::state> pathEnd; // Other end of the path that starts at each node
        Ref<uint32_t, Scope::state> n; // Number of unfixed variables
    };


    template<IntVarPtr Succ>
    using CircuitSeq = Circuit<Succ, false>;

}

#endif