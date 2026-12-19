#ifndef MINIGCP_ALL_DIFFERENT_FWC
#define MINIGCP_ALL_DIFFERENT_FWC

#include <utility>
#include <span>
#include "MiniGCP/model/Allocator.hpp"
#include "MiniGCP/state/IntVar.hpp"
#include "MiniGCP/state/Ptr.hpp"
#include "MiniGCP/utils/coordination.hpp"

namespace cp {

    /**
     * @brief Constraint : $\forall i, j : x_i \ne x_j$.
     * Forward checking filtering.
     * @tparam X Type of x
     * @tparam parallel Whether to parallelize the propagation.
     */
    template<IntVarPtr X, bool _parallel = true>
    class AllDifferentFWC {
    public:
        constexpr static bool parallel = _parallel;

        AllDifferentFWC(Allocator& allocator, X x, uint32_t n) :
            x(x),
            notFixed(allocator, n),
            n(allocator, n) {
            for (uint32_t i = 0; i < n; i++) {
                notFixed[allocator, i] = i;
            }
            allocator.temporary<uint32_t>(1);
        }


        DomainChange propagate(Context ctx) const requires (!parallel) {
            uint32_t n = this->n[ctx];
            uint32_t* notFixed = this->notFixed[ctx];
            DomainChange change = DomainChange::none;

            for (uint32_t i = 0; i < n; i++) {
                std::optional<int32_t> v = x[ctx, notFixed[i]][ctx].value();
                if (v) {
                    std::swap(notFixed[--n], notFixed[i--]);
                    for (uint32_t j = 0; j < n; j++) {
                        change |= x[ctx, notFixed[j]][ctx].remove(*v);
                    }
                }
            }

            this->n[ctx] = n;
            return change;
        }


        DomainChange propagate(Context ctx) const requires parallel {
            uint32_t n = this->n[ctx];
            uint32_t* notFixed = this->notFixed[ctx];
            DomainChange change = DomainChange::none;

            for (uint32_t b = 0; b < n; b += ctx.item.get_local_range(0)) {
                uint32_t i = b + ctx.item.get_local_id(0);
                std::optional<uint32_t> fixed;
                do {
                    // Broadcast any fixed variable
                    bool broadcast = i < n && x[ctx, notFixed[i]][ctx].value();
                    fixed = consensus(ctx, broadcast ? std::optional(i) : std::nullopt, ctx.getTemporary<uint32_t>());
                    
                    if (fixed) {
                        n--;
                        if (ctx.item.get_local_id(0) == 0) std::swap(notFixed[*fixed], notFixed[n]);
                        sycl::group_barrier(ctx.item.get_group());

                        // Remove fixed value from other x
                        int32_t v = x[ctx, notFixed[n]][ctx].min();
                        for (uint32_t j = ctx.item.get_local_id(0); j < n; j += ctx.item.get_local_range(0)) {
                            change |= x[ctx, notFixed[j]][ctx].remove(v);
                        }
                        sycl::group_barrier(ctx.item.get_group());
                    }
                } while (fixed);
            }
            
            if (ctx.item.get_local_id(0) == 0) this->n[ctx] = n;
            return change;
        }


    private:
        X x;
        Ptr<uint32_t, Scope::local> notFixed; // Indices of the unfixed variables
        Ref<uint32_t, Scope::state> n; // Number of unfixed variables
    };


    template<IntVarPtr X>
    using AllDifferentFWCSeq = AllDifferentFWC<X, false>;

}

#endif