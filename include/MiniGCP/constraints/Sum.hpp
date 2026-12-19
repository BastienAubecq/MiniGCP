#ifndef MINIGCP_SUM
#define MINIGCP_SUM

#include <algorithm>
#include <utility>
#include "MiniGCP/model/Allocator.hpp"
#include "MiniGCP/solver/Context.hpp"
#include "MiniGCP/state/IntInterval.hpp"
#include "MiniGCP/state/IntVar.hpp"
#include "MiniGCP/state/Ptr.hpp"
#include "MiniGCP/utils/coordination.hpp"

namespace cp {

    /**
     * @brief Constraint : $y = \sum_i x_i$.
     * Bound consistency.
     * @tparam Y Type of y
     * @tparam X Type of x
     * @tparam parallel Whether to parallelize the propagation.
     */
    template<IntVar Y, IntVarPtr X, bool _parallel = true>
    class Sum {
    public:
        constexpr static bool parallel = _parallel;

        Sum(Allocator& allocator, Y y, X x, uint32_t n) :
            y(y), x(x),
            notFixed(allocator, n),
            n(allocator, n),
            sumFixed(allocator, 0) {
            int32_t sumMin = 0;
            int32_t sumMax = 0;
            for (uint32_t i = 0; i < n; i++) {
                notFixed[allocator, i] = i;
                sumMin += x[allocator, i][allocator].min();
                sumMax += x[allocator, i][allocator].max();
            }
            y[allocator].removeBelow(sumMin);
            y[allocator].removeAbove(sumMax);
        }


        DomainChange propagate(Context ctx) const requires (!parallel) {
            uint32_t n = this->n[ctx];
            int32_t sumFixed = this->sumFixed[ctx];
            uint32_t* notFixed = this->notFixed[ctx];
            
            // Get sum of min and max values of x
            int32_t sumMin = sumFixed;
            int32_t sumMax = sumFixed;
            for (uint32_t i = 0; i < n; i++) {
                int32_t min = x[ctx, notFixed[i]][ctx].min();
                int32_t max = x[ctx, notFixed[i]][ctx].max();
                sumMin += min;
                sumMax += max;
                if (min == max) {
                    std::swap(notFixed[i--], notFixed[--n]);
                    sumFixed += min;
                }
            }

            // Update min and max values
            DomainChange change = DomainChange::none;
            change |= y[ctx].removeBelow(sumMin);
            change |= y[ctx].removeAbove(sumMax);
            sumMin -= y[ctx].max();
            sumMax -= y[ctx].min();
            for (uint32_t i = 0; i < n; i++) {
                int32_t min = x[ctx, notFixed[i]][ctx].min();
                int32_t max = x[ctx, notFixed[i]][ctx].max();
                change |= x[ctx, notFixed[i]][ctx].removeBelow(-(sumMax - max));
                change |= x[ctx, notFixed[i]][ctx].removeAbove(-(sumMin - min));
            }

            this->n[ctx] = n;
            this->sumFixed[ctx] = sumFixed;
            return change;
        }


        DomainChange propagate(Context ctx) const requires parallel {
            uint32_t n = this->n[ctx];
            uint32_t* notFixed = this->notFixed[ctx];
            int32_t sumFixed = ctx.item.get_local_id(0) == 0 ? this->sumFixed[ctx] : 0;
            
            // Get sum of min and max values of x
            int32_t sumMin = sumFixed;
            int32_t sumMax = sumFixed;
            for (uint32_t b = 0; b < n; b += ctx.item.get_local_range(0)) {
                uint32_t i = b + ctx.item.get_local_id(0);
                uint32_t j = 0;
                bool fixed = false;
                if (i < n) {
                    j = notFixed[i];
                    int32_t min = x[ctx, j][ctx].min();
                    int32_t max = x[ctx, j][ctx].max();
                    sumMin += min;
                    sumMax += max;
                    if (min == max) {
                        fixed = true;
                        sumFixed += min;
                    }
                }
                uint32_t nFixed = swapRemove(ctx, notFixed, b, n, j, fixed);
                n -= nFixed;
                b -= nFixed;
            }

            // Update min and max values
            DomainChange change = DomainChange::none;
            sumFixed = sycl::reduce_over_group(ctx.item.get_group(), sumFixed, sycl::plus<int32_t>());
            sumMin = sycl::reduce_over_group(ctx.item.get_group(), sumMin, sycl::plus<int32_t>());
            sumMax = sycl::reduce_over_group(ctx.item.get_group(), sumMax, sycl::plus<int32_t>());
            if (ctx.item.get_local_id(0) == 0) {
                change |= y[ctx].removeBelow(sumMin);
                change |= y[ctx].removeAbove(sumMax);
            }
            sycl::group_barrier(ctx.item.get_group());
            sumMin -= y[ctx].max();
            sumMax -= y[ctx].min();
            for (uint32_t i = ctx.item.get_local_id(0); i < n; i += ctx.item.get_local_range(0)) {
                int32_t min = x[ctx, notFixed[i]][ctx].min();
                int32_t max = x[ctx, notFixed[i]][ctx].max();
                change |= x[ctx, notFixed[i]][ctx].removeBelow(-(sumMax - max));
                change |= x[ctx, notFixed[i]][ctx].removeAbove(-(sumMin - min));
            }

            if (ctx.item.get_local_id(0) == 0) {
                this->n[ctx] = n;
                this->sumFixed[ctx] = sumFixed;
            }
            return change;
        }


    private:
        [[no_unique_address]] Y y;
        X x;
        Ptr<uint32_t, Scope::local> notFixed; // Indices of the unfixed variables
        Ref<uint32_t, Scope::state> n; // Number of unfixed variables
        Ref<int32_t, Scope::state> sumFixed; // Sum of the unfixed variables
    };


    template<IntVar Y, IntVarPtr X>
    using SumSeq = Sum<Y, X, false>;

}

#endif