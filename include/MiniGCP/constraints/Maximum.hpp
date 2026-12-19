#ifndef MINIGCP_MAXIMUM
#define MINIGCP_MAXIMUM

#include <algorithm>
#include <limits>
#include <utility>
#include "MiniGCP/model/Allocator.hpp"
#include "MiniGCP/utils/coordination.hpp"
#include "MiniGCP/solver/Context.hpp"
#include "MiniGCP/state/IntInterval.hpp"
#include "MiniGCP/state/IntVar.hpp"
#include "MiniGCP/state/Ptr.hpp"

namespace cp {

    /**
     * @brief Constraint : $y = \max_i x_i$.
     * Bound consistency.
     * @tparam Y Type of y
     * @tparam X Type of x
     * @tparam parallel Whether to parallelize the propagation.
     */
    template<IntVar Y, IntVarPtr X, bool _parallel = true>
    class Maximum {
    public:
        constexpr static bool parallel = _parallel;

        Maximum(Allocator& allocator, Y y, X x, uint32_t n) :
            y(y), x(x),
            notFixed(allocator, n),
            n(allocator, n),
            maxFixed(allocator, std::numeric_limits<int32_t>::min()) {
            int32_t maxMin = std::numeric_limits<int32_t>::min();
            int32_t maxMax = std::numeric_limits<int32_t>::min();
            for (uint32_t i = 0; i < n; i++) {
                notFixed[allocator, i] = i;
                maxMin = std::max(maxMin, x[allocator, i][allocator].min());
                maxMax = std::max(maxMax, x[allocator, i][allocator].max());
            }
            y[allocator].removeBelow(maxMin);
            y[allocator].removeAbove(maxMax);
        }


        DomainChange propagate(Context ctx) const requires (!parallel) {
            uint32_t n = this->n[ctx];
            int32_t maxFixed = this->maxFixed[ctx];
            uint32_t* notFixed = this->notFixed[ctx];
            DomainChange change = DomainChange::none;
            
            // Update x and get max of min and max values
            int32_t maxMin = maxFixed;
            int32_t maxMax = maxFixed;
            int32_t yMin = y[ctx].min();
            int32_t yMax = y[ctx].max();
            for (uint32_t i = 0; i < n; i++) {
                int32_t min = x[ctx, notFixed[i]][ctx].min();
                int32_t max = x[ctx, notFixed[i]][ctx].max();
                change |= x[ctx, notFixed[i]][ctx].removeAbove(yMax);
                maxMin = std::max(maxMin, min);
                maxMax = std::max(maxMax, max);
                if (min == max || max < yMin) { // Don't process again if fixed or outside the range y
                    std::swap(notFixed[i--], notFixed[--n]);
                    maxFixed = std::max(maxFixed, max);
                }
            }

            // Update y
            change |= y[ctx].removeBelow(maxMin);
            change |= y[ctx].removeAbove(maxMax);

            // y = x_i if x_i is the only variable inside the range of y
            if (n == 1 && maxFixed < yMin) {
                change |= x[ctx, notFixed[0]][ctx].removeBelow(yMin);
            }

            this->n[ctx] = n;
            this->maxFixed[ctx] = maxFixed;
            return change;
        }


        DomainChange propagate(Context ctx) const requires parallel {
            uint32_t n = this->n[ctx];
            int32_t maxFixed = this->maxFixed[ctx];
            uint32_t* notFixed = this->notFixed[ctx];
            DomainChange change = DomainChange::none;

            // Update x and get max of min and max values
            int32_t maxMin = maxFixed;
            int32_t maxMax = maxFixed;
            int32_t yMin = y[ctx].min();
            int32_t yMax = y[ctx].max();
            for (uint32_t b = 0; b < n; b += ctx.item.get_local_range(0)) {
                uint32_t i = b + ctx.item.get_local_id(0);
                uint32_t j = 0;
                bool fixed = false;
                if (i < n) {
                    j = notFixed[i];
                    int32_t min = x[ctx, j][ctx].min();
                    int32_t max = x[ctx, j][ctx].max();
                    maxMin = std::max(maxMin, min);
                    maxMax = std::max(maxMax, max);
                    change |= x[ctx, j][ctx].removeAbove(yMax);
                    if (min == max || max < yMin) {
                        fixed = true;
                        maxFixed = std::max(maxFixed, max);
                    }
                }
                uint32_t nFixed = swapRemove(ctx, notFixed, b, n, j, fixed);
                n -= nFixed;
                b -= nFixed;
            }
            maxFixed = sycl::reduce_over_group(ctx.item.get_group(), maxFixed, sycl::maximum<int32_t>());
            maxMin = sycl::reduce_over_group(ctx.item.get_group(), maxMin, sycl::maximum<int32_t>());
            maxMax = sycl::reduce_over_group(ctx.item.get_group(), maxMax, sycl::maximum<int32_t>());

            if (ctx.item.get_local_id(0) == 0) {
                // Update y
                change |= y[ctx].removeBelow(maxMin);
                change |= y[ctx].removeAbove(maxMax);

                // y = x_i if x_i is the only variable inside the range of y
                if (n == 1 && maxFixed < y[ctx].min()) {
                    change |= x[ctx, notFixed[0]][ctx].removeBelow(yMin);
                }

                this->n[ctx] = n;
                this->maxFixed[ctx] = maxFixed;
            }

            return change;
        }


    private:
        [[no_unique_address]] Y y;
        X x;
        Ptr<uint32_t, Scope::local> notFixed; // Indices of the unfixed variables
        Ref<uint32_t, Scope::state> n; // Number of unfixed variables
        Ref<int32_t, Scope::state> maxFixed; // Max of the unfixed variables
    };


    template<IntVar Y, IntVarPtr X>
    using MaximumSeq = Maximum<Y, X, false>;

}

#endif