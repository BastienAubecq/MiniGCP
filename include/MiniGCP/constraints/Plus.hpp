#ifndef MINIGCP_PLUS
#define MINIGCP_PLUS

#include <tuple>
#include "MiniGCP/model/Allocator.hpp"
#include "MiniGCP/solver/Context.hpp"
#include "MiniGCP/state/DomainChange.hpp"
#include "MiniGCP/state/IntVar.hpp"

namespace cp {

    /**
     * @brief Constraint : $y = \sum_i x_i$.
     * Bound consistency.
     * @tparam Y Type of y
     * @tparam X Types of x
     */
    template<IntVar Y, IntVar... X>
    class Plus {
    public:
        constexpr static bool parallel = false;

        Plus(Y y, X... x) : y(y), x(x...) {}

        DomainChange propagate(Context ctx) const {
            Y y = this->y;
            return std::apply([=](X... x) {
                int32_t sumMin = (x[ctx].min() + ...);
                int32_t sumMax = (x[ctx].max() + ...);
                DomainChange change = y[ctx].removeBelow(sumMin) | y[ctx].removeAbove(sumMax);
                sumMin -= y[ctx].max();
                sumMax -= y[ctx].min();
                auto update = [=](IntVar auto x) {
                    int32_t min = x[ctx].min();
                    int32_t max = x[ctx].max();
                    return x[ctx].removeBelow(-(sumMax - max)) | x[ctx].removeAbove(-(sumMin - min));
                };
                return change | (update(x) | ...);
            }, x);
        }

    private:
        [[no_unique_address]] Y y;
        std::tuple<X...> x;
    };

}

#endif