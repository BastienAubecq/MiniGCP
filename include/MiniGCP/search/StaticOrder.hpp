#ifndef MINIGCP_STATIC_ORDER
#define MINIGCP_STATIC_ORDER

#include "MiniGCP/model/Allocator.hpp"
#include "MiniGCP/search/FixRemove.hpp"
#include "MiniGCP/state/IntVar.hpp"
#include "MiniGCP/utils/coordination.hpp"

namespace cp {

    /**
     * @brief Search strategy :
     * Select the first variable with a non-empty domain.
     * Fix the variable to its minimum value in the left branch.
     * Remove that value in the right branch.
     * @tparam T Type of the variable pointer
     */
    template<IntVarPtr T>
    class StaticOrder {
    public:
        StaticOrder(T variables, uint32_t n) : variables(variables), n(n) {}

        std::optional<FixRemove<IntVarIn<T>>> split(Context ctx) const {
            uint32_t firstIndex = -1;
            for (uint32_t i = ctx.item.get_local_id(0); i < n; i += ctx.item.get_local_range(0)) {
                if (!variables[ctx, i][ctx].value()) {
                    firstIndex = i;
                    break;
                }
            }
            firstIndex = sycl::reduce_over_group(ctx.item.get_group(), firstIndex, sycl::minimum<uint32_t>());
            if (firstIndex == -1) return {};
            IntVarIn<T> firstVar = variables[ctx, firstIndex];
            return FixRemove(firstVar, firstVar[ctx].min());
        }

        uint32_t maxDepth() const {
            return n;
        }
        
    private:
        T variables;
        uint32_t n;
    };

}

#endif