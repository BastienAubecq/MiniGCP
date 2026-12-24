#ifndef MINIGCP_SEQUENTIAL
#define MINIGCP_SEQUENTIAL

#include <tuple>
#include "MiniGCP/search/Branching.hpp"
#include "MiniGCP/solver/Context.hpp"

namespace cp {

    /**
     * @brief Branching : return the branches from the first branching that returns any
     * @tparam Branchings Branchings
     */
    template<Branching... Branchings>
    class Sequential {
    public:
        Sequential(Branchings... branchings) : branchings(branchings...) {}

        auto branch(Context ctx) const {
            return std::apply([=](Branchings... branching) {
                return branch(ctx, branching...);
            }, branchings);
        }

        uint32_t maxDepth() const {
            return std::apply([=](Branchings... branching) {
                return (branching.maxDepth() + ...);
            }, branchings);
        }
    
    private:
        std::tuple<Branchings...> branchings;
        
        static auto branch(Context ctx, Branching auto branching) {
            return branching.branch(ctx);
        }

        static auto branch(Context ctx, Branching auto branching, Branching auto... other) {
            auto d = branching.branch(ctx);
            if (d) return d;
            return branch(ctx, other...);
        }
    };

}

#endif