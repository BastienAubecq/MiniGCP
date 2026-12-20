#ifndef MINIGCP_SEQUENTIAL
#define MINIGCP_SEQUENTIAL

#include <tuple>
#include "MiniGCP/search/SearchStrategy.hpp"
#include "MiniGCP/solver/Context.hpp"

namespace cp {

    /**
     * @brief Search strategy : return the decision from the first strategy that returns one
     * @tparam Strategy Types of the strategies
     */
    template<SearchStrategy... Strategy>
    class Sequential {
    public:
        Sequential(Strategy... strategies) : strategies(strategies...) {}

        auto split(Context ctx) const {
            return std::apply([=](Strategy... strategy) {
                return split(ctx, strategy...);
            }, strategies);
        }

        uint32_t maxDepth() const {
            return std::apply([=](Strategy... strategy) {
                return (strategy.maxDepth() + ...);
            }, strategies);
        }
    
    private:
        std::tuple<Strategy...> strategies;
        
        static auto split(Context ctx, SearchStrategy auto strategy) {
            return strategy.split(ctx);
        }

        static auto split(Context ctx, SearchStrategy auto strategy, SearchStrategy auto... other) {
            auto d = strategy.split(ctx);
            if (d) return d;
            return split(ctx, other...);
        }
    };

}

#endif