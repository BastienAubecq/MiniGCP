#ifndef MINIGCP_MODEL
#define MINIGCP_MODEL

#include "MiniGCP/model/Allocator.hpp"
#include "MiniGCP/model/Constraints.hpp"
#include "MiniGCP/search/SearchStrategy.hpp"
#include "MiniGCP/state/IntVar.hpp"
#include "MiniGCP/state/Objective.hpp"

namespace cp {

    /**
     * @brief Constraint programming model
     */
    template<Objective Objective, SearchStrategy Strategy, IntVarPtr Variables, Constraint... Constraint>
    struct Model {
        Allocator allocator;
        Constraints<Constraint...> constraints;
        Objective objective;
        Strategy strategy;
        Variables variables; // Decision variables
        uint32_t n; // Number of decision variables
    };

}

#endif