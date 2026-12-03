#ifndef MINIGCP_MODEL
#define MINIGCP_MODEL

#include "MiniGCP/model/Allocator.hpp"
#include "MiniGCP/model/Constraints.hpp"
#include "MiniGCP/state/IntVar.hpp"
#include "MiniGCP/state/Objective.hpp"

namespace cp {

    /**
     * @brief Constraint programming model
     */
    template<Objective Objective, IntVarPtr Output, Constraint... Constraint>
    class Model {
    public:
        Allocator allocator;
        Constraints<Constraint...> constraints;
        Objective objective;
        Output output;
        uint32_t outputSize;
    };

}

#endif