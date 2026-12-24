#ifndef MINIGCP_DECISION
#define MINIGCP_DECISION

#include <concepts>
#include "MiniGCP/solver/Context.hpp"

namespace cp {

    /**
     * @brief Branches from a node to its children
     */
    template<typename T>
    concept Branches = requires(T branches, Context ctx) {
        /**
         * @brief Move from the parent to the left child
         * @param ctx Current context
         */
        { branches.left(ctx) } -> std::same_as<void>;

        /**
         * @brief Move from the parent to the right child
         * @param ctx Current context
         */
        { branches.right(ctx) } -> std::same_as<void>;
    };

}

#endif