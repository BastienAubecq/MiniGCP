#ifndef MINIGCP_CONSTRAINTS
#define MINIGCP_CONSTRAINTS

#include <cstdint>
#include <vector>
#include <span>
#include <tuple>
#include <concepts>
#include <stdexcept>
#include "MiniGCP/constraints/Constraint.hpp"

namespace cp {

    /**
     * @brief Constraints of a constraint programming model
     * @tparam Constraint Types of constraints used in the model.
     */
    template<Constraint... Constraint>
    class Constraints {
    public:
        /**
         * @brief Add a constraint to the model
         * @tparam T Type of the constraint
         * @param constraint The constraint
         */
        template<typename T> requires (std::same_as<T, Constraint> || ...)
        void add(T constraint) {
            std::vector<T>& c = std::get<std::vector<T>>(constraints);
            if (c.size() + 1 > UINT32_MAX) {
                throw std::range_error("Allocated size exceeds 32-bit integer range");
            }
            c.push_back(constraint);
        }

        /**
         * @brief Get the constraints
         */
        std::tuple<std::span<const Constraint>...> get() const {
            if (((std::get<std::vector<Constraint>>(constraints).size() == 0) || ...)) {
                throw std::range_error("Empty constraint list. Remove unused constraint types from the model declaration.");
            }
            return std::make_tuple(std::span(std::get<std::vector<Constraint>>(constraints))...);
        }

    private:
        std::tuple<std::vector<Constraint>...> constraints; // A vector of constraints per constraint type
    };

}

#endif