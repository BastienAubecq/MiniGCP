#ifndef MINIGCP_UTILS
#define MINIGCP_UTILS

#include <cstdint>
#include <limits>
#include <optional>
#include "sycl/sycl.hpp"
#include "MiniGCP/solver/Context.hpp"

namespace cp {

    /**
     * @brief Argmin reduction over a group of threads
     * @tparam T Type of the value
     * @param ctx Current context
     * @param value Current thread's value
     * @param index Index of the value
     * @return Index of the minimum value in the group
     */
    template<typename T>
    inline uint32_t groupArgmin(Context ctx, T value, uint32_t index) {
        T minValue = sycl::reduce_over_group(ctx.item.get_group(), value, sycl::minimum<T>());
        uint32_t candidate = value == minValue ? index : std::numeric_limits<uint32_t>::max();
        return sycl::reduce_over_group(ctx.item.get_group(), candidate, sycl::minimum<uint32_t>());
    }

    /**
     * @brief Argmax reduction over a group of threads
     * @tparam T Type of the value
     * @param ctx Current context
     * @param value Current thread's value
     * @param index Index of the value
     * @return Index of the maximum value in the group
     */
    template<typename T>
    inline uint32_t groupArgmax(Context ctx, T value, uint32_t index) {
        T maxValue = sycl::reduce_over_group(ctx.item.get_group(), value, sycl::maximum<T>());
        uint32_t candidate = value == maxValue ? index : std::numeric_limits<uint32_t>::max();
        return sycl::reduce_over_group(ctx.item.get_group(), candidate, sycl::minimum<uint32_t>());
    }


    /**
     * @brief Broadcast a value from any thread that provides one to a group of threads
     * @param ctx Current context
     * @param value Current thread's value if it provides one.
     * @return The broadcasted value if any thread provides a value
     */
    inline std::optional<int32_t> groupBroadcastAny(Context ctx, std::optional<int32_t> value) {
        int32_t* shared = ctx.getTemporary<int32_t>() - 1;
        if (value) *shared = *value;
        if (!sycl::any_of_group(ctx.item.get_group(), value.has_value())) return {};
        int32_t broadcasted = *shared;
        sycl::group_barrier(ctx.item.get_group());
        return broadcasted;
    }

}

#endif