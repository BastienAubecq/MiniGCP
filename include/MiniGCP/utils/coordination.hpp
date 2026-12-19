#ifndef MINIGCP_COORDINATION
#define MINIGCP_COORDINATION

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
    inline uint32_t argmin(Context ctx, T value, uint32_t index) {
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
    inline uint32_t argmax(Context ctx, T value, uint32_t index) {
        T maxValue = sycl::reduce_over_group(ctx.item.get_group(), value, sycl::maximum<T>());
        uint32_t candidate = value == maxValue ? index : std::numeric_limits<uint32_t>::max();
        return sycl::reduce_over_group(ctx.item.get_group(), candidate, sycl::minimum<uint32_t>());
    }


    /**
     * @brief Broadcast a value from any thread that provides one to a group of threads
     * @tparam T Type of the value
     * @param ctx Current context
     * @param value Current thread's value if it provides one
     * @param tmp Temporary storage of size 1
     * @return The broadcasted value if any thread provides a value
     */
    template<typename T>
    inline std::optional<T> consensus(Context ctx, std::optional<T> value, T* tmp) {
        if (value) *tmp = *value;
        if (!sycl::any_of_group(ctx.item.get_group(), value.has_value())) return {};
        T broadcasted = *tmp;
        sycl::group_barrier(ctx.item.get_group());
        return broadcasted;
    }


    /**
     * @brief Remove some values in a reversible list by swapping them with values at the end
     * @param ctx Current context
     * @param list The list
     * @param index Index of the first thread's value
     * @param size Current size of the list
     * @param value Current thread's value
     * @param swap Whether the current thread's value must be swapped
     * @return Number of values that were swapped
     */
    template<typename T>
    inline uint32_t swapRemove(Context ctx, T* list, uint32_t index, uint32_t size, T value, bool swap) {
        uint32_t nBefore = sycl::inclusive_scan_over_group(ctx.item.get_group(), static_cast<uint32_t>(swap), sycl::plus<uint32_t>());
        uint32_t nTotal = sycl::group_broadcast(ctx.item.get_group(), nBefore, ctx.item.get_local_range(0) - 1);
        uint32_t i = index + ctx.item.get_local_id(0);
        if (i < size) {
            uint32_t dst;
            if (swap) {
                uint32_t batchEnd = index + ctx.item.get_local_range(0);
                dst = size - nBefore;
                if (dst >= batchEnd) list[batchEnd - nTotal + nBefore - 1] = list[dst];
            }
            else dst = i - nBefore;
            list[dst] = value;
        }
        return nTotal;
    }

}

#endif