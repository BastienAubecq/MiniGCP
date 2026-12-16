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
     * @param value Current thread's value if it provides one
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


    /**
     * @brief Write the values provided by the threads in contiguous locations in an array.
     * Move the overridden values forward in the array to the locations corresponding to the threads that provided a value.
     * @param ctx Current context
     * @param array The array
     * @param dst Index of the first destination location.
     * @param src Index of the location corresponding to the first thread.
     * [src] must be greater than [dst].
     * @param value Current thread's value
     * @param swap Whether the current thread's value must be swapped
     * @return Number of values that were swapped
     */
    template<typename T>
    inline uint32_t groupSwap(Context ctx, T* array, uint32_t dst, uint32_t src, T value, bool swap) {
        uint32_t i = src + ctx.item.get_local_id(0);
        uint32_t nBefore = sycl::exclusive_scan_over_group(ctx.item.get_group(), static_cast<uint32_t>(swap), sycl::plus<uint32_t>());
        uint32_t nTotal = sycl::group_broadcast(ctx.item.get_group(), nBefore + static_cast<uint32_t>(swap), ctx.item.get_local_range(0) - 1);
        uint32_t swapIdx = dst + nBefore;
        uint32_t swapEnd = dst + nTotal;
        if (i < swapEnd) {
            if (swap) {
                T x = array[swapIdx];
                array[swapIdx] = value;
                if (swapIdx < src) array[swapEnd - 1 - ctx.item.get_local_id(0)] = x;
            }
            else array[swapEnd - 1 - ctx.item.get_local_id(0) + nBefore - std::min(nBefore, src - dst)] = value;
        }
        sycl::group_barrier(ctx.item.get_group());
        if (swap && i >= swapEnd) {
            array[i] = array[swapIdx];
            array[swapIdx] = value;
        }
        return nTotal;
    }

}

#endif