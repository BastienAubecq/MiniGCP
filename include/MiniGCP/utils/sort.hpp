#ifndef MINIGCP_SORT
#define MINIGCP_SORT

#include <utility>
#include <concepts>
#include "MiniGCP/solver/Context.hpp"

namespace cp {

    /**
     * @brief Sort an array with a group of threads
     * @param array The array
     * @param n Number of elements in the array
     */
    template<typename T>
    inline void sort(Context ctx, T* array, uint32_t n) {
        for (uint32_t h = 1; h < n; h <<= 1) {
            // First bitonic merge step + reverse every other sequence
            uint32_t k = h << 1;
            for (uint32_t p = ctx.item.get_local_id(0);; p += ctx.item.get_local_range(0)) {
                uint32_t a = ((p & ~(h - 1)) << 1);
                if (a + h >= n) break;
                a |= (p & (h - 1));
                uint32_t b = a ^ (k - 1);
                if (b < n && array[b] < array[a]) std::swap(array[a], array[b]);
            }
            sycl::group_barrier(ctx.item.get_group());

            // Next bitonic merge steps with only increasing sequences
            for (uint32_t j = h >> 1; j > 0; j >>= 1) {
                for (uint32_t p = ctx.item.get_local_id(0);; p += ctx.item.get_local_range(0)) {
                    uint32_t a = ((p & ~(j - 1)) << 1) | (p & (j - 1));
                    uint32_t b = a | j;
                    if (b >= n) break;
                    if (array[b] < array[a]) std::swap(array[a], array[b]);
                }
                sycl::group_barrier(ctx.item.get_group());
            }
        }
    }

}

#endif