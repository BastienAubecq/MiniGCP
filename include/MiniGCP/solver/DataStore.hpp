#ifndef MINIGCP_DATA_STORE
#define MINIGCP_DATA_STORE

#include <cstdint>
#include <span>
#include <array>
#include <algorithm>
#include <optional>
#include <stdexcept>
#include "sycl/sycl.hpp"
#include "MiniGCP/search/Decision.hpp"
#include "MiniGCP/search/SearchLimit.hpp"
#include "MiniGCP/search/SearchStatistics.hpp"
#include "MiniGCP/solver/Context.hpp"

namespace cp {

    /**
     * @brief Type of a data word
     */
    using DataWord = sycl::vec<uint32_t, 4>;


    /**
     * @brief Device-side data
     * @tparam Decision Decision type
     * @tparam Variables Variables pointer type
     * @tparam localLocal Whether to store local data in local memory
     * @tparam localState Whether to store state data in local memory
     * @tparam localTemporary Whether to store temporary data in local memory
     */
    template<Decision Decision, IntVarPtr Variables, bool localLocal, bool localState, bool localTemporary>
    class DataStore {
    public:
        Variables variables;
        uint32_t n;

        DataStore(Variables variables, uint32_t n) :
            variables(variables), n(n) {}

        void initialize(
            sycl::queue& queue, std::array<std::span<std::byte const>, 3> data, uint32_t temporarySize,
            size_t nGroups, uint32_t nLocals, uint32_t nStates
        ) {
            this->temporarySize = temporarySize;
            globalSize = data[0].size();
            localSize = data[1].size();
            stateSize = data[2].size();
            localSize = (localSize + sizeof(DataWord) - 1) / sizeof(DataWord);
            stateSize = (stateSize + sizeof(DataWord) - 1) / sizeof(DataWord);
            size_t allocLocalSize = localSize * (1 + nGroups + nLocals);
            size_t allocStateSize = stateSize * (1 + nGroups + nStates);

            int32_t* outputInit = new int32_t[(n + 1) * nGroups];
            for (size_t i = 0; i < nGroups; i++) {
                outputInit[(n + 1) * i + n] = INT32_MAX;
            }

            globalData = globalSize == 0 ? nullptr : sycl::malloc_device<std::byte>(globalSize, queue);
            localData = localSize == 0 ? nullptr : sycl::malloc_device<DataWord>(allocLocalSize, queue);
            stateData = stateSize == 0 ? nullptr : sycl::malloc_device<DataWord>(allocStateSize, queue);
            temporaryData = temporarySize == 0 || localTemporary ? nullptr : sycl::malloc_device<std::byte>(temporarySize, queue);
            outputData = sycl::malloc_device<int32_t>((n + 1) * nGroups, queue);
            active = sycl::malloc_device<bool>(nGroups, queue);
            if (globalSize > 0) queue.memcpy(globalData, data[0].data(), data[0].size());
            if (localSize > 0) queue.memcpy(localData, data[1].data(), data[1].size());
            if (stateSize > 0) queue.memcpy(stateData, data[2].data(), data[2].size());
            queue.memcpy(outputData, outputInit, sizeof(int32_t) * (n + 1) * nGroups);
            queue.memset(active, 0, nGroups * sizeof(bool));
            queue.wait();

            delete[] outputInit;
        }

        void destroy(sycl::queue& queue) const {
            sycl::free(globalData, queue);
            sycl::free(localData, queue);
            sycl::free(stateData, queue);
            sycl::free(outputData, queue);
        }

        void invalidate() {
            globalData = nullptr;
            localData = nullptr;
            stateData = nullptr;
            outputData = nullptr;
        }

        
        /**
         * @brief Get solver output
         * @param queue SYCL queue
         * @param nGroups Number of groups
         * @param objective Best objective value
         * @param solution Values of the output variables
         */
        void getOutput(sycl::queue& queue, size_t nGroups, int32_t objective, int32_t* solution) const {
            int32_t* outputData = new int32_t[(n + 1) * nGroups];
            queue.memcpy(outputData, this->outputData, sizeof(int32_t) * (n + 1) * nGroups).wait();
            for (size_t i = 0; i < nGroups; i++) { // Take the solution of the first group that has the best objective
                if (outputData[(n + 1) * i + n] == objective) {
                    std::copy(outputData + (n + 1) * i, outputData + (n + 1) * i + n, solution);
                    break;
                }
            }
            delete[] outputData;
        }


        using LocalMemory = std::tuple<
            sycl::local_accessor<DataWord>,
            sycl::local_accessor<DataWord>,
            sycl::local_accessor<std::byte>
        >;

        /**
         * @brief Get local memory
         */
        LocalMemory getLocalMemory(sycl::handler& handler) const {
            return {
                sycl::local_accessor<DataWord>(localLocal ? localSize : 0, handler),
                sycl::local_accessor<DataWord>(localState ? stateSize : 0, handler),
                sycl::local_accessor<std::byte>(localTemporary ? temporarySize : 0, handler)
            };
        }

        /**
         * @brief Get the context of a thread
         * @param item Current threadw const* 
         * @param error Error stream
         * @param local Local memory
         * @return Current context
         */
        Context getContext(sycl::nd_item<1> item, sycl::stream error, LocalMemory accessors) const {
            std::byte* local = reinterpret_cast<std::byte*>(localLocal ?
                std::get<0>(accessors).get_multi_ptr<sycl::access::decorated::no>().get() :
                localData + localSize * (1 + item.get_group(0)));
            std::byte* state = reinterpret_cast<std::byte*>(localState ?
                std::get<1>(accessors).get_multi_ptr<sycl::access::decorated::no>().get() :
                stateData + stateSize * (1 + item.get_group(0)));
            std::byte* temporary = localTemporary ?
                std::get<2>(accessors).get_multi_ptr<sycl::access::decorated::no>().get() :
                temporaryData;
            return Context(item, error, { globalData, local, state }, temporary);
        }


        /**
         * @brief Reset local and state data to root data
         * @param ctx Current context
         */
        void reset(Context ctx) const {
            copy(ctx.item, localData, ctx.getData<DataWord, Scope::local>(0), localSize);
            copy(ctx.item, stateData, ctx.getData<DataWord, Scope::state>(0), stateSize);
        }

        /**
         * @brief Save local data at an index
         * @param ctx Current context
         * @param index The index
         */
        void saveLocal(Context ctx, uint32_t index) {
            size_t i = index + 1 + ctx.item.get_group_range(0);
            copy(ctx.item, ctx.getData<DataWord, Scope::local>(0), localData + localSize * i, localSize);
        }

        /**
         * @brief Save state data at an index
         * @param ctx Current context
         * @param index The index
         */
        void saveState(Context ctx, uint32_t index) {
            size_t i = index + 1 + ctx.item.get_group_range(0);
            copy(ctx.item, ctx.getData<DataWord, Scope::state>(0), stateData + stateSize * i, stateSize);
        }

        /**
         * @brief Restore local data at an index
         * @param ctx Current context
         * @param index The index
         */
        void restoreLocal(Context ctx, uint32_t index) {
            size_t i = index + 1 + ctx.item.get_group_range(0);
            copy(ctx.item, localData + localSize * i, ctx.getData<DataWord, Scope::local>(0), localSize);
        }

        /**
         * @brief Restore state data at an index
         * @param ctx Current context
         * @param index The index
         */
        void restoreState(Context ctx, uint32_t index) {
            size_t i = index + 1 + ctx.item.get_group_range(0);
            copy(ctx.item, stateData + stateSize * i, ctx.getData<DataWord, Scope::state>(0), stateSize);
        }

        /**
         * @brief Save data stored in local memory to global memory
         * @param ctx Current context
         */
        void save(Context ctx) const {
            size_t i = 1 + ctx.item.get_group(0);
            if (localLocal) copy(ctx.item, ctx.getData<DataWord, Scope::local>(0), localData + localSize * i, localSize);
            if (localState) copy(ctx.item, ctx.getData<DataWord, Scope::state>(0), stateData + stateSize * i, stateSize);
        }

        /**
         * @brief Restore data stored in local memory from global memory
         * @param ctx Current context
         */
        void restore(Context ctx) const {
            size_t i = 1 + ctx.item.get_group(0);
            if (localLocal) copy(ctx.item, localData + localSize * i, ctx.getData<DataWord, Scope::local>(0), localSize);
            if (localState) copy(ctx.item, stateData + stateSize * i, ctx.getData<DataWord, Scope::state>(0), stateSize);
        }

        /**
         * @brief Check whether the current group is active
         * @param ctx Current context
         * @return Whether the group is active
         */
        bool isActive(Context ctx) const {
            return active[ctx.item.get_group(0)];
        }

        /**
         * @brief Specify whether the current group is active
         * @param ctx Current context
         * @param a Whether the group is active
         */
        void setActive(Context ctx, bool a) const {
            active[ctx.item.get_group(0)] = a;
        }


        /**
         * @brief Set the current group's best solution
         * @param ctx Current context
         * @param objective Objective value
         */
        void solution(Context ctx, int32_t objective) const {
            for (uint32_t i = ctx.item.get_local_id(0); i < n; i += ctx.item.get_local_range(0)) {
                outputData[(n + 1) * ctx.item.get_group(0) + i] = variables[ctx, i][ctx].min();
            }
            if (ctx.item.get_local_id(0) == 0) {
                outputData[(n + 1) * ctx.item.get_group(0) + n] = objective;
            }
            sycl::group_barrier(ctx.item.get_group());
        }


        /*void print(Context ctx) const {
            sycl::group_barrier(ctx.item.get_group());
            if (ctx.item.get_local_id(0) == 0) {
                printf("--- State ---\n");
                for (uint32_t i = 0; i < n; i++) {
                    ctx[ctx[output][i]].print();
                }
                printf("--- End State ---\n");
            }
            sycl::group_barrier(ctx.item.get_group());
        }*/


    private:
        uint32_t globalSize;
        uint32_t localSize;
        uint32_t stateSize;
        uint32_t temporarySize;
        std::byte* globalData;
        DataWord* localData;
        DataWord* stateData;
        std::byte* temporaryData;
        int32_t* outputData;
        bool* active;

        /**
         * @brief Copy some data from a source to a destination with a group of threads.
         * @param item Current thread
         * @param src The source
         * @param dst The destination
         * @param size Number of words to copy
         */
        void copy(sycl::nd_item<1> item, DataWord const* src, DataWord* dst, uint32_t size) const {
            for (uint32_t i = item.get_local_id(0); i < size; i += item.get_local_range(0)) {
                dst[i] = src[i];
            }
            sycl::group_barrier(item.get_group());
        }
    };

}

#endif