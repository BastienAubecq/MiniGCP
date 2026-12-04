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
     * @tparam Output Output pointer type
     * @tparam localLocal Whether to store local data in local memory
     * @tparam localState Whether to store state data in local memory
     */
    template<Decision Decision, IntVarPtr Output, bool localLocal, bool localState>
    class DataStore {
    public:
        Output output;
        uint32_t outputSize;

        DataStore(
            sycl::queue& queue, std::array<std::span<std::byte const>, 3> data, uint32_t temporarySize,
            Output output, uint32_t outputSize, size_t nGroups, uint32_t maxDepth
        ) : output(output), outputSize(outputSize), temporarySize(temporarySize) {
            globalSize = data[0].size();
            localSize = data[1].size();
            stateSize = data[2].size();
            localSize = (localSize + sizeof(DataWord) - 1) / sizeof(DataWord);
            stateSize = (stateSize + sizeof(DataWord) - 1) / sizeof(DataWord);
            stackSize = maxDepth;
            size_t allocLocalSize = localSize * (1 + nGroups);
            size_t allocStateSize = stateSize * (1 + (stackSize + 1) * nGroups);

            int32_t* outputInit = new int32_t[(outputSize + 1) * nGroups];
            for (size_t i = 0; i < nGroups; i++) {
                outputInit[(outputSize + 1) * i + outputSize] = INT32_MAX;
            }

            globalData = globalSize == 0 ? nullptr : sycl::malloc_device<std::byte>(globalSize, queue);
            localData = localSize == 0 ? nullptr : sycl::malloc_device<DataWord>(allocLocalSize, queue);
            stateData = stateSize == 0 ? nullptr : sycl::malloc_device<DataWord>(allocStateSize, queue);
            outputData = sycl::malloc_device<int32_t>((outputSize + 1) * nGroups, queue);
            decisions = sycl::malloc_device<Decision>(stackSize * nGroups, queue);
            tops = sycl::malloc_device<uint32_t>(nGroups, queue);
            if (globalSize > 0) queue.memcpy(globalData, data[0].data(), data[0].size());
            if (localSize > 0) queue.memcpy(localData, data[1].data(), data[1].size());
            if (stateSize > 0) queue.memcpy(stateData, data[2].data(), data[2].size());
            queue.memcpy(outputData, outputInit, sizeof(int32_t) * (outputSize + 1) * nGroups);
            queue.memset(tops, 0, sizeof(uint32_t) * nGroups);
            queue.wait();

            delete[] outputInit;
        }

        void destroy(sycl::queue& queue) const {
            sycl::free(globalData, queue);
            sycl::free(localData, queue);
            sycl::free(stateData, queue);
            sycl::free(outputData, queue);
            sycl::free(decisions, queue);
            sycl::free(tops, queue);
        }

        void invalidate() {
            globalData = nullptr;
            localData = nullptr;
            stateData = nullptr;
            outputData = nullptr;
            decisions = nullptr;
            tops = nullptr;
        }

        
        /**
         * @brief Get solver output
         * @param queue SYCL queue
         * @param nGroups Number of groups
         * @param objective Best objective value
         * @param solution Values of the output variables
         */
        void getOutput(sycl::queue& queue, size_t nGroups, int32_t objective, int32_t* solution) const {
            int32_t* outputData = new int32_t[(outputSize + 1) * nGroups];
            queue.memcpy(outputData, this->outputData, sizeof(int32_t) * (outputSize + 1) * nGroups).wait();
            for (size_t i = 0; i < nGroups; i++) { // Take the solution of the first group that has the best objective
                if (outputData[(outputSize + 1) * i + outputSize] == objective) {
                    std::copy(outputData + (outputSize + 1) * i, outputData + (outputSize + 1) * i + outputSize, solution);
                    break;
                }
            }
            delete[] outputData;
        }

        /**
         * @brief Check whether any group of threads is solving a problem
         * @param queue SYCL queue
         * @param nGroups Number of groups
         */
        bool isSolving(sycl::queue& queue, size_t nGroups) const {
            uint32_t* topsArr = new uint32_t[nGroups];
            queue.memcpy(topsArr, tops, nGroups * sizeof(uint32_t)).wait();
            bool solving = false;
            for (size_t i = 0; i < nGroups; i++) {
                if (topsArr[i] != 0) {
                    solving = true;
                    break;
                }
            }
            delete[] topsArr;
            return solving;
        }


        using LocalMemory = std::tuple<
            sycl::local_accessor<std::byte>,
            sycl::local_accessor<DataWord>,
            sycl::local_accessor<DataWord>
        >;

        /**
         * @brief Get local memory
         */
        LocalMemory getLocalMemory(sycl::handler& handler) const {
            return {
                sycl::local_accessor<std::byte>(temporarySize + 4, handler), // Add 4 bytes for utils
                sycl::local_accessor<DataWord>(localLocal ? localSize : 0, handler),
                sycl::local_accessor<DataWord>(localState ? stateSize : 0, handler)
            };
        }

        /**
         * @brief Get the context of a thread
         * @param item Current threadw const* 
         * @param error Error stream
         * @param local Local memory
         * @return Current context
         */
        Context getContext(sycl::nd_item<1> item, sycl::stream error, LocalMemory local) const {
            return Context(item, error, {
                globalData,
                reinterpret_cast<std::byte*>(localLocal ?
                    std::get<1>(local).get_multi_ptr<sycl::access::decorated::no>().get() :
                    localData + localSize * (1 + item.get_group(0))),
                reinterpret_cast<std::byte*>(localState ?
                    std::get<2>(local).get_multi_ptr<sycl::access::decorated::no>().get() :
                    stateData + stateSize * (1 + item.get_group(0)))
            }, std::get<0>(local).get_multi_ptr<sycl::access::decorated::no>().get() + 4);
        }


        /**
         * @brief Reset local and state data
         * @param ctx Current context
         */
        void reset(Context ctx) const {
            copy(ctx.item, localData, ctx.getData<DataWord, Scope::local>(0), localSize);
            copy(ctx.item, stateData, ctx.getData<DataWord, Scope::state>(0), stateSize);
            tops[ctx.item.get_group(0)] = 1;
        }

        /**
         * @brief Copy local and state data from a source
         * @param ctx Current context
         * @param src The source
         */
        void restore(Context ctx, DataWord const* src) const {
            copy(ctx.item, src, ctx.getData<DataWord, Scope::local>(0), localSize);
            copy(ctx.item, src + localSize, ctx.getData<DataWord, Scope::state>(0), stateSize);
            tops[ctx.item.get_group(0)] = 1;
        }

        /**
         * @brief Copy local and state data to a destination
         * @param ctx Current context
         * @param dst The destination
         */
        void save(Context ctx, DataWord* dst) const {
            copy(ctx.item, ctx.getData<DataWord, Scope::local>(0), dst, localSize);
            copy(ctx.item, ctx.getData<DataWord, Scope::state>(0), dst + localSize, stateSize);
        }

        /**
         * @brief Get the number of words required to store local and state data
         */
        uint32_t getSaveSize() const {
            return localSize + stateSize;
        }

        /**
         * @brief Save data stored in local memory to global memory
         * @param ctx Current context
         */
        void saveLocal(Context ctx) const {
            if (localLocal) {
                copy(ctx.item, ctx.getData<DataWord, Scope::local>(0), localData + localSize * (1 + ctx.item.get_group(0)), localSize);
            }
            if (localState) {
                copy(ctx.item, ctx.getData<DataWord, Scope::state>(0), stateData + stateSize * (1 + ctx.item.get_group(0)), stateSize);
            }
        }

        /**
         * @brief Restore data stored in local memory from global memory
         * @param ctx Current context
         */
        void restoreLocal(Context ctx) const {
            if (localLocal) {
                copy(ctx.item, localData + localSize * (1 + ctx.item.get_group(0)), ctx.getData<DataWord, Scope::local>(0), localSize);
            }
            if (localState) {
                copy(ctx.item, stateData + stateSize * (1 + ctx.item.get_group(0)), ctx.getData<DataWord, Scope::state>(0), stateSize);
            }
        }

    
        /**
         * @brief Push state data and a decision onto the stack
         * @param ctx Current context
         * @param decision The decision
         */
        void push(Context ctx, Decision decision) const {
            uint32_t top = tops[ctx.item.get_group(0)];
            if (top > stackSize) {
                ctx.error << "Stack overflow. This probably means that the search strategy specified an incorrect maximum depth.\n";
                return;
            }
            sycl::group_barrier(ctx.item.get_group());
            uint32_t index = top - 1;
            if (ctx.item.get_local_id(0) == 0) {
                tops[ctx.item.get_group(0)] = top + 1;
                decisions[ctx.item.get_group_range(0) * index + ctx.item.get_group(0)] = decision;
            }
            DataWord* frame = stateData + stateSize * (1 + ctx.item.get_group_range(0) * (1 + index) + ctx.item.get_group(0));
            copy(ctx.item, ctx.getData<DataWord, Scope::state>(0), frame, stateSize);
        }

        /**
         * @brief Pop state data and a decision from the stack
         * @param ctx Current context
         * @return The decision if the pop succeeded
         */
        std::optional<Decision> pop(Context ctx) const {
            uint32_t top = tops[ctx.item.get_group(0)] - 1;
            sycl::group_barrier(ctx.item.get_group());
            if (ctx.item.get_local_id(0) == 0) {
                tops[ctx.item.get_group(0)] = top;
            }
            if (top == 0) {
                sycl::group_barrier(ctx.item.get_group());
                return {};
            }
            uint32_t index = top - 1;
            DataWord* frame = stateData + stateSize * (1 + ctx.item.get_group_range(0) * (1 + index) + ctx.item.get_group(0));
            copy(ctx.item, frame, ctx.getData<DataWord, Scope::state>(0), stateSize);
            return decisions[ctx.item.get_group_range(0) * index + ctx.item.get_group(0)];
        }

        /**
         * @brief Check whether a group of threads is solving a problem
         * @param i Index of the group
         */
        bool isSolving(uint32_t i) const {
            return tops[i] != 0;
        }

        /**
         * @brief Set the current group's best solution
         * @param ctx Current context
         * @param objective Objective value
         */
        void solution(Context ctx, int32_t objective) const {
            for (uint32_t i = ctx.item.get_local_id(0); i < outputSize; i += ctx.item.get_local_range(0)) {
                outputData[(outputSize + 1) * ctx.item.get_group(0) + i] = output[ctx, i][ctx].min();
            }
            if (ctx.item.get_local_id(0) == 0) {
                outputData[(outputSize + 1) * ctx.item.get_group(0) + outputSize] = objective;
            }
            sycl::group_barrier(ctx.item.get_group());
        }


        /*void print(Context ctx) const {
            sycl::group_barrier(ctx.item.get_group());
            if (ctx.item.get_local_id(0) == 0) {
                printf("--- State ---\n");
                for (uint32_t i = 0; i < outputSize; i++) {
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
        uint32_t stackSize;
        uint32_t temporarySize;
        std::byte* globalData;
        DataWord* localData;
        DataWord* stateData; // Stacks of states
        int32_t* outputData; // Values of the output variables
        Decision* decisions; // Stack of decisions
        uint32_t* tops; // Top of the stacks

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