# MiniGCP

MiniGCP is a generic, header-only, C++23 constraint programming solver that can be executed on any CPU or GPU using [SYCL](https://www.khronos.org/sycl/).

## Dependencies

- A SYCL compiler, for example [AdaptiveCpp](https://github.com/AdaptiveCpp/AdaptiveCpp) or [DPC++](https://www.intel.com/content/www/us/en/developer/tools/oneapi/dpc-compiler.html).
- [CMake](https://cmake.org/) to compile the examples and tests.
- [Catch2](https://github.com/catchorg/Catch2) for the tests.

## Examples and tests

Build and run the examples :
```bash
mkdir examples/build
cd examples/build
cmake ..
make
./<NAME_OF_THE_EXAMPLE>
```

Build and run the tests :
```bash
mkdir tests/build
cd tests/build
cmake ..
make
ctest
```

By default, the examples and tests are compiled with AdaptiveCpp (`acpp`) and target a GPU. Another compiler can be specified when building them, for example `cmake .. -DCMAKE_CXX_COMPILER=icpx -DCMAKE_CXX_FLAGS=-fsycl` for DPC++. Another target device can be selected by specifying a different selector in `examples/*.cpp` and `tests/utils.hpp`, for example by replacing `sycl::gpu_selector_v` with `sycl::cpu_selector_v` for a CPU.

## Using the solver

Here's an example that uses MiniGCP to solve the [N-Queens](https://www.csplib.org/Problems/prob054/) problem. It can be compiled and run with `acpp --std=c++23 -O3 -Iinclude nqueens.cpp -o nqueens && ./nqueens`.

```cpp
#include <iostream>
#include "MiniGCP.hpp"

using namespace cp;

int main() {
    uint32_t n = 12;

    // 1) Declare the constraint types used in the model
    Constraints<
        AllDifferentFWC<IntBitsetPtr>,
        AllDifferentFWC<AddVec<IntBitsetPtr, Range>>,
        AllDifferentFWC<AddVec<NegVec<IntBitsetPtr>, Range>>
    > constraints;

    // 2) Allocate variables
    Allocator allocator;
    IntBitsetPtr queens(allocator, n, n);

    // 3) Specify the constraints
    constraints.add(AllDifferentFWC(allocator, queens, n));
    constraints.add(AllDifferentFWC(allocator, queens + Range(), n));
    constraints.add(AllDifferentFWC(allocator, -queens + Range(), n));

    // 4) Create the solver
    Model model(allocator, constraints, Satisfaction(), queens, n);
    FirstFail strategy(model.variables, model.n);
    DeviceParams<96> params(sycl::gpu_selector_v, 568);
    EPSSolver solver(model, strategy, params, 10000);

    // 5) Solve the problem
    solver.solve(noLimit, solutionLimit(1000));
    for (uint32_t i = 0; i < n; i++) {
        std::cout << "Queen " << i << " on (" << i << ", " << solver.getSolution()[i] << ")\n";
    }
}
```

First, the types of constraints to be used and the variables on which they operate are declared with the [`Constraints`](./include/MiniGCP/model/Constraints.hpp) object. This allows the compiler to specialize the solver for those specific constraints. In MiniGCP, genericity always comes from templates rather than virtual functions, since the latter are more costly and can't be used in SYCL device code. The N-Queens problem can be modelled with 3 _AllDifferent_ constraints. The [forward checking](https://minicp.org/_downloads/4fac40b583935b818393e4e52b0b8f60/05-alldifferent.pdf) (FWC) algorithm is used, which consists in removing a value from the domains of all unfixed variables when a variable is fixed to that value. The first constraint ensures that the columns assigned to each queen are all different. The other two ensure that the diagonals of each queen are all different in both orientations. The first constraint operates on an array of bitset variables $q_i$ (`IntBitsetPtr`). The other two operate on $q_i + i$ and $-q_i + i$, which identify both diagonals. `Range` behaves like an array of integers containing $i$ at index $i$. This is a small optimization compared to explicitly storing the indices from $0$ to $n$ in an array, which could've been done with the [`Ptr`](./include/MiniGCP/state/Ptr.hpp) type. `NegVec` and `AddVec` are views that respectively negate an array and add two arrays together. An alternative way to model the N-Queens problem would be to use binary `NotEqual<IntBitset, IntBitset>` and `NotEqual<Add<IntBitset, int32_t>, Add<IntBitset, int32_t>>` constraints, which operate on individual variables. This is equivalent but less efficient than using global _AllDifferent_ constraints.

Secondly, an array of $n$ bitset variables, each with $n$ possible values, is allocated. [Allocator](./include/MiniGCP/model/Allocator.hpp) contains the variables and any other data required to solve the problem. For the N-Queens problem, [`IntBitset`](./include/MiniGCP/state/IntBitset.hpp) is used so that the _AllDifferent_ constraints can remove individual values anywhere in the domain of the variables. The solver also supports [`IntInterval`](./include/MiniGCP/state/IntInterval.hpp), which contains only the minimum and maximum values of the variable, and [`Bool`](./include/MiniGCP/state/Bool.hpp) for variables that can only be 0 or 1.

Thirdly, the model's constraints are specified. Only types that were declared in the first step can be used here.

Then, the solver is created. Here, [`EPSSolver`](./include/MiniGCP/solver/EPSSolver.hpp) is used, which decomposes the problem into many independent subproblems and solves them simultaneously using many threads. The solver takes as arguments a model, a search strategy, some device-related parameters, and some solver-specific parameters. [`Model`](./include/MiniGCP/model/Model.hpp) is a struct that contains the constraints, the allocator, the type of problem (satisfaction or optimization with an objective variable), and the decision variables. The search strategy defines how the search space is split at each node. The [`FirstFail`](./include/MiniGCP/search/FirstFail.hpp) strategy is used, which chooses the unfixed variable with the smallest domain, fixes it to its minimum value on the left side, and removes that value on the right side. The device parameters specify the use of a GPU with 568 groups of 96 threads. Each group can solve one subproblem at a time. The 96 threads in each group are used to parallelize the filtering process within each node. The last argument specifies that 10000 problems should be generated.

Finally, the problem is solved and the last solution found is printed. For an optimization problem, this would be the optimal solution. Two limits are specified. The first is the limit after which the search stops. `noLimit` is used to fully explore the search tree and find all solutions. The second one specifies the interval at which the solver pauses to print some statistics showing its progress. `solutionLimit(1000)` prints statistics after every 1000 solutions found.

Here's one possible output. The statistics and final solution are expected to differ from one run to another since the N-Queens problem has many solutions and the solver is multi-threaded. To obtain deterministic results for testing or debugging purposes, or to solve the problem using a single CPU thread, [`DFSSolver`](./include/MiniGCP/solver/DFSSolver.hpp) can be used.

```
[0.119] 9999 nodes, 0 solutions, 0 failures, 0/0/10000 subproblems, objective = 2147483647, stage 1
[0.12] 28587 nodes, 1073 solutions, 8323 failures, 835/1403/10000 subproblems, objective = 0, stage 1
[0.12] 43748 nodes, 2137 solutions, 15281 failures, 1729/2297/10000 subproblems, objective = 0, stage 1
[0.121] 59348 nodes, 3184 solutions, 22501 failures, 2646/3214/10000 subproblems, objective = 0, stage 1
[0.121] 78128 nodes, 4256 solutions, 31350 failures, 3731/4299/10000 subproblems, objective = 0, stage 1
[0.122] 93236 nodes, 5323 solutions, 38137 failures, 4471/5039/10000 subproblems, objective = 0, stage 1
[0.122] 106943 nodes, 6394 solutions, 44184 failures, 4993/5561/10000 subproblems, objective = 0, stage 1
[0.122] 123144 nodes, 7453 solutions, 51511 failures, 5596/6164/10000 subproblems, objective = 0, stage 1
[0.123] 138416 nodes, 8511 solutions, 58369 failures, 6150/6718/10000 subproblems, objective = 0, stage 1
[0.123] 159426 nodes, 9553 solutions, 68244 failures, 6974/7542/10000 subproblems, objective = 0, stage 1
[0.124] 177334 nodes, 10611 solutions, 76554 failures, 7765/8333/10000 subproblems, objective = 0, stage 1
[0.124] 193401 nodes, 11668 solutions, 83784 failures, 8304/8872/10000 subproblems, objective = 0, stage 1
[0.125] 209005 nodes, 12708 solutions, 90834 failures, 8844/9412/10000 subproblems, objective = 0, stage 1
[0.125] 225577 nodes, 13780 solutions, 98441 failures, 9511/10000/10000 subproblems, objective = 0, stage 1
[0.126] 232163 nodes, 14200 solutions, 101882 failures, 10000/10000/10000 subproblems, objective = 0, stage 2
Queen 0 on (0, 9)
Queen 1 on (1, 1)
Queen 2 on (2, 4)
Queen 3 on (3, 11)
Queen 4 on (4, 7)
Queen 5 on (5, 10)
Queen 6 on (6, 2)
Queen 7 on (7, 0)
Queen 8 on (8, 5)
Queen 9 on (9, 3)
Queen 10 on (10, 8)
Queen 11 on (11, 6)
```

## Defining a constraint

A constraint is a class that implements the [`Constraint`](./include/MiniGCP/constraints/Constraint.hpp) concept. It provides a propagation function that is called by the solver to remove infeasible values from the domains of the variables and detect inconsistencies. As an example, here's a possible implementation of the `NotEqual` constraint.

```cpp
#include "MiniGCP/state/IntVar.hpp"

// 1) Take as template parameters the types of the arguments
template<IntVar X, IntVar Y>
class NotEqual {
public:
    // 2) Specify whether the propagation is parallelized
    constexpr static bool parallel = false;

    NotEqual(X x, Y y) : x(x), y(y) {}

    // 3) Propagate the constraint in the current context
    DomainChange propagate(Context ctx) const {
        std::optional<int32_t> v = x[ctx].value(); 
        if (v) return y[ctx].remove(*v);
        v = y[ctx].value();
        if (v) return x[ctx].remove(*v);
        return DomainChange::none;
    }

private:
    X x;
    Y y;
};
```

The constraint is a template. It takes as parameters the types of variables it operates on. Constraints can use the [`IntVar` and `IntVarPtr`](./include/MiniGCP/state/IntVar.hpp) concepts for integer or boolean variables and arrays of those variables. `ContextPtr` can be used for data arrays.

The `parallel` field specifies whether the constraint is parallelized. If so, the propagation function is called with a group of threads. Otherwise, each thread propagates a different instance of the constraint.

Finally, the propagation function is defined. Variables and arrays are represented with an index instead of a direct reference or pointer because their location depends on where the data is stored, which differs between host and device code and depending on the current thread. A [`Context`](./include/MiniGCP/solver/Context.hpp) object is passed to all methods that are called by the solver. It contains the current location of the data and allows access to it with the subscript operator. The `item` field is the [`sycl::nd_item<1>`](https://github.khronos.org/SYCL_Reference/iface/nd_item.html) object of the current thread. It provides the current thread's index, the group's size, and the [`sycl::group<1>`](https://github.khronos.org/SYCL_Reference/iface/group.html) object that must be passed to [SYCL coordination functions](https://github.khronos.org/SYCL_Reference/iface/group-algorithms-library.html). All operations on the domain of a variable return a [`DomainChange`](./include/MiniGCP/state/DomainChange.hpp) enum value that indicates whether the operation modified anything and whether an inconsistency was detected. These changes can be combined with the `|` operator and are returned by the propagation function. In the case of the `NotEqual` constraint, we check whether either variable is fixed to a value. If so, that value is removed from the domain of the other variable.

## Defining a search strategy

A search strategy is a class that implements the [`SearchStrategy`](./include/MiniGCP/search/SearchStrategy.hpp) concept. It provides a function that returns a decision specifying how to generate the children of a node. A decision is a class that implements the [`Decision`](./include/MiniGCP/search/Decision.hpp) concept. The solver calls it to move to the left or right child of the current node. Here's the definition of the `FirstFail` strategy and its `FixRemove` decision.

```cpp
#include <cstdint>
#include <limits>
#include <optional>
#include "MiniGCP/model/Allocator.hpp"
#include "MiniGCP/utils.hpp"
#include "MiniGCP/state/IntVar.hpp"

// 1) Define how to move to the left or right child
template<IntVar T>
class FixRemove {
public:
    FixRemove(T x, int32_t v) : x(x), v(v) {}

    void applyLeft(Context ctx) const {
        x[ctx].fix(v);
    }

    void applyRight(Context ctx) const {
        x[ctx].remove(v);
    }

private:
    T x;
    int32_t v;
};

template<IntVarPtr T>
class FirstFail {
public:
    FirstFail(T variables, uint32_t n) : variables(variables), n(n) {}

    // 2) Choose how to split the search space
    std::optional<FixRemove<IntVarIn<T>>> split(Context ctx) const {
        int32_t smallestSize = std::numeric_limits<int32_t>::max();
        uint32_t smallestIndex = -1;
        for (uint32_t i = ctx.item.get_local_id(0); i < n; i += ctx.item.get_local_range(0)) {
            int32_t s = variables[ctx, i][ctx].size();
            if (s > 1 && s < smallestSize) {
                smallestSize = s;
                smallestIndex = i;
            }
        }
        smallestIndex = groupArgmin(ctx, smallestSize, smallestIndex);
        if (smallestIndex == -1) return {};
        IntVarIn<T> smallestVar = variables[ctx, smallestIndex];
        return FixRemove(smallestVar, smallestVar[ctx].min());
    }
    
private:
    T variables;
    uint32_t n;
};
```

As for the constraints, decisions and search strategies are templates that take as parameters the types of the variables they operate on. Their methods also take the same `ctx` object as argument.

The `applyLeft` and `applyRight` methods are called by a single thread and perform an operation on a variable in order to move to the children of the current node. On the left side, `FixRemove` fixes a variable to a value. On the right side, it removes that value from the variable's domain.

The `split` function is called by a group of threads. In the case of `FirstFail`, these threads are used to identify the unfixed variable with the smallest domain. If such a variable is found, a `FixRemove` object containing that variable and its smallest possible value is returned. Otherwise, an empty optional is returned, meaning the current node is a leaf and a solution has been found.