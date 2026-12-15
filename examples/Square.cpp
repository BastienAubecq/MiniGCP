#include <span>
#include <iostream>
#include <fstream>
#include <vector>
#include "MiniGCP.hpp"

using namespace std;
using namespace cp;


/**
 * @brief Perfect square placement
 * https://www.csplib.org/Problems/prob009/
 */
class Square {
public:
    uint32_t nSquares;
    int32_t boardSize;
    vector<int32_t> sizes;

    /**
     * @brief Read a square instance from a file
     * @param path Path to the file
     */
    explicit Square(char const* path) {
        ifstream input(path);
        input.exceptions(ios::failbit);
        input >> nSquares;
        input >> boardSize;
        sizes.resize(nSquares);
        for (uint32_t i = 0; i < nSquares; i++) {
            input >> sizes[i];
        }
    }


    /**
     * @brief Get a CP model for the square instance
     */
    auto model() const {
        Constraints<
            IsLessOrEqual<Bool, Add<IntInterval, int32_t>, IntInterval>,
            Or<Bool, Bool, Bool, Bool>,
            Cumulative<IntIntervalPtr, Ptr<int32_t>, Ptr<int32_t>>
        > constraints;

        Allocator allocator;
        IntIntervalPtr xy(allocator, 0, boardSize - 1, 2 * nSquares);
        IntIntervalPtr x = xy, y = xy.offset(nSquares);
        Ptr<int32_t> s(allocator, span(sizes));
        for (uint32_t i = 0; i < nSquares; i++) {
            x[i][allocator].removeAbove(boardSize - sizes[i]);
            y[i][allocator].removeAbove(boardSize - sizes[i]);
        }

        // No overlap
        for (uint32_t i = 0; i < nSquares; i++) {
            for (uint32_t j = i + 1; j < nSquares; j++) {
                Bool iBeforeX(allocator);
                Bool jBeforeX(allocator);
                Bool iBeforeY(allocator);
                Bool jBeforeY(allocator);
                constraints.add(IsLessOrEqual(iBeforeX, x[i] + sizes[i], x[j]));
                constraints.add(IsLessOrEqual(jBeforeX, x[j] + sizes[j], x[i]));
                constraints.add(IsLessOrEqual(iBeforeY, y[i] + sizes[i], y[j]));
                constraints.add(IsLessOrEqual(jBeforeY, y[j] + sizes[j], y[i]));
                constraints.add(iBeforeX | jBeforeX | iBeforeY | jBeforeY);
            }
        }

        // Redundant constraints
        constraints.add(Cumulative(allocator, x, s, s, nSquares, boardSize));
        constraints.add(Cumulative(allocator, y, s, s, nSquares, boardSize));

        return Model(allocator, constraints, Satisfaction(), xy, 2 * nSquares);
    }
};


#ifndef NO_MAIN
int main(int argc, char const* const* argv) {
    if (argc != 2) {
        cerr << "Arguments: input path" << endl;
        return 1;
    }

    Square square(argv[1]);
    auto model = square.model();
    FirstFail strategy(model.variables, model.n);
    DeviceParams<128> params(sycl::gpu_selector_v, 568);
    EPSSolver solver(model, strategy, params, 10000);
    solver.solve(noLimit, noLimit);

    if (solver.getStatistics().nSolutions > 0) {
        span<int32_t const> solution = solver.getSolution();
        for (uint32_t i = 0; i < square.nSquares; i++) {
            cout << "(" << solution[2 * i] << ", " << solution[2 * i + 1] << ") ";
        }
        cout << endl;
    }
}
#endif
