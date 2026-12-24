#include <catch2/catch_test_macros.hpp>
#include <vector>
#include "MiniGCP/search/FirstFail.hpp"
#include "MiniGCP/state/IntBitset.hpp"
#include "MiniGCP/state/Ptr.hpp"
#include "utils.hpp"

using namespace cp;
using namespace std;

TEST_CASE("FirstFail one unfixed", "[FirstFail]") {
    Allocator allocator;
    IntBitset fixed(allocator, 1);
    IntBitset selected(allocator, 2);
    vector<IntBitset> variables{fixed, selected};
    FirstFail<Ptr<IntBitset>> branching(Ptr<IntBitset>(allocator, variables), 2);

    bool d = runOnDevice<char>(allocator, 1, [=](Context ctx) {
        auto branches = branching.branch(ctx);
        if (!branches) return false;
        branches->left(ctx);
        return true;
    })[0];

    REQUIRE(d);
    REQUIRE(selected[allocator].value() == 0);
}

TEST_CASE("FirstFail smallest domain", "[FirstFail]") {
    Allocator allocator;
    IntBitset large(allocator, 10);
    IntBitset small(allocator, 3);
    vector<IntBitset> variables{large, small};
    FirstFail branching(Ptr<IntBitset>(allocator, variables), 2);

    bool d = runOnDevice<char>(allocator, 1, [=](Context ctx) {
        auto branches = branching.branch(ctx);
        if (!branches) return false;
        branches->left(ctx);
        return true;
    })[0];

    REQUIRE(d);
    REQUIRE(small[allocator].value() == 0);
}

TEST_CASE("FirstFail all fixed", "[FirstFail]") {
    Allocator allocator;
    IntBitset first(allocator, 1);
    IntBitset second(allocator, 1);
    vector<IntBitset> variables{first, second};
    FirstFail branching(Ptr<IntBitset>(allocator, variables), 2);

    bool d = runOnDevice<char>(allocator, 1, [=](Context ctx) {
        return branching.branch(ctx).has_value();
    })[0];

    REQUIRE_FALSE(d);
}

TEST_CASE("FirstFail concurrent few variables", "[FirstFail][concurrent]") {
    Allocator allocator;
    IntBitsetPtr variables(allocator, 10, 10);
    variables[5][allocator].removeAbove(5);
    FirstFail branching(variables, 10);

    bool d = runOnDevice<char>(allocator, 16, [=](Context ctx) {
        auto branches = branching.branch(ctx);
        if (!branches) return false;
        if (ctx.item.get_local_id(0) == 0) branches->left(ctx);
        return true;
    })[0];

    REQUIRE(d);
    REQUIRE(variables[5][allocator].value() == 0);
}

TEST_CASE("FirstFail concurrent many variables", "[FirstFail][concurrent]") {
    Allocator allocator;
    IntBitsetPtr variables(allocator, 10, 100);
    variables[5][allocator].removeAbove(5);
    FirstFail branching(variables, 100);

    bool d = runOnDevice<char>(allocator, 16, [=](Context ctx) {
        auto branches = branching.branch(ctx);
        if (!branches) return false;
        branches->left(ctx);
        return true;
    })[0];

    REQUIRE(d);
    REQUIRE(variables[5][allocator].value() == 0);
}