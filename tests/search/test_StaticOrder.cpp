#include <catch2/catch_test_macros.hpp>
#include <vector>
#include "MiniGCP/search/StaticOrder.hpp"
#include "MiniGCP/state/IntBitset.hpp"
#include "MiniGCP/state/Ptr.hpp"
#include "utils.hpp"

using namespace cp;
using namespace std;

TEST_CASE("StaticOrder one unfixed", "[StaticOrder]") {
    Allocator allocator;
    IntBitset fixed(allocator, 1);
    IntBitset selected(allocator, 2);
    vector<IntBitset> variables{fixed, selected};
    StaticOrder<Ptr<IntBitset>> strategy(Ptr<IntBitset>(allocator, variables), 2);

    bool d = runOnDevice<char>(allocator, 1, [=](Context ctx) {
        auto decision = strategy.split(ctx);
        if (!decision) return false;
        decision->applyLeft(ctx);
        return true;
    })[0];

    REQUIRE(d);
    REQUIRE(selected[allocator].value() == 0);
}

TEST_CASE("StaticOrder first unfixed", "[StaticOrder]") {
    Allocator allocator;
    IntBitset first(allocator, 1);
    IntBitset second(allocator, 10);
    IntBitset third(allocator, 3);
    vector<IntBitset> variables{first, second};
    StaticOrder strategy(Ptr<IntBitset>(allocator, variables), 2);

    bool d = runOnDevice<char>(allocator, 1, [=](Context ctx) {
        auto decision = strategy.split(ctx);
        if (!decision) return false;
        decision->applyLeft(ctx);
        return true;
    })[0];

    REQUIRE(d);
    REQUIRE(second[allocator].value() == 0);
}

TEST_CASE("StaticOrder all fixed", "[StaticOrder]") {
    Allocator allocator;
    IntBitset first(allocator, 1);
    IntBitset second(allocator, 1);
    IntBitset third(allocator, 1);
    vector<IntBitset> variables{first, second, third};
    StaticOrder strategy(Ptr<IntBitset>(allocator, variables), 2);

    bool d = runOnDevice<char>(allocator, 1, [=](Context ctx) {
        return strategy.split(ctx).has_value();
    })[0];

    REQUIRE_FALSE(d);
}

TEST_CASE("StaticOrder concurrent few variables", "[StaticOrder][concurrent]") {
    Allocator allocator;
    IntBitsetPtr variables(allocator, 10, 10);
    for (int i = 0; i < 5; i++) variables[i][allocator].fix(5);
    StaticOrder strategy(variables, 10);

    bool d = runOnDevice<char>(allocator, 16, [=](Context ctx) {
        auto decision = strategy.split(ctx);
        if (!decision) return false;
        if (ctx.item.get_local_id(0) == 0) decision->applyLeft(ctx);
        return true;
    })[0];

    REQUIRE(d);
    REQUIRE(variables[5][allocator].value() == 0);
}

TEST_CASE("StaticOrder concurrent many variables", "[StaticOrder][concurrent]") {
    Allocator allocator;
    IntBitsetPtr variables(allocator, 10, 100);
    for (int i = 0; i < 5; i++) variables[i][allocator].fix(5);
    StaticOrder strategy(variables, 100);

    bool d = runOnDevice<char>(allocator, 16, [=](Context ctx) {
        auto decision = strategy.split(ctx);
        if (!decision) return false;
        decision->applyLeft(ctx);
        return true;
    })[0];

    REQUIRE(d);
    REQUIRE(variables[5][allocator].value() == 0);
}