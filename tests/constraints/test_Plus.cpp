#include <catch2/catch_test_macros.hpp>
#include "MiniGCP/constraints/Plus.hpp"
#include "MiniGCP/state/IntInterval.hpp"
#include "utils.hpp"

using namespace cp;


TEST_CASE("Plus update y", "[Plus]") {
    Allocator allocator;
    IntInterval y(allocator, -10, 10);
    IntInterval x0(allocator, -10, 10);
    IntInterval x1(allocator, -10, 10);
    Plus constraint(y, x0, x1);
    x0[allocator].removeBelow(-1);
    x0[allocator].removeAbove(2);
    x1[allocator].removeBelow(-1);
    x1[allocator].removeAbove(2);

    DomainChange c = runOnDevice<DomainChange>(allocator, 1, [=](Context ctx) {
        return constraint.propagate(ctx);
    })[0];

    REQUIRE(c == DomainChange::changed);
    REQUIRE(y[allocator].min() == -2);
    REQUIRE(y[allocator].max() == 4);
    REQUIRE(y[allocator].size() == 7);
    REQUIRE(x0[allocator].size() == 4);
    REQUIRE(x1[allocator].size() == 4);
}

TEST_CASE("Plus update one x_i", "[Plus]") {
    Allocator allocator;
    IntInterval y(allocator, -1, 2);
    IntInterval x0(allocator, -1, 2);
    IntInterval x1(allocator, -10, 10);
    Plus constraint(y, x0, x1);

    DomainChange c = runOnDevice<DomainChange>(allocator, 1, [=](Context ctx) {
        return constraint.propagate(ctx);
    })[0];

    REQUIRE(c == DomainChange::changed);
    REQUIRE(y[allocator].size() == 4);
    REQUIRE(x0[allocator].size() == 4);
    REQUIRE(x1[allocator].min() == -3);
    REQUIRE(x1[allocator].max() == 3);
    REQUIRE(x1[allocator].size() == 7);
}

TEST_CASE("Plus no change", "[Plus]") {
    Allocator allocator;
    IntInterval y(allocator, -2, 4);
    IntInterval x0(allocator, -1, 2);
    IntInterval x1(allocator, -1, 2);
    Plus constraint(y, x0, x1);

    DomainChange c = runOnDevice<DomainChange>(allocator, 1, [=](Context ctx) {
        return constraint.propagate(ctx);
    })[0];

    REQUIRE(c == DomainChange::none);
}

TEST_CASE("Plus inconsistency", "[Plus]") {
    Allocator allocator;
    IntInterval y(allocator, 7, 10);
    IntInterval x0(allocator, -1, 2);
    IntInterval x1(allocator, -1, 2);
    Plus constraint(y, x0, x1);

    DomainChange c = runOnDevice<DomainChange>(allocator, 1, [=](Context ctx) {
        return constraint.propagate(ctx);
    })[0];

    REQUIRE((c & DomainChange::inconsistency) == DomainChange::inconsistency);
}

TEST_CASE("Plus update all x_i", "[Plus]") {
    Allocator allocator;
    IntInterval y(allocator, -1, 2);
    IntInterval x0(allocator, -20, 1);
    IntInterval x1(allocator, -20, 1);
    Plus constraint(y, x0, x1);

    DomainChange c = runOnDevice<DomainChange>(allocator, 1, [=](Context ctx) {
        return constraint.propagate(ctx);
    })[0];

    REQUIRE(c == DomainChange::changed);
    REQUIRE(y[allocator].size() == 4);
    for (IntInterval x : {x0, x1}) {
        REQUIRE(x[allocator].min() == -2);
        REQUIRE(x[allocator].max() == 1);
        REQUIRE(x[allocator].size() == 4);
    }
}