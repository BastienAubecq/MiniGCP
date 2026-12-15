#ifndef MINIGCP_IS_OR
#define MINIGCP_IS_OR

#include <tuple>
#include "MiniGCP/state/Const.hpp"
#include "MiniGCP/state/IntVar.hpp"
#include "MiniGCP/state/Neg.hpp"

namespace cp {

    /**
     * @brief Constraint : $r \iff \lor_i x_i$
     * @tparam R Type of r
     * @tparam X Types of x
     */
    template<IntVar R, IntVar... X>
    class IsOr {
    public:
        constexpr static bool parallel = false;

        IsOr(R r, X... x) : r(r), x(x...) {}

        DomainChange propagate(Context ctx) const {
            R r = this->r;
            return std::apply([=](X... x) {
                if (r[ctx].value() == 1) { // Or constraint
                    int nOnes = ((x[ctx].value() != 0) + ...);
                    if (nOnes > 1) return DomainChange::none;
                    if (nOnes == 0) return DomainChange::inconsistency;
                    return ((x[ctx].value() != 0 ? x[ctx].fix(1) : DomainChange::none) | ...);
                }

                if (r[ctx].value() == 0) { // Nor constraint
                    return (x[ctx].fix(0) | ...);
                }

                // Determine r if possible
                if (((x[ctx].value() == 1) || ...)) return r[ctx].fix(1);
                if (((x[ctx].value() == 0) && ...)) return r[ctx].fix(0);
                return DomainChange::none;
            }, x);
        }

    protected:
        [[no_unique_address]] R r;
        std::tuple<X...> x;
    };

    
    template<IntVar... X>
    class Nor : public IsOr<Const<Lit<0>>, X...> {
    public:
        Nor(X... x) : IsOr<Const<Lit<0>>, X...>(Const(Lit<0>()), x...) {}
    };


    template<IntVar... X>
    class Or : public IsOr<Const<Lit<1>>, X...> {
    public:
        Or(X... x) : IsOr<Const<Lit<1>>, X...>(Const(Lit<1>()), x...) {}

        Nor<X...> operator~() const {
            return std::apply([](auto... x) {
                return Nor(x...);
            }, this->x);
        }

        template<IntVar Y>
        Or<X..., Y> operator|(Y y) {
            return std::apply([=](auto... x) {
                return Or<X..., Y>(x..., y);
            }, this->x);
        }
    };

    template<IntVar Y, IntVar X>
    inline Or<X, Y> operator|(X x, Y y) {
        return Or(x, y);
    }


    template<IntVar R, IntVar... X>
    class IsAnd : public IsOr<Not<R>, Not<X>...> {
    public:
        IsAnd(R r, X... x) : IsOr<Not<R>, Not<X>...>(~r, ~x...) {}
    };

    
    template<IntVar... X>
    class Nand : public IsAnd<Const<Lit<0>>, X...> {
    public:
        Nand(X... x) : IsAnd<Const<Lit<0>>, X...>(Const(Lit<0>()), x...) {}
    };


    template<IntVar... X>
    class And : public IsAnd<Const<Lit<1>>, X...> {
    public:
        And(X... x) : IsAnd<Const<Lit<1>>, X...>(Const(Lit<1>()), x...) {}

        Nand<X...> operator~() const {
            return std::apply([](auto... x) {
                return Nand(x.x...);
            }, this->x);
        }

        template<IntVar Y>
        And<X..., Y> operator&(Y y) {
            return std::apply([=](auto... x) {
                return And<X..., Y>(x..., y);
            }, this->x);
        }
    };

    template<IntVar Y, IntVar X>
    inline And<X, Y> operator&(X x, Y y) {
        return And(x, y);
    }

}

#endif