#ifndef MINIGCP_IS_EQUAL
#define MINIGCP_IS_EQUAL

#include "MiniGCP/state/Const.hpp"
#include "MiniGCP/state/IntVar.hpp"

namespace cp {

    /**
     * @brief Constraint : $r \iff x \ne y$
     * @tparam R Type of r
     * @tparam X Type of x
     * @tparam Y Type of y
     */
    template<IntVar R, IntVar X, IntVar Y>
    class IsEqual {
    public:
        constexpr static bool parallel = false;

        IsEqual(R r, X x, Y y) : r(r), x(x), y(y) {}

        DomainChange propagate(Context ctx) const {
            int32_t xMin = x[ctx].min();
            int32_t xMax = x[ctx].max();
            int32_t yMin = y[ctx].min();
            int32_t yMax = y[ctx].max();

            if (r[ctx].value() == 1) { // Equal constraint
                DomainChange change = DomainChange::none;
                if (yMin > xMin) change |= x[ctx].removeBelow(yMin);
                if (xMin > yMin) change |= y[ctx].removeBelow(xMin);
                if (yMax < xMax) change |= x[ctx].removeAbove(yMax);
                if (xMax < yMax) change |= y[ctx].removeAbove(xMax);
                return change;
            }

            if (r[ctx].value() == 0) { // NotEqual constraint
                if (xMin == xMax) return y[ctx].remove(xMin);
                if (yMin == yMax) return x[ctx].remove(yMin);
                return DomainChange::none;
            }

            // Determine r if possible
            if (
                yMin > xMax || xMin > yMax ||
                (xMin == xMax && !y[ctx].contains(xMin)) ||
                (yMin == yMax && !x[ctx].contains(yMin))
            ) return r[ctx].fix(0);
            if (xMin == xMax && yMin == yMax && xMin == yMin) return r[ctx].fix(1);
            return DomainChange::none;
        }

    private:
        [[no_unique_address]] R r;
        [[no_unique_address]] X x;
        [[no_unique_address]] Y y;
    };


    template<IntVar X, IntVar Y>
    class Equal : public IsEqual<Const<Lit<1>>, X, Y> {
    public:
        Equal(X x, Y y) : IsEqual<Const<Lit<1>>, X, Y>(Const(Lit<1>()), x, y) {}
    };

    template<IntVar X, IntVar Y>
    inline Equal<X, Y> operator==(X x, Y y) {
        return Equal(x, y);
    }

    
    template<IntVar X, IntVar Y>
    class NotEqual : public IsEqual<Const<Lit<0>>, X, Y> {
    public:
        NotEqual(X x, Y y) : IsEqual<Const<Lit<0>>, X, Y>(Const(Lit<0>()), x, y) {}
    };

    template<IntVar X, IntVar Y>
    inline NotEqual<X, Y> operator!=(X x, Y y) {
        return NotEqual(x, y);
    }

}

#endif