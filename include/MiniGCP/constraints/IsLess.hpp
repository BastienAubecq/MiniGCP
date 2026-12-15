#ifndef MINIGCP_IS_LESS
#define MINIGCP_IS_LESS

#include "MiniGCP/state/Add.hpp"
#include "MiniGCP/state/Const.hpp"
#include "MiniGCP/state/IntVar.hpp"

namespace cp {

    /**
     * @brief Constraint : $r \iff x < y$
     * @tparam R Type of r
     * @tparam X Type of x
     * @tparam Y Type of y
     */
    template<IntVar R, IntVar X, IntVar Y>
    class IsLess {
    public:
        constexpr static bool parallel = false;

        IsLess(R r, X x, Y y) : r(r), x(x), y(y) {}

        DomainChange propagate(Context ctx) const {
            if (r[ctx].value() == 1) { // Less constraint
                return x[ctx].removeAbove(y[ctx].max() - 1) | y[ctx].removeBelow(x[ctx].min() + 1);
            }

            if (r[ctx].value() == 0) { // GreaterOrEqual constraint
                return x[ctx].removeBelow(y[ctx].min()) | y[ctx].removeAbove(x[ctx].max());
            }

            // Determine r if possible
            if (x[ctx].max() < y[ctx].min()) return r[ctx].fix(1);
            if (x[ctx].min() >= y[ctx].max()) return r[ctx].fix(0);
            return DomainChange::none;
        }

    private:
        [[no_unique_address]] R r;
        [[no_unique_address]] X x;
        [[no_unique_address]] Y y;
    };


    template<IntVar X, IntVar Y>
    class Less : public IsLess<Const<Lit<1>>, X, Y> {
    public:
        Less(X x, Y y) : IsLess<Const<Lit<1>>, X, Y>(Const(Lit<1>()), x, y) {}
    };

    template<IntVar X, IntVar Y>
    inline Less<X, Y> operator<(X x, Y y) {
        return Less(x, y);
    }

    template<IntVar X, IntVar Y>
    inline Less<X, Y> operator>(X x, Y y) {
        return Less(y, x);
    }


    template<IntVar R, IntVar X, IntVar Y>
    class IsLessOrEqual : public IsLess<R, X, Add<Y, Lit<1>>> {
    public:
        IsLessOrEqual(R r, X x, Y y) : IsLess<R, X, Add<Y, Lit<1>>>(r, x, Add(y, Lit<1>())) {}
    };


    template<IntVar X, IntVar Y>
    class LessOrEqual : public IsLessOrEqual<Const<Lit<1>>, X, Y> {
    public:
        LessOrEqual(X x, Y y) : IsLessOrEqual<Const<Lit<1>>, X, Y>(Const(Lit<1>()), x, y) {}
    };

    template<IntVar X, IntVar Y>
    inline LessOrEqual<X, Y> operator<=(X x, Y y) {
        return LessOrEqual(x, y);
    }

    template<IntVar X, IntVar Y>
    inline LessOrEqual<X, Y> operator>=(X x, Y y) {
        return LessOrEqual(y, x);
    }

}

#endif