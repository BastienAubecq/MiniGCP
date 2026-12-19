#ifndef MINIGCP_CUMULATIVE
#define MINIGCP_CUMULATIVE

#include <algorithm>
#include <compare>
#include "sycl/sycl.hpp"
#include "MiniGCP/model/Allocator.hpp"
#include "MiniGCP/solver/Context.hpp"
#include "MiniGCP/state/IntVar.hpp"
#include "MiniGCP/state/Ptr.hpp"
#include "MiniGCP/utils/sort.hpp"

namespace cp {

    /**
     * @brief Constraint : $\forall t : \sum_{i : s_i \le t < s_i + d_i} c_i \le C$.
     * Time-table filtering (Gay, Hartert, Schaus, CP 2015).
     * @tparam S Type s
     * @tparam D Type d
     * @tparam C Type c
     */
    template<IntVarPtr S, ContextPtr D, ContextPtr C>
    class Cumulative {
    public:
        constexpr static bool parallel = true;

        Cumulative(Allocator& allocator, S s, D d, C c, uint32_t n, int32_t capacity) :
            s(s), d(d), c(c), n(n), capacity(capacity) {
            allocator.temporary<Event>(2 * n);
        }

        DomainChange propagate(Context ctx) const {
            // Collection of mandatory parts
            Event* profile = ctx.getTemporary<Event>();
            uint32_t nEvents = 0;
            for (uint32_t b = 0; b < n; b += ctx.item.get_local_range(0)) {
                uint32_t i = b + ctx.item.get_local_id(0);
                int32_t height = 0;
                int32_t lst = 0;
                int32_t ect = 0;
                if (i < n) {
                    height = c[ctx, i];
                    int32_t dur = d[ctx, i];
                    if (height > 0 && dur > 0) {
                        int32_t est = s[ctx, i][ctx].min();
                        lst = s[ctx, i][ctx].max();
                        ect = est + dur;
                    }
                }
                nEvents += sycl::inclusive_scan_over_group(ctx.item.get_group(), static_cast<uint32_t>(lst < ect ? 2 : 0), sycl::plus<uint32_t>());
                if (lst < ect) {
                    profile[nEvents - 2] = Event(lst, height);
                    profile[nEvents - 1] = Event(ect, -height);
                }
                nEvents = sycl::group_broadcast(ctx.item.get_group(), nEvents, ctx.item.get_local_range(0) - 1);
            }
            if (nEvents == 0) return DomainChange::none;

            // Sort time points
            sort(ctx, profile, nEvents);

            // Prefix sum to compute cumulative height
            int32_t h = 0;
            for (uint32_t b = 0; b < nEvents; b += ctx.item.get_local_range(0)) {
                uint32_t i = b + ctx.item.get_local_id(0);
                int32_t dh = i < nEvents ? profile[i].h : 0;
                h += sycl::inclusive_scan_over_group(ctx.item.get_group(), dh, sycl::plus<int32_t>());
                if (i < nEvents) profile[i].h = h;
                h = sycl::group_broadcast(ctx.item.get_group(), h, ctx.item.get_local_range(0) - 1);
            }

            // Compaction of distinct time points + overload check
            bool overload = false;
            uint32_t nRects = -1;
            for (uint32_t b = 0; b < nEvents; b += ctx.item.get_local_range(0)) {
                uint32_t i = b + ctx.item.get_local_id(0);
                Event e;
                bool isLast = false;
                if (i < nEvents) {
                    e = profile[i];
                    isLast = i + 1 == nEvents || e.t != profile[i + 1].t;
                }
                nRects += sycl::inclusive_scan_over_group(ctx.item.get_group(), static_cast<uint32_t>(isLast), sycl::plus<uint32_t>());
                if (isLast) {
                    profile[nRects] = e;
                    if (e.h > capacity) overload = true;
                }
                nRects = sycl::group_broadcast(ctx.item.get_group(), nRects, ctx.item.get_local_range(0) - 1);
            }
            if (sycl::any_of_group(ctx.item.get_group(), overload)) return DomainChange::inconsistency;

            // Time-table filtering
            DomainChange change = DomainChange::none;
            for (uint32_t i = ctx.item.get_local_id(0); i < n; i += ctx.item.get_local_range(0)) {
                int32_t duration = d[ctx, i];
                int32_t consumption = c[ctx, i];
                int32_t est = s[ctx, i][ctx].min();
                int32_t lst = s[ctx, i][ctx].max();
                if (duration == 0 || consumption == 0 || est == lst) continue;

                // Sweep left-to-right to filter lower bound (est)
                uint32_t j = std::upper_bound(profile, profile + nRects + 1, Event(est, 0)) - profile;
                if (j == 0) j = 1;
                while (j <= nRects && profile[j - 1].t < std::min(est + duration, lst)) {
                    if (capacity - consumption < profile[j - 1].h) est = std::min(profile[j].t, lst);
                    j++;
                }
                change |= s[ctx, i][ctx].removeBelow(est);

                // Sweep right-to-left to filter upper bound (lct)
                int32_t ect = est + duration;
                int32_t lct = lst + duration;
                j = std::lower_bound(profile, profile + nRects + 1, Event(lct, 0)) - profile;
                if (j == nRects + 1) j = nRects;
                while (j > 0 && profile[j].t > std::max(lct - duration, ect)) {
                    if (capacity - consumption < profile[j - 1].h) lct = std::max(profile[j - 1].t, ect);
                    j--;
                }
                change |= s[ctx, i][ctx].removeAbove(lct - duration);
            }
            return change;
        }

    private:
        S s;
        D d;
        C c;
        uint32_t n;
        int32_t capacity;

        struct Event {
            int32_t t, h;

            std::strong_ordering operator<=>(Event o) const {
                return t <=> o.t;
            }
        };
    };

}

#endif