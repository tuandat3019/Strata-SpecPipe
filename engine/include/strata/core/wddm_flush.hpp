#pragma once
// Host polling / WDDM flush cadence in milliseconds (configurable via STRATA_WDDM_FLUSH_US).

#include <cstdlib>

namespace strata::core {

inline double wddm_flush_ms() {
    static const double ms = [] {
        if (const char* v = std::getenv("STRATA_WDDM_FLUSH_US"); v != nullptr && v[0] != '\0') {
            const double us = std::atof(v);
            if (us >= 0.0) return us * 0.001;
        }
#if defined(_WIN32) && defined(STRATA_USE_HIP)
        return 0.25;
#else
        return 2.0;
#endif
    }();
    return ms;
}

}  // namespace strata::core
