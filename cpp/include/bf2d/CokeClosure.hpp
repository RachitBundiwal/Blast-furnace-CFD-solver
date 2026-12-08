// -----------------------------------------------------------------------------
//  CokeClosure.hpp -- find the coke rate at which the charge supplies exactly
//  the coke the furnace consumes.
//
//  The imbalance is net = deficit - surplus [kg coke/tHM]: positive when the
//  raceway and dissolution are short of coke (more is needed), negative when
//  coke reaches the hearth floor unburnt (less is needed).
//
//  The response of the furnace to its coke rate is steeper than one to one --
//  more coke is also more fuel, a hotter lower zone and less direct reduction
//  -- so adding the measured imbalance in full overshoots: at 3600 Nm3/min the
//  plain update alternated between 18.2 kg/s (deficit 40-46 kg/tHM) and 20.2
//  (surplus 41) for as many passes as it was given.  So the first step is
//  damped, and as soon as one deficit and one surplus have been seen the next
//  rate is interpolated between them (regula falsi), which cannot oscillate.
// -----------------------------------------------------------------------------
#pragma once

#include <algorithm>
#include <cmath>

namespace bf2d {

class CokeClosure {
public:
    // Given the coke rate just tried [kg/s], its imbalance [kg/tHM] and the hot
    // metal rate [kg/s], return the next coke rate to try.
    double next(double coke_kg_s, double net_kg_tHM, double hm_kg_s) {
        if (net_kg_tHM > 0.0) { lo_c_ = coke_kg_s; lo_n_ = net_kg_tHM; has_lo_ = true; }
        else                  { hi_c_ = coke_kg_s; hi_n_ = net_kg_tHM; has_hi_ = true; }
        if (has_lo_ && has_hi_ && lo_n_ - hi_n_ > 1e-12)
            return lo_c_ + (hi_c_ - lo_c_) * lo_n_ / (lo_n_ - hi_n_);
        const double step = 0.7 * net_kg_tHM * hm_kg_s / 1000.0;
        return std::max(coke_kg_s + step, 0.3 * coke_kg_s);
    }

private:
    double lo_c_ = 0.0, lo_n_ = 0.0, hi_c_ = 0.0, hi_n_ = 0.0;
    bool   has_lo_ = false, has_hi_ = false;
};

}  // namespace bf2d
