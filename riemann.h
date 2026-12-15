#pragma once

#include "grid.h"
#include <array>

namespace riemann
{
using Vector = array<double, 5>;
struct Interface
{
    Vector flux;
    double velocity, speed;
};

struct Side
{
    Vector U, F;
    double va, pressure, gas_energy;
};
inline Side side(const Primitive &q, double area)
{
    const double va = B / (area * sqrt(q.rho));
    const double waves = q.w_plus + q.w_minus;
    const double pressure = q.p + 0.5 * waves;
    const double m = q.rho * q.u;
    const double gas_energy = q.p / (GAMMA - 1) + 0.5 * m * q.u;
    const double E = gas_energy + waves;
    return {{q.rho, m, E, q.w_plus, q.w_minus},
            {m, m * q.u + pressure, q.u * (E + pressure) + va * (q.w_plus - q.w_minus), (q.u + va) * q.w_plus,
             (q.u - va) * q.w_minus},
            va, pressure, gas_energy};
}

// Both solvers use this two-sided HLL flux with their own outer speeds.
inline Interface hll_middle(const Side &l, const Side &r, double sl, double sr)
{
    Interface face{};
    for (int k = 0; k < 5; ++k)
        face.flux[k] = (sr * l.F[k] - sl * r.F[k] + sl * sr * (r.U[k] - l.U[k])) / (sr - sl);
    // (rho u)_star / rho_star; the common factor 1/(sr-sl) cancels.
    face.velocity =
        (sr * r.U[1] - sl * l.U[1] - r.F[1] + l.F[1]) / (sr * r.U[0] - sl * l.U[0] - r.F[0] + l.F[0]);
    face.speed = max(abs(sl), abs(sr));
    return face;
}

Interface hllc(const Primitive &left, const Primitive &right, double area);
} // namespace riemann
