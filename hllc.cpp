#include "riemann.h"
#include <limits>

namespace riemann
{
namespace
{
// HLLC_v1, eq. (quartic). For the positive outer root put z = v + t,
// v = V_A, a = w_+/(2 rho), b = w_-/(2 rho), g = cs^2 + 3(a+b)/2.
// P(z) = (z^2-v^2)(z^2-g) - v a (z+v) + v b (z-v).
// Swapping a and b gives the magnitude of the negative outer root.
double outer_root(double v, double g, double sqrt_g, double a, double b)
{
    const double v2 = v * v;
    const double c2 = 5 * v2 - g;
    const double c1 = v * (2 * (v2 - g) + b - a);
    const double c0 = -2 * v2 * a;
    // When P(v) = 0, v can be either the inner or the outer root.
    if (a == 0 && c1 >= 0)
        return v;

    // At z = max(v,sqrt(g)) + sqrt(a/2), (z-v)(z^2-g) >= v a.
    // Newton thus starts above the largest root of a real-rooted polynomial.
    // Evaluate in t to retain precision when the root is very close to v.
    double t = max(0.0, sqrt_g - v) + sqrt(0.5 * a);
    for (int i = 0; i < 64; ++i)
    {
        const double value = (((t + 4 * v) * t + c2) * t + c1) * t + c0;
        if (value <= 0)
            break;
        const double derivative = ((4 * t + 12 * v) * t + 2 * c2) * t + c1;
        const double step = value / derivative;
        if (step <= 4 * numeric_limits<double>::epsilon() * (v + t))
            break;
        t = max(0.0, t - step);
    }
    return v + t;
}

struct Speeds
{
    double left, right;
};

Speeds characteristics(const Primitive &q, double va)
{
    const double a = 0.5 * q.w_plus / q.rho, b = 0.5 * q.w_minus / q.rho;
    const double g = GAMMA * q.p / q.rho + 1.5 * (a + b);
    const double va2 = va * va;
    // Scale z by sqrt(C2) before forming the quartic coefficients.
    const double scale = sqrt(va2 + g);
    const double inv_c2 = 1.0 / (va2 + g);
    const double v = va / scale, gas = g * inv_c2;
    double minus, plus;
    if (a == b)
    {
        // Biquadratic, with a nonnegative form of the discriminant.
        const double diff = (va2 - g) * inv_c2;
        const double disc = diff * diff + 4 * v * v * ((a + b) * inv_c2);
        minus = plus = max(va, scale * sqrt(0.5 * (1 + sqrt(disc))));
    }
    else
    {
        const double sqrt_g = sqrt(gas);
        minus = max(va, scale * outer_root(v, gas, sqrt_g, b * inv_c2, a * inv_c2));
        plus = max(va, scale * outer_root(v, gas, sqrt_g, a * inv_c2, b * inv_c2));
    }
    const double margin = HLLC_DELTA * max(minus, plus);
    return {q.u - minus - margin, q.u + plus + margin};
}

// An invalid face must reach the existing RK stage checks outside OpenMP.
Interface invalid_face()
{
    const double nan = numeric_limits<double>::quiet_NaN();
    return {{nan, nan, nan, nan, nan}, nan, numeric_limits<double>::infinity()};
}

Interface fallback(const Side &l, const Side &r, double sl, double sr)
{
    // Keep the HLLC bounds unless the HLL mean itself is inadmissible.
    for (int attempt = 0; attempt < 32; ++attempt)
    {
        Vector mean;
        for (int k = 0; k < 5; ++k)
            mean[k] = (sr * r.U[k] - sl * l.U[k] + l.F[k] - r.F[k]) / (sr - sl);
        if (State{mean[0], mean[1], mean[2], mean[3], mean[4]}.valid())
            return hll_middle(l, r, sl, sr);
        sr = 2 * max(-sl, sr);
        sl = -sr;
    }
    return invalid_face();
}
} // namespace

Interface hllc(const Primitive &left, const Primitive &right, double area)
{
    if (!(area > 0) || !isfinite(area) || !left.valid() || !right.valid())
        return invalid_face();
    const Side l = side(left, area), r = side(right, area);
    const Speeds ls = characteristics(left, l.va), rs = characteristics(right, r.va);
    const double sl = min(ls.left, rs.left), sr = max(ls.right, rs.right);
    const double speed = max(abs(sl), abs(sr));
    if (!(sl < sr) || !isfinite(speed))
        return invalid_face();
    if (sl >= 0)
        return {l.F, left.u, speed};
    if (sr <= 0)
        return {r.F, right.u, speed};

    const double zl = left.rho * (left.u - sl), zr = right.rho * (sr - right.u);
    const double zsum = zl + zr;
    if (!(zsum > 0) || !isfinite(zsum))
        return fallback(l, r, sl, sr);
    const double contact = (zl * left.u + zr * right.u + (l.pressure - r.pressure)) / zsum;
    const double width_l = contact - sl, width_r = sr - contact;
    const double tolerance = 32 * numeric_limits<double>::epsilon() * speed;
    if (!(width_l > tolerance && width_r > tolerance))
        return fallback(l, r, sl, sr);

    const double pressure = l.pressure + zl * (left.u - contact);
    const double rho_l = zl / width_l, rho_r = zr / width_r;
    if (!(rho_l > 0 && rho_r > 0))
        return fallback(l, r, sl, sr);
    const double root_l = sqrt(rho_l), root_r = sqrt(rho_r);
    const double denominator = width_l * root_l + width_r * root_r;
    if (!(denominator > 0) || !isfinite(denominator))
        return fallback(l, r, sl, sr);

    // The two star states share chi_+ and chi_- = w_+/- / sqrt(rho).
    const double chi_plus = ((left.u + l.va - sl) * left.w_plus
                           + (sr - (right.u + r.va)) * right.w_plus) / denominator;
    const double chi_minus = ((left.u - l.va - sl) * left.w_minus
                            + (sr - (right.u - r.va)) * right.w_minus) / denominator;
    const auto star = [&](const Primitive &q, const Side &s, double sk, double rho, double root) {
        const double gas = ((sk - q.u) * s.gas_energy - q.u * s.pressure
                          + contact * pressure) / (sk - contact);
        const double wp = chi_plus * root, wm = chi_minus * root;
        return State{rho, rho * contact, gas + wp + wm, wp, wm};
    };
    const State left_star = star(left, l, sl, rho_l, root_l);
    const State right_star = star(right, r, sr, rho_r, root_r);
    if (!left_star.valid() || !right_star.valid())
        return fallback(l, r, sl, sr);

    // Rankine-Hugoniot flux, not the physical flux evaluated at U*.
    const Side &s = contact >= 0 ? l : r;
    const double sk = contact >= 0 ? sl : sr;
    const State &u = contact >= 0 ? left_star : right_star;
    const Vector ustar{u.rho, u.momentum, u.energy, u.w_plus, u.w_minus};
    Interface face{{}, contact, speed};
    for (int k = 0; k < 5; ++k)
        face.flux[k] = s.F[k] + sk * (ustar[k] - s.U[k]);
    return face;
}
} // namespace riemann
