// Link with hllc.cpp and grid.cpp.
#include "../riemann.h"
#include <cassert>

using namespace riemann;

static void check_flux(const Interface &face, const Vector &expected, double velocity)
{
    assert(abs(face.velocity - velocity) < 1e-12);
    for (int k = 0; k < 5; ++k)
        assert(abs(face.flux[k] - expected[k]) < 1e-12);
}

int main()
{
    // At a contact, total pressure and w_+/- / sqrt(rho) are continuous.
    // A stationary density jump must not generate a diffusive mass flux.
    for (double u : {0.0, 0.1, -0.1})
    {
        const Primitive l{1, u, 0.875, 0.1875, 0.0625};
        const Primitive r{4, u, 0.75, 0.375, 0.125};
        check_flux(hllc(l, r, 1.3), side(u >= 0 ? l : r, 1.3).F, u);
    }

    // Both signs of the outer root, including a missing wave population.
    // For large bulk velocity the returned CFL speed isolates one root.
    for (double wp : {0.0, 0.1, 0.3})
        for (double wm : {0.0, 0.1, 0.3})
            for (double p : {0.03, 0.6, 3.0})
                for (double u : {-8.0, 8.0})
                {
                    const Primitive q{1, u, p, wp, wm};
                    const auto face = hllc(q, q, B); // V_A = 1
                    check_flux(face, side(q, B).F, u);
                    if (HLLC_DELTA != 0)
                        continue;
                    const double z = copysign(face.speed - abs(u), u);
                    const double c2 = GAMMA * p + 1 + 0.75 * (wp + wm);
                    const double c1 = 0.5 * (wp - wm);
                    const double c0 = GAMMA * p + 0.25 * (wp + wm);
                    assert(abs(z) >= 1 - 1e-12);
                    assert(abs(((z * z - c2) * z - c1) * z + c0) < 1e-11);
                    // A zero wave can place an inner root exactly at +/-V_A.
                    assert((4 * z * z - 2 * c2) * z * z - c1 * z >= -1e-11);
                }

    if (HLLC_DELTA == 0 && GAMMA == 5.0 / 3.0)
    {
        // Independent reference: bisect the unshifted quartic and use the
        // weighted HLL mean. Mirror the data to select the right star too.
        const Primitive l{1, 0.15, 0.4, 0.12, 0.02}, r{0.7, -0.05, 0.2, 0.04, 0.08};
        const Vector flux{0.1592981703021324, 0.48028963552232384, 0.20541155028654318,
                          0.13711430599722962, -0.1017611815611142};
        const double contact = 0.16043413053964062;
        check_flux(hllc(l, r, B), flux, contact);
        const auto mirror = [](Primitive q) {
            q.u = -q.u;
            swap(q.w_plus, q.w_minus);
            return q;
        };
        check_flux(hllc(mirror(r), mirror(l), B),
                   {-flux[0], flux[1], -flux[2], -flux[4], -flux[3]}, -contact);

        // Negative gas pressure in the unselected left star requires HLL.
        const Primitive a{1, -0.3, 0.001, 1, 1}, b{1, 0.3, 0.3, 1, 1};
        const double area = 10 * B;
        const double sl = -hllc(a, a, area).speed, sr = hllc(b, b, area).speed;
        const auto expected = hll_middle(side(a, area), side(b, area), sl, sr);
        check_flux(hllc(a, b, area), expected.flux, expected.velocity);
    }
    cout << "HLLC checks passed.\n";
}
