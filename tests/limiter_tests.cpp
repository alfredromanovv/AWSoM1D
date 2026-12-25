// Includes solver internals; link with simulation sources except solver.cpp and main.cpp.
#include "../solver.cpp"
#include <cassert>

int main()
{
    for (auto limiter : {SlopeLimiter::Minmod, SlopeLimiter::VanLeer, SlopeLimiter::FirstOrder})
    {
        assert(limited_slope(1, -2, limiter) == 0);
        assert(limited_slope(-1, 2, limiter) == 0);
        assert(limited_slope(0, 2, limiter) == 0);
        assert(limited_slope(2, 0, limiter) == 0);
        const double expected = limiter == SlopeLimiter::Minmod ? 1.0 :
                                limiter == SlopeLimiter::VanLeer ? 1.5 : 0.0;
        assert(limited_slope(1, 3, limiter) == expected);
        assert(limited_slope(3, 1, limiter) == expected);
        assert(limited_slope(-1, -3, limiter) == -expected);
        assert(limited_slope(2, 2, limiter) == (limiter == SlopeLimiter::FirstOrder ? 0 : 2));
    }
    assert(isfinite(limited_slope(1e308, 1e308, SlopeLimiter::VanLeer)));

    // Linear data must reconstruct exactly on uniform and stretched grids.
    for (double ratio : {1.0, 1.1})
    {
        Grid grid;
        grid.create(10, 2, 1, 2, ratio);
        vector<Primitive> q(grid.size());
        const Primitive base{1, 3, THETA, OMEGA_0, 1};
        const auto linear = [&](double r) {
            const double x = r - grid.face(grid.begin()).r;
            return Primitive{base.rho + x, base.u + x, base.p + x,
                             base.w_plus + x, base.w_minus + x};
        };
        for (int i = grid.begin(); i < grid.end(); ++i)
        {
            q[i] = linear(grid.cell(i).r);
            grid.set_state(i, q[i].to_conservative());
        }
        apply_boundary_conditions(grid);
        vector<Edges> all_edges(grid.size());
        for (int i = grid.begin(); i < grid.end(); ++i)
        {
            const auto edges = all_edges[i] = reconstruct(grid, q, i);
            const auto left = SLOPE_LIMITER == SlopeLimiter::FirstOrder ? q[i] : linear(grid.face(i).r);
            const auto right = SLOPE_LIMITER == SlopeLimiter::FirstOrder ? q[i] : linear(grid.face(i + 1).r);
            for (auto field : {&Primitive::rho, &Primitive::u, &Primitive::p, &Primitive::w_plus, &Primitive::w_minus})
            {
                assert(abs(edges.left.*field - left.*field) < 1e-12);
                assert(abs(edges.right.*field - right.*field) < 1e-12);
            }
        }
        if (SLOPE_LIMITER != SlopeLimiter::FirstOrder)
        {
            Work work(grid.size());
            evaluate(grid, work);
            for (int i : {grid.begin(), grid.end()})
            {
                const auto exact = linear(grid.face(i).r);
                const auto flux = hll(exact, exact, grid.face(i).area);
                for (int k = 0; k < 5; ++k)
                    assert(abs(work.faces[i].flux[k] - flux.flux[k]) < 1e-11);
            }
        }

        // A curved, supersonic profile separates the reconstructed mean from
        // both the cell-center mean and the upwind Riemann velocity.
        for (int i = grid.begin(); i < grid.end(); ++i)
        {
            const double r = grid.cell(i).r;
            grid.set_state(i, Primitive{1, 3 + r * r, 1, 0.01, 0.01}.to_conservative());
        }
        apply_boundary_conditions(grid);
        Work work(grid.size());
        evaluate(grid, work);
        assert(work.faces[grid.begin()].divergence_velocity == work.edges[grid.begin()].left.u);
        assert(work.faces[grid.end()].divergence_velocity == work.edges[grid.end() - 1].right.u);
        for (int i = grid.begin() + 1; i < grid.end(); ++i)
        {
            const double expected = 0.5 * (work.edges[i - 1].right.u + work.edges[i].left.u);
            assert(abs(work.faces[i].divergence_velocity - expected) < 1e-12);
        }
    }
    cout << "Limiter checks passed: " << LIMITER_NAME << '\n';
}
