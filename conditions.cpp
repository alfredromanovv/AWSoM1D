#include "functions.h"

namespace {
State hydrostatic_state(double r)
{
    const double rho = exp((1.0 / r - 1.0) / THETA);
    return State::from_primitive(rho, 0.0, 1.0, 0.0, 0.0);
}
}

// Initialize physical cells. Ghosts are set separately by the boundary conditions.
void set_initial_conditions(Grid& grid)
{
    if (grid.size() == 0 || grid.face(grid.begin()).r < 1.0)
        throw logic_error("Initial profiles require a grid with r >= 1.");
    for (int i = grid.begin(); i < grid.end(); ++i) {
        grid.set_state(i, hydrostatic_state(grid.cell(i).r));
    }
}

State photospheric_boundary_state(const State&)
{
    // Equilibrium at the photosphere (r = 1), also used by diagnostics.
    return hydrostatic_state(1.0);
}

void apply_boundary_conditions(Grid& grid)
{
    if (grid.size() == 0)
        throw logic_error("Create the grid before applying boundary conditions.");
    const int ghosts = grid.begin();
    if (ghosts == 0)
        return;
    const State left = grid.cell(grid.begin()).state;
    const State right = grid.cell(grid.end() - 1).state;
    if (!left.valid() || !right.valid())
        throw logic_error("Set physical states before applying boundary conditions.");
    // Continue the analytical equilibrium into both ghost regions at every RK stage.
    // With the default two layers, a separate OpenMP team would cost more than copying.
    for (int j = 0; j < ghosts; ++j) {
        grid.set_state(j, hydrostatic_state(grid.cell(j).r));
        const int outer = grid.end() + j;
        grid.set_state(outer, hydrostatic_state(grid.cell(outer).r));
    }
}
