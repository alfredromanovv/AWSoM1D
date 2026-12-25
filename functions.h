#pragma once

#include "include.h"
#include "grid.h"
#include <cstdint>

// Updated by the solver only after a complete accepted step (also on restart).
extern double g_time;
extern uint64_t g_step;

// Handlers only request a stop. The main function performs saving.
void install_signal_handlers();

// Simulation setup.
void load_parameters();
void create_grid();
// Physical cells first, then ghost cells; both operate on the supplied grid.
void set_initial_conditions(Grid& grid);
void apply_entropy_pulse(Grid& grid);
State photospheric_boundary_state(const State& interior);
void apply_boundary_conditions(Grid& grid);
void load_state(const string& filename);

// Construct before perturbing the grid, then sample the evolving solution.
class PulseDiagnostics {
public:
    explicit PulseDiagnostics(const Grid& equilibrium);
    void sample(const Grid& grid, double time);

private:
    vector<State> reference;
    int probe_index = 0;
    int radial_end = 0;
    ofstream probe, spacetime;
};

// Simulation and shutdown.
void calculate(PulseDiagnostics* pulse = nullptr);
double dissipation_stiffness(const Grid& grid);
void output_results();
// Call at output times; time is dimensionless. Files are written in the working directory.
void save_results(const Grid& grid, double time, uint64_t step);
void save_initial_results(const Grid& grid, double time, uint64_t step);
void save_final_results(const Grid& grid, double time, uint64_t step);
void save_state(const string& filename);
