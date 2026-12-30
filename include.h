#pragma once

#define _USE_MATH_DEFINES
#include <iostream>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <cstring>
#include <cstdlib>
#include <cstdio>
#include <ctime>
#include <cmath>
#include <stdexcept>
#include <string>
#include <algorithm>
#include <random>
#include <vector>
#include <atomic>
#include <chrono>

#ifdef _OPENMP
#include <omp.h>
#endif

using namespace std;

#define HANDLE_ERROR(msg) \
    do { \
        cerr << "Error: " << msg << "\nFile: " << __FILE__ \
                  << "\nLine: " << __LINE__ << endl; \
        throw runtime_error(msg); \
    } while (0)

extern atomic<bool> g_stop;

//// All physical quantities, coordinates, and times below are dimensionless.
//
//// Optional Kopp-Holzer flux-tube expansion, normalized at the inner boundary.
//constexpr bool SUPER_RADIAL_EXPANSION = true;
//constexpr double EXPANSION_F_MAX = 6.5;
//constexpr double EXPANSION_R = 1.3;
//constexpr double EXPANSION_SIGMA = 0.25;
//static_assert(EXPANSION_F_MAX >= 1 && EXPANSION_R > 0 && EXPANSION_SIGMA > 0);

// Solar wind
// constexpr double GAMMA = 5.0 / 3.0;
// constexpr double THETA = 0.003632146086;
// constexpr double B = 0.7063;  // (0.353131421 - 10 G) (was: 1.412525685) (0.7063 - 20G) (1.4126 - 40G)
// constexpr double D_1 = 30.0; // 27.82800000
// constexpr double OMEGA_0 = 0.0007620135148; //0.00007620135148 0.0007620135148
// constexpr bool ENABLE_REFLECTION = true;

constexpr double GAMMA = 5.0 / 3.0;
constexpr double THETA = 0.003632146086;
constexpr double B = 1.4; 
// D(r) = D_1 + (D_2 - D_1) * (1 + tanh((r - D_R0) / D_DELTA_R)) / 2.
constexpr double D_1 = 60.0;       // Inner value.
constexpr double D_2 = D_1;        // Outer value. Keep D_1 for a uniform profile.
constexpr double D_R0 = 1.5;       // Transition midpoint in solar radii.
constexpr double D_DELTA_R = 0.1;  // Positive transition scale in solar radii.
constexpr double OMEGA_0 = 0.1;
constexpr bool ENABLE_REFLECTION = true;
// Reflection only: TAU = 0 uses instantaneous VA. TAU > 0 smooths VA in time (try 0.2-1.0).
constexpr double TAU = 0.5;
static_assert(TAU >= 0.0);
constexpr bool SMOOTH_REFLECTION = ENABLE_REFLECTION && TAU > 0.0;

constexpr bool SUPER_RADIAL_EXPANSION = true;
constexpr double EXPANSION_F_MAX = 6.5;
constexpr double EXPANSION_R = 1.3;
constexpr double EXPANSION_SIGMA = 0.25;

// One-dimensional radial grid.
constexpr int NX = 800;                    // Number of physical cells. 1280
constexpr int NG = 2;                      // Number of ghost layers on each side.
constexpr double R_MIN = 1.0;               // Inner boundary at the solar surface.
constexpr double R_MAX = 54.0;              // Outer boundary in solar-radius units.
constexpr double GRID_RATIO = 1.008;        // Adjacent cell width ratio; 1 gives a uniform grid.


// Dimensionless initial gas and wave profiles.
constexpr double U_PH_INITIAL = 0.015;
constexpr double U_INITIAL_RISE = 2.975;
constexpr double U_INITIAL_SCALE = 3.0;
constexpr double RHO_INITIAL_SCALE = 0.15;
constexpr double RHO_INITIAL_FLOOR = 1e-8;
constexpr double T_PH_INITIAL = 1.0;
constexpr double T_INITIAL_RISE = 0.0;      // Uniform initial T/T_0 = 1 (50,000 K).
constexpr double T_INITIAL_SCALE = 0.3;
constexpr double T_INITIAL_RADIAL_EXPONENT = -0.25;
constexpr double W_PLUS_INITIAL_AREA_EXPONENT = -1.2;
constexpr double W_MINUS_INITIAL_RATIO = 0.02;
constexpr double W_MINUS_INITIAL_SCALE = 0.5;
static_assert(U_PH_INITIAL > 0 && U_INITIAL_RISE >= 0 && U_INITIAL_SCALE > 0);
static_assert(RHO_INITIAL_SCALE > 0 && RHO_INITIAL_FLOOR > 0);
static_assert(T_PH_INITIAL > 0 && T_INITIAL_RISE >= 0 && T_INITIAL_SCALE > 0);
static_assert(W_MINUS_INITIAL_RATIO >= 0 && W_MINUS_INITIAL_SCALE > 0);

// Dimensionless solver settings.
enum class SlopeLimiter { Minmod, VanLeer, FirstOrder };
// ===== ВЫБОР ОГРАНИЧИТЕЛЯ =====
// В строке SLOPE_LIMITER ниже поставьте один из вариантов:
//   SlopeLimiter::Minmod     — minmod, более сглаживающий ограничитель.
//   SlopeLimiter::VanLeer    — van Leer, менее сглаживающий ограничитель.
//   SlopeLimiter::FirstOrder — первый порядок по пространству (нулевые наклоны).
// Minmod и VanLeer дают второй порядок по пространству на гладких участках.
// По времени во всех вариантах используется SSP-RK2.
// После изменения пересоберите проект и запустите расчёт заново.
constexpr SlopeLimiter SLOPE_LIMITER = SlopeLimiter::VanLeer;

// Название для parameters.txt определяется автоматически.
static_assert(SLOPE_LIMITER == SlopeLimiter::Minmod || SLOPE_LIMITER == SlopeLimiter::VanLeer ||
              SLOPE_LIMITER == SlopeLimiter::FirstOrder);
constexpr const char* LIMITER_NAME = SLOPE_LIMITER == SlopeLimiter::Minmod ? "minmod" :
                                   SLOPE_LIMITER == SlopeLimiter::VanLeer ? "vanleer" : "first_order";
enum class FluxMethod { HLL, HLLC };
constexpr FluxMethod FLUX_METHOD = FluxMethod::HLLC; // FluxMethod::HLL or FluxMethod::HLLC
constexpr double HLLC_DELTA = 0.0; // Relative margin on the outer characteristics.
static_assert(FLUX_METHOD == FluxMethod::HLL || FLUX_METHOD == FluxMethod::HLLC);
static_assert(HLLC_DELTA >= 0.0);
constexpr const char* RIEMANN_SOLVER = FLUX_METHOD == FluxMethod::HLL ? "HLL" : "HLLC";
constexpr bool LIMIT_SOURCE_STEP = false; // Enable the explicit source time-step restriction.
#define ENABLE_STEP_DIAGNOSTICS 1 // 1: write step_diagnostics.txt; 0: compile out retry diagnostics.
constexpr double SOURCE_CFL = 0.5;
constexpr double END_TIME = 1200.0; // Absolute final time, including restarted runs.
inline constexpr char TIME_INTEGRATOR[] = "SSP-RK2";
constexpr int SCHEME_ORDER = SLOPE_LIMITER == SlopeLimiter::FirstOrder ? 1 : 2; // Spatial order; time remains SSP-RK2.
constexpr double CFL_NUMBER = 0.45;
constexpr double PRINT_INTERVAL = 0.5;      // Simulation-time interval between progress reports.
constexpr double OUTPUT_INTERVAL = 0.5;     // Simulation-time interval between profile outputs.
constexpr double CONVERGENCE_TOL = 1e-8;     // Threshold for max |L_k|/(1+|U_k|) over cells and components.
constexpr int CONV_NEEDED = 7;              // Required consecutive successful convergence checks.

// Parent directory for run1, run2, etc. Empty uses the launch directory.
// Example: LR"(D:\AWSoM1D\Results)"
inline constexpr wchar_t OUTPUT_ROOT[] = LR"(/home/potokin/AWSoM1D-HLLC/Runs)";

// An empty restart path selects initialization from the profiles above.
inline constexpr char RESTART_FILE[] = ""; ///home/potokin/AWSoM1D-HLLC/Runs/run55/restart.dat /home/potokin/AWSoM1D-HLLC/Runs/run11/restart.dat
inline constexpr char SAVE_FILE[] = "restart.dat";
