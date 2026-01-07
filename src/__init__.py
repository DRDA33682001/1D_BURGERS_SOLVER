"""
1D Viscous Burgers Equation Solver Package

Modules:
    solver          - Core numerical solver
    exact_solutions - Analytical solutions for verification
    verification    - Systematic verification tests
    plots           - Visualization functions
"""

from .solver import solve_burgers, compute_first_derivative, compute_second_derivative
from .exact_solutions import get_manufactured_solution, inviscid_exact_solution, compute_breaking_time
from .verification import run_all_verification_tests
from .plots import (plot_solution_evolution, plot_convergence, plot_timestep_convergence,
                    plot_steepening, plot_steepening_progression, plot_gradient_evolution,
                    plot_mms_verification, plot_forcing_effect, plot_viscous_decay,
                    plot_conservative_comparison, plot_cfl_stability, plot_cfl_solutions)
