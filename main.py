"""
1D Viscous Burgers Equation Solver


Main entry point for running verification tests and generating plots.

Usage:
    python main.py

Output:
    - Console output with verification results
    - Plots saved to results/ folder
"""

import os
import sys
import numpy as np
import matplotlib.pyplot as plt

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from solver import solve_burgers
from verification import run_all_verification_tests
from plots import (plot_solution_evolution, plot_convergence,
                   plot_timestep_convergence, plot_steepening,
                   plot_steepening_progression, plot_gradient_evolution,
                   plot_mms_verification, plot_forcing_effect, plot_viscous_decay,
                   plot_conservative_comparison, plot_cfl_stability, plot_cfl_solutions)


def main():
    """Run all verification tests and generate plots."""
    
    
    print("1D VISCOUS BURGERS EQUATION SOLVER")
    
    
    # Create results folder if it doesn't exist
    results_folder = "results"
    if not os.path.exists(results_folder):
        os.makedirs(results_folder)
        print(f"\nCreated folder: {results_folder}/")
    
    # Run all verification tests
    results = run_all_verification_tests()
    
    # Unpack results
    nx_list, grid_errors = results['grid']
    dt_list, dt_errors = results['timestep']
    result_mms = results['mms']
    result_unforced, result_forced = results['forcing']
    viscous_results = results['viscous']
    result_steep, T_b = results['steepening']
    result_cons, result_noncons = results['conservative']
    cfl_results = results['cfl']
    
    # Generate plots
    print("\n")
    print("GENERATING PLOTS")
    
    
    # 1. Viscous solution evolution (unforced decay)
    result_viscous = solve_burgers(
        nx=128, L=1.0, nu=0.01, t_final=1.0,
        u0_func=lambda x: np.sin(2*np.pi*x),
        cfl=0.5, verbose=False
    )
    plot_solution_evolution(result_viscous, 
                           title='Viscous Solution Evolution (Unforced)',
                           filename=f'{results_folder}/solution_evolution.png')
    
    # 2. Grid convergence
    plot_convergence(nx_list, grid_errors[2], grid_errors[4], 
                    filename=f'{results_folder}/grid_convergence.png')
    
    # 3. Timestep convergence
    plot_timestep_convergence(dt_list, dt_errors,
                              filename=f'{results_folder}/timestep_convergence.png')
    
    # 4. MMS verification plot
    plot_mms_verification(result_mms, result_mms['u_exact_func'],
                         filename=f'{results_folder}/mms_verification.png')
    
    # 5. Forcing effect plot
    plot_forcing_effect(result_unforced, result_forced, 
                       result_forced['u_exact_func'],
                       filename=f'{results_folder}/forcing_effect.png')
    
    # 6. Viscous decay plot
    plot_viscous_decay(viscous_results, filename=f'{results_folder}/viscous_decay.png')
    
    # 7. Wave steepening plots (inviscid)
    plot_steepening(result_steep, T_b, filename=f'{results_folder}/wave_steepening.png')
    plot_steepening_progression(result_steep, T_b, filename=f'{results_folder}/steepening_progression.png')
    plot_gradient_evolution(result_steep, T_b, filename=f'{results_folder}/gradient_evolution.png')
    
    # 8. Conservative vs non-conservative comparison
    plot_conservative_comparison(result_cons, result_noncons, 
                                  filename=f'{results_folder}/conservative_comparison.png')
    
    # 9. CFL stability analysis
    plot_cfl_stability(cfl_results, filename=f'{results_folder}/cfl_stability.png')
    plot_cfl_solutions(cfl_results, filename=f'{results_folder}/cfl_solutions.png')
    
    # Print summary
    print("\n")
    print(f"PLOTS SAVED TO: {results_folder}/")
    print("""
    Core Verification Plots:
    1. grid_convergence.png       - Spatial accuracy (2nd & 4th order)
    2. timestep_convergence.png   - Temporal accuracy (RK4)
    3. mms_verification.png       - MMS: numerical vs exact
    4. forcing_effect.png         - Forced vs unforced comparison
    5. viscous_decay.png          - Viscous decay rate verification
    6. solution_evolution.png     - Viscous solution decay
    7. wave_steepening.png        - Inviscid steepening vs exact
    8. steepening_progression.png - Wave profiles over time
    9. gradient_evolution.png     - Gradient growth
    10. conservative_comparison.png - Conservative vs non-conservative form
    11. cfl_stability.png           - CFL stability diagram
    12. cfl_solutions.png           - Solutions at different CFL numbers
    """)
    
    
    print("ALL COMPLETE")

    
    # Show plots interactively (comment out for batch mode)
    # plt.show()


if __name__ == "__main__":
    main()
