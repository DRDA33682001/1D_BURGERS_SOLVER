# Plotting Functions for Burgers Equation Solver

import numpy as np
import matplotlib.pyplot as plt
from typing import Dict, List, Optional

from solver import compute_first_derivative
from exact_solutions import inviscid_exact_solution

# LaTeX-style rendering settings
plt.rcParams['mathtext.fontset'] = 'stix'
plt.rcParams['font.family'] = 'STIXGeneral'
plt.rcParams['font.size'] = 12


def plot_solution_evolution(result: Dict, n_times: int = 5, 
                           title: str = "Viscous Solution Evolution (Unforced)",
                           filename: Optional[str] = None):
    # Plot solution at multiple time levels
    fig, ax = plt.subplots(figsize=(10, 6))
    
    n_saved = len(result['t'])
    indices = np.linspace(0, n_saved - 1, n_times, dtype=int)
    colors = plt.cm.viridis(np.linspace(0, 0.9, n_times))
    
    for i, idx in enumerate(indices):
        t = result['t'][idx]
        u = result['u'][idx]
        ax.plot(result['x'], u, '-', color=colors[i], linewidth=2, label=f'$t = {t:.3f}$')
    
    ax.set_xlabel(r'$x$', fontsize=14)
    ax.set_ylabel(r'$u(x, t)$', fontsize=14)
    ax.set_title(title, fontsize=14)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if filename:
        plt.savefig(filename, dpi=150, bbox_inches='tight')
        print(f"Saved: {filename}")
    
    return fig, ax


def plot_convergence(nx_list: List[int], errors_2nd: List[float], 
                    errors_4th: List[float], filename: Optional[str] = None):
    # Plot grid convergence results (log-log)
    fig, ax = plt.subplots(figsize=(8, 6))
    
    dx_list = [1.0/nx for nx in nx_list]
    
    # Data points
    ax.loglog(dx_list, errors_2nd, 'bo-', linewidth=2, markersize=8, label='2nd order')
    ax.loglog(dx_list, errors_4th, 'rs-', linewidth=2, markersize=8, label='4th order')
    
    # Reference slopes
    dx_ref = np.array([dx_list[0], dx_list[-1]])
    ax.loglog(dx_ref, errors_2nd[0]*(dx_ref/dx_ref[0])**2, 'b--', alpha=0.5, label=r'$\mathcal{O}(\Delta x^2)$')
    ax.loglog(dx_ref, errors_4th[0]*(dx_ref/dx_ref[0])**4, 'r--', alpha=0.5, label=r'$\mathcal{O}(\Delta x^4)$')
    
    ax.set_xlabel(r'Grid Spacing $\Delta x$', fontsize=14)
    ax.set_ylabel(r'$L_2$ Error', fontsize=14)
    ax.set_title('Grid Convergence Study (Spatial Accuracy)', fontsize=14)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3, which='both')
    
    plt.tight_layout()
    
    if filename:
        plt.savefig(filename, dpi=150, bbox_inches='tight')
        print(f"Saved: {filename}")
    
    return fig, ax


def plot_timestep_convergence(dt_list: List[float], errors: List[float],
                              filename: Optional[str] = None):
    # Plot timestep convergence results (log-log)
    fig, ax = plt.subplots(figsize=(8, 6))
    
    # Filter out invalid errors
    valid_idx = [i for i, e in enumerate(errors) if e > 0 and not np.isnan(e)]
    dt_valid = [dt_list[i] for i in valid_idx]
    errors_valid = [errors[i] for i in valid_idx]
    
    ax.loglog(dt_valid, errors_valid, 'go-', linewidth=2, markersize=8, label='RK4')
    
    # Reference slope
    if len(dt_valid) >= 2:
        dt_ref = np.array([dt_valid[0], dt_valid[-1]])
        ax.loglog(dt_ref, errors_valid[0]*(dt_ref/dt_ref[0])**4, 'g--', alpha=0.5, label=r'$\mathcal{O}(\Delta t^4)$')
    
    ax.set_xlabel(r'Timestep $\Delta t$', fontsize=14)
    ax.set_ylabel(r'$L_2$ Error', fontsize=14)
    ax.set_title('Timestep Convergence Study (Temporal Accuracy)', fontsize=14)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3, which='both')
    
    plt.tight_layout()
    
    if filename:
        plt.savefig(filename, dpi=150, bbox_inches='tight')
        print(f"Saved: {filename}")
    
    return fig, ax


def plot_steepening(result: Dict, T_b: float, filename: Optional[str] = None):
    # Plot wave steepening with comparison to exact solution
    times = [0, 0.25*T_b, 0.5*T_b, 0.75*T_b, 0.9*T_b]
    
    fig, axes = plt.subplots(2, 3, figsize=(12, 8))
    
    # Plot solution at each time
    for i, t_target in enumerate(times):
        if i >= 5:
            break
        ax = axes[0, i] if i < 3 else axes[1, i-3]
        
        idx = np.argmin(np.abs(result['t'] - t_target))
        t_actual = result['t'][idx]
        u_num = result['u'][idx]
        u_exact = inviscid_exact_solution(result['x'], t_actual)
        
        ax.plot(result['x'], u_num, 'b-', linewidth=2, label='Numerical')
        ax.plot(result['x'], u_exact, 'r--', linewidth=1.5, label='Exact')
        ax.set_xlabel(r'$x$', fontsize=12)
        ax.set_ylabel(r'$u$', fontsize=12)
        ax.set_title(f'$t = {t_actual:.3f}$ ($t/T_b = {t_actual/T_b:.2f}$)', fontsize=11)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
        ax.set_ylim([-1.3, 1.3])
    
    # Characteristics diagram in last panel
    ax_char = axes[1, 2]
    x0_chars = np.linspace(0, 1, 15)
    t_chars = np.linspace(0, T_b, 50)
    
    for x0 in x0_chars:
        u0 = np.sin(2 * np.pi * x0)
        x_char = (x0 + u0 * t_chars) % 1.0
        ax_char.plot(t_chars, x_char, 'b-', linewidth=0.5, alpha=0.7)
    
    ax_char.axvline(x=T_b, color='r', linestyle='--', linewidth=2, label=f'$T_b = {T_b:.3f}$')
    ax_char.set_xlabel(r'$t$', fontsize=12)
    ax_char.set_ylabel(r'$x$', fontsize=12)
    ax_char.set_title(r'Characteristics ($dx/dt = u$)', fontsize=11)
    ax_char.legend(fontsize=9)
    ax_char.grid(True, alpha=0.3)
    
    plt.suptitle('Inviscid Burgers: Nonlinear Wave Steepening', fontsize=14)
    plt.tight_layout()
    
    if filename:
        plt.savefig(filename, dpi=150, bbox_inches='tight')
        print(f"Saved: {filename}")
    
    return fig, axes


def plot_steepening_progression(result: Dict, T_b: float, filename: Optional[str] = None):
    # Single figure showing steepening progression
    fig, ax = plt.subplots(figsize=(10, 6))
    
    times = [0, 0.25*T_b, 0.5*T_b, 0.75*T_b, 0.9*T_b]
    colors = plt.cm.plasma(np.linspace(0, 0.9, len(times)))
    
    for i, t_target in enumerate(times):
        idx = np.argmin(np.abs(result['t'] - t_target))
        t_actual = result['t'][idx]
        u_num = result['u'][idx]
        
        ax.plot(result['x'], u_num, '-', color=colors[i], linewidth=2,
                label=f'$t/T_b = {t_actual/T_b:.2f}$')
    
    ax.set_xlabel(r'$x$', fontsize=14)
    ax.set_ylabel(r'$u(x,t)$', fontsize=14)
    ax.set_title(r'Nonlinear Wave Steepening: $u(x,0) = \sin(2\pi x)$', fontsize=14)
    ax.legend(loc='upper left', fontsize=11)
    ax.grid(True, alpha=0.3)
    ax.set_xlim([0, 1])
    ax.set_ylim([-1.3, 1.3])
    
    # Annotation for steepening region
    ax.annotate(r'Wave steepens as $t \rightarrow T_b$', 
                xy=(0.55, -0.3), fontsize=11,
                xytext=(0.15, -0.9), 
                arrowprops=dict(arrowstyle='->', color='gray', lw=1.5),
                bbox=dict(boxstyle='round,pad=0.3', facecolor='wheat', alpha=0.7))
    
    plt.tight_layout()
    
    if filename:
        plt.savefig(filename, dpi=150, bbox_inches='tight')
        print(f"Saved: {filename}")
    
    return fig, ax


def plot_gradient_evolution(result: Dict, T_b: float, filename: Optional[str] = None):
    # Plot maximum gradient vs time showing steepening
    fig, ax = plt.subplots(figsize=(8, 6))
    
    times = []
    max_grads = []
    
    for idx in range(len(result['t'])):
        t = result['t'][idx]
        u = result['u'][idx]
        dudx = compute_first_derivative(u, result['dx'], order=4)
        max_grad = np.max(np.abs(dudx))
        
        times.append(t)
        max_grads.append(max_grad)
    
    ax.plot(np.array(times)/T_b, max_grads, 'b-', linewidth=2)
    ax.axvline(x=1.0, color='r', linestyle='--', linewidth=2, label=r'Breaking time $T_b$')
    
    ax.set_xlabel(r'$t / T_b$', fontsize=14)
    ax.set_ylabel(r'$\max|\partial u/\partial x|$', fontsize=14)
    ax.set_title('Gradient Growth (Wave Steepening)', fontsize=14)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if filename:
        plt.savefig(filename, dpi=150, bbox_inches='tight')
        print(f"Saved: {filename}")
    
    return fig, ax


def plot_mms_verification(result: Dict, u_exact_func, filename: Optional[str] = None):
    # Plot MMS verification: numerical vs exact solution
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    
    times_to_plot = [0.0, 0.5, 1.0]
    
    for i, t_target in enumerate(times_to_plot):
        ax = axes[i]
        idx = np.argmin(np.abs(result['t'] - t_target))
        t_actual = result['t'][idx]
        
        u_num = result['u'][idx]
        u_exact = u_exact_func(result['x'], t_actual)
        
        ax.plot(result['x'], u_num, 'b-', linewidth=2, label='Numerical')
        ax.plot(result['x'], u_exact, 'r--', linewidth=2, label='Exact (MMS)')
        
        error = np.max(np.abs(u_num - u_exact))
        ax.set_title(f'$t = {t_actual:.2f}$, max error $= {error:.2e}$', fontsize=12)
        ax.set_xlabel(r'$x$', fontsize=12)
        ax.set_ylabel(r'$u$', fontsize=12)
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)
    
    plt.suptitle('MMS Verification: Numerical vs Manufactured Solution', fontsize=14)
    plt.tight_layout()
    
    if filename:
        plt.savefig(filename, dpi=150, bbox_inches='tight')
        print(f"Saved: {filename}")
    
    return fig, axes


def plot_forcing_effect(result_unforced: Dict, result_forced: Dict, 
                        u_exact_func, filename: Optional[str] = None):
    # Plot comparison of forced vs unforced solutions
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    times = [0, 0.5, 1.0, 1.5, 2.0]
    
    # Top left: Unforced solution evolution
    ax = axes[0, 0]
    colors = plt.cm.Blues(np.linspace(0.3, 0.9, len(times)))
    for i, t_target in enumerate(times):
        idx = np.argmin(np.abs(result_unforced['t'] - t_target))
        ax.plot(result_unforced['x'], result_unforced['u'][idx], 
                color=colors[i], linewidth=2, label=f'$t = {result_unforced["t"][idx]:.2f}$')
    ax.set_xlabel(r'$x$', fontsize=12)
    ax.set_ylabel(r'$u$', fontsize=12)
    ax.set_title('Unforced: Solution Decays', fontsize=12)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    
    # Top right: Forced solution evolution
    ax = axes[0, 1]
    colors = plt.cm.Reds(np.linspace(0.3, 0.9, len(times)))
    for i, t_target in enumerate(times):
        idx = np.argmin(np.abs(result_forced['t'] - t_target))
        ax.plot(result_forced['x'], result_forced['u'][idx], 
                color=colors[i], linewidth=2, label=f'$t = {result_forced["t"][idx]:.2f}$')
    ax.set_xlabel(r'$x$', fontsize=12)
    ax.set_ylabel(r'$u$', fontsize=12)
    ax.set_title('Forced (MMS): Solution Maintained', fontsize=12)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    
    # Bottom left: Amplitude comparison
    ax = axes[1, 0]
    amp_unforced = [np.max(np.abs(result_unforced['u'][i])) for i in range(len(result_unforced['t']))]
    amp_forced = [np.max(np.abs(result_forced['u'][i])) for i in range(len(result_forced['t']))]
    
    ax.plot(result_unforced['t'], amp_unforced, 'b-', linewidth=2, label='Unforced')
    ax.plot(result_forced['t'], amp_forced, 'r-', linewidth=2, label='Forced')
    ax.set_xlabel(r'Time $t$', fontsize=12)
    ax.set_ylabel(r'$\max|u|$', fontsize=12)
    ax.set_title('Amplitude Comparison', fontsize=12)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    
    # Bottom right: Error in forced solution
    ax = axes[1, 1]
    errors = []
    times_err = []
    for idx in range(len(result_forced['t'])):
        t = result_forced['t'][idx]
        u_num = result_forced['u'][idx]
        u_exact = u_exact_func(result_forced['x'], t)
        err = np.sqrt(result_forced['dx'] * np.sum((u_num - u_exact)**2))
        errors.append(err)
        times_err.append(t)
    
    ax.semilogy(times_err, errors, 'g-', linewidth=2)
    ax.set_xlabel(r'Time $t$', fontsize=12)
    ax.set_ylabel(r'$L_2$ Error', fontsize=12)
    ax.set_title('Forced Solution: Error vs Exact (MMS)', fontsize=12)
    ax.grid(True, alpha=0.3)
    
    plt.suptitle('Effect of Forcing Term', fontsize=14)
    plt.tight_layout()
    
    if filename:
        plt.savefig(filename, dpi=150, bbox_inches='tight')
        print(f"Saved: {filename}")
    
    return fig, axes


def plot_viscous_decay(results: Dict, filename: Optional[str] = None):
    # Plot viscous decay for different viscosities
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    colors = {'0.1': 'b', '0.05': 'g', '0.01': 'r'}
    
    # Left: Solution profiles at final time
    ax = axes[0]
    for nu, result in results.items():
        color = colors.get(str(nu), 'k')
        ax.plot(result['x'], result['u'][-1], color=color, linewidth=2, 
                label=f'$\\nu = {nu}$')
        ax.plot(result['x'], result['u'][0], color=color, linewidth=1, 
                linestyle='--', alpha=0.5)
    
    ax.set_xlabel(r'$x$', fontsize=12)
    ax.set_ylabel(r'$u$', fontsize=12)
    ax.set_title('Final vs Initial Solution (dashed)', fontsize=12)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    
    # Right: Amplitude decay over time
    ax = axes[1]
    L = 1.0
    k = 2 * np.pi / L
    
    for nu, result in results.items():
        color = colors.get(str(nu), 'k')
        
        # Numerical amplitude
        amp = [np.max(np.abs(result['u'][i])) for i in range(len(result['t']))]
        ax.plot(result['t'], amp, color=color, linewidth=2, label=f'Numerical ($\\nu={nu}$)')
        
        # Theoretical decay: A*exp(-nu*k^2*t)
        amp_theory = amp[0] * np.exp(-nu * k**2 * result['t'])
        ax.plot(result['t'], amp_theory, color=color, linewidth=1.5, 
                linestyle='--', alpha=0.7)
    
    ax.set_xlabel(r'Time $t$', fontsize=12)
    ax.set_ylabel('Amplitude', fontsize=12)
    ax.set_title('Amplitude Decay: Numerical vs Theory (dashed)', fontsize=12)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    
    plt.suptitle('Viscous Decay Verification', fontsize=14)
    plt.tight_layout()
    
    if filename:
        plt.savefig(filename, dpi=150, bbox_inches='tight')
        print(f"Saved: {filename}")
    
    return fig, axes


def plot_conservative_comparison(result_cons: Dict, result_noncons: Dict,
                                  filename: Optional[str] = None):
    # Compare conservative vs non-conservative form treatment
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    x = result_cons['x']
    dx = result_cons['dx']
    
    # Top left: Final solution profiles
    ax = axes[0, 0]
    ax.plot(x, result_cons['u'][-1], 'b-', linewidth=2, label='Conservative')
    ax.plot(x, result_noncons['u'][-1], 'r--', linewidth=2, label='Non-conservative')
    ax.plot(x, result_cons['u'][0], 'k:', linewidth=1, alpha=0.5, label='Initial')
    ax.set_xlabel(r'$x$', fontsize=12)
    ax.set_ylabel(r'$u$', fontsize=12)
    ax.set_title(f'Final Solution Comparison ($t = {result_cons["t"][-1]:.4f}$)', fontsize=12)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    
    # Top right: Difference between methods
    ax = axes[0, 1]
    diff = result_cons['u'][-1] - result_noncons['u'][-1]
    ax.plot(x, diff, 'g-', linewidth=2)
    ax.set_xlabel(r'$x$', fontsize=12)
    ax.set_ylabel(r'$u_{cons} - u_{noncons}$', fontsize=12)
    ax.set_title(f'Difference (max $= {np.max(np.abs(diff)):.4e}$)', fontsize=12)
    ax.grid(True, alpha=0.3)
    ax.axhline(y=0, color='k', linestyle='-', linewidth=0.5)
    
    # Bottom left: Energy evolution
    ax = axes[1, 0]
    energy_cons = [dx * np.sum(result_cons['u'][i]**2) for i in range(len(result_cons['t']))]
    energy_noncons = [dx * np.sum(result_noncons['u'][i]**2) for i in range(len(result_noncons['t']))]
    
    E0 = energy_cons[0]
    energy_cons_norm = [e/E0 for e in energy_cons]
    energy_noncons_norm = [e/E0 for e in energy_noncons]
    
    ax.plot(result_cons['t'], energy_cons_norm, 'b-', linewidth=2, label='Conservative')
    ax.plot(result_noncons['t'], energy_noncons_norm, 'r--', linewidth=2, label='Non-conservative')
    ax.axhline(y=1.0, color='k', linestyle=':', linewidth=1, alpha=0.5, label='Initial')
    ax.set_xlabel(r'Time $t$', fontsize=12)
    ax.set_ylabel(r'$E(t) / E(0)$', fontsize=12)
    ax.set_title('Normalized Energy Evolution', fontsize=12)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    
    # Bottom right: Gradient comparison
    ax = axes[1, 1]
    max_grad_cons = []
    max_grad_noncons = []
    
    for i in range(len(result_cons['t'])):
        dudx_cons = compute_first_derivative(result_cons['u'][i], dx, order=4)
        max_grad_cons.append(np.max(np.abs(dudx_cons)))
    
    for i in range(len(result_noncons['t'])):
        dudx_nc = compute_first_derivative(result_noncons['u'][i], dx, order=4)
        max_grad_noncons.append(np.max(np.abs(dudx_nc)))
    
    ax.plot(result_cons['t'], max_grad_cons, 'b-', linewidth=2, label='Conservative')
    ax.plot(result_noncons['t'], max_grad_noncons, 'r--', linewidth=2, label='Non-conservative')
    ax.set_xlabel(r'Time $t$', fontsize=12)
    ax.set_ylabel(r'$\max|\partial u/\partial x|$', fontsize=12)
    ax.set_title('Maximum Gradient Evolution', fontsize=12)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    
    plt.suptitle('Conservative vs Non-Conservative Form Comparison', fontsize=14)
    plt.tight_layout()
    
    if filename:
        plt.savefig(filename, dpi=150, bbox_inches='tight')
        print(f"Saved: {filename}")
    
    return fig, axes


def plot_cfl_stability(cfl_results: Dict, filename: Optional[str] = None):
    # Plot CFL stability analysis
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    cfl_values = sorted(cfl_results.keys())
    
    # Extract data
    stable_cfls = []
    unstable_cfls = []
    u_max_values = []
    energy_values = []
    
    for cfl in cfl_values:
        if cfl_results[cfl]['stable']:
            stable_cfls.append(cfl)
            u_max_values.append((cfl, cfl_results[cfl]['u_max']))
            energy_values.append((cfl, cfl_results[cfl]['energy']))
        else:
            unstable_cfls.append(cfl)
    
    # Left: Stability diagram
    ax = axes[0]
    if stable_cfls:
        ax.scatter(stable_cfls, [1]*len(stable_cfls), c='green', s=100, 
                   marker='o', label='Stable', zorder=3)
    if unstable_cfls:
        ax.scatter(unstable_cfls, [1]*len(unstable_cfls), c='red', s=100, 
                   marker='x', label='Unstable', zorder=3)
    
    if stable_cfls and unstable_cfls:
        boundary = (max(stable_cfls) + min(unstable_cfls)) / 2
        ax.axvline(x=boundary, color='orange', linestyle='--', linewidth=2, 
                   label=f'Boundary $\\approx {boundary:.2f}$')
    
    ax.set_xlabel('CFL Number', fontsize=12)
    ax.set_ylabel('')
    ax.set_title('CFL Stability Diagram', fontsize=12)
    ax.set_ylim([0.5, 1.5])
    ax.set_yticks([])
    ax.legend(loc='upper left', fontsize=10)
    ax.grid(True, alpha=0.3, axis='x')
    ax.set_xlim([0, max(cfl_values) + 0.1])
    
    # Middle: Max|u| vs CFL
    ax = axes[1]
    if u_max_values:
        cfls, u_maxs = zip(*u_max_values)
        ax.plot(cfls, u_maxs, 'bo-', linewidth=2, markersize=8)
    ax.set_xlabel('CFL Number', fontsize=12)
    ax.set_ylabel(r'$\max|u|$ at $t_{final}$', fontsize=12)
    ax.set_title('Solution Magnitude vs CFL', fontsize=12)
    ax.grid(True, alpha=0.3)
    
    # Right: Energy vs CFL
    ax = axes[2]
    if energy_values:
        cfls, energies = zip(*energy_values)
        ax.plot(cfls, energies, 'go-', linewidth=2, markersize=8)
    ax.set_xlabel('CFL Number', fontsize=12)
    ax.set_ylabel(r'Energy at $t_{final}$', fontsize=12)
    ax.set_title('Energy vs CFL', fontsize=12)
    ax.grid(True, alpha=0.3)
    
    plt.suptitle('CFL Number Stability Analysis', fontsize=14)
    plt.tight_layout()
    
    if filename:
        plt.savefig(filename, dpi=150, bbox_inches='tight')
        print(f"Saved: {filename}")
    
    return fig, axes


def plot_cfl_solutions(cfl_results: Dict, filename: Optional[str] = None):
    # Plot solution profiles for different stable CFL values
    stable_results = {cfl: r for cfl, r in cfl_results.items() 
                      if r['stable'] and 'result' in r}
    
    if len(stable_results) < 2:
        print("Not enough stable CFL results to plot")
        return None, None
    
    cfl_to_plot = [0.3, 0.5, 0.7, 0.9]
    cfl_to_plot = [c for c in cfl_to_plot if c in stable_results]
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    colors = plt.cm.viridis(np.linspace(0.2, 0.8, len(cfl_to_plot)))
    
    for i, cfl in enumerate(cfl_to_plot):
        result = stable_results[cfl]['result']
        ax.plot(result['x'], result['u'][-1], '-', color=colors[i], 
                linewidth=2, label=f'CFL $= {cfl}$')
    
    # Plot initial condition
    if cfl_to_plot:
        result = stable_results[cfl_to_plot[0]]['result']
        ax.plot(result['x'], result['u'][0], 'k--', linewidth=1.5, 
                alpha=0.5, label='Initial')
    
    ax.set_xlabel(r'$x$', fontsize=14)
    ax.set_ylabel(r'$u$', fontsize=14)
    ax.set_title(r'Solution at $t_{final}$ for Different CFL Numbers', fontsize=14)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if filename:
        plt.savefig(filename, dpi=150, bbox_inches='tight')
        print(f"Saved: {filename}")
    
    return fig, ax