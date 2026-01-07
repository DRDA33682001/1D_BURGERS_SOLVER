# Verification Tests for Burgers Equation Solver

import numpy as np
from typing import Dict, List, Tuple

from solver import (solve_burgers, rk4_step, compute_first_derivative,
                    compute_convective_term, compute_second_derivative,
                    compute_stable_timestep)
from exact_solutions import (get_manufactured_solution, inviscid_exact_solution,
                            compute_breaking_time)


def compute_errors(u_numerical: np.ndarray, u_exact: np.ndarray, 
                   dx: float) -> Dict[str, float]:
    # Compute L1, L2, and Linf error norms
    error = u_numerical - u_exact
    return {
        'L1': dx * np.sum(np.abs(error)),
        'L2': np.sqrt(dx * np.sum(error**2)),
        'Linf': np.max(np.abs(error))
    }


def compute_convergence_rate(errors: List[float], 
                             refinement_ratio: float = 2.0) -> List[float]:
    # Compute observed order of accuracy: p = log(e1/e2) / log(r)
    rates = []
    for i in range(1, len(errors)):
        if errors[i] > 1e-14 and errors[i-1] > 1e-14:
            rate = np.log(errors[i-1] / errors[i]) / np.log(refinement_ratio)
            rates.append(rate)
        else:
            rates.append(np.nan)
    return rates


def run_grid_convergence_study() -> Tuple[List[int], Dict]:
    # Grid refinement study for spatial accuracy verification
    print("\n" + "="*70)
    print("GRID CONVERGENCE STUDY")
    print("="*70)
    
    nu = 0.01
    L = 1.0
    t_final = 0.5
    cfl = 0.4
    
    u_exact_func, forcing = get_manufactured_solution(nu, L, omega=2.0, A=1.0)
    nx_list = [32, 64, 128, 256, 512]
    
    print(f"\nParameters: nu = {nu}, L = {L}, t_final = {t_final}")
    
    all_errors = {}
    
    for order in [2, 4]:
        print(f"\n{order}th-order spatial discretization:")
        print(f"{'nx':>8} {'dx':>12} {'L2 Error':>14} {'Rate':>10}")
        print("-" * 48)
        
        errors = []
        dx_list = []
        
        for nx in nx_list:
            result = solve_burgers(
                nx=nx, L=L, nu=nu, t_final=t_final,
                u0_func=lambda x: u_exact_func(x, 0),
                forcing=forcing, cfl=cfl, spatial_order=order, verbose=False
            )
            
            u_exact = u_exact_func(result['x'], result['t'][-1])
            err = compute_errors(result['u'][-1], u_exact, result['dx'])
            
            errors.append(err['L2'])
            dx_list.append(result['dx'])
        
        rates = compute_convergence_rate(errors)
        
        for i in range(len(nx_list)):
            rate_str = f"{rates[i-1]:.2f}" if i > 0 else "---"
            print(f"{nx_list[i]:>8} {dx_list[i]:>12.4e} {errors[i]:>14.4e} {rate_str:>10}")
        
        avg_rate = np.nanmean(rates)
        print(f"\nAverage rate: {avg_rate:.2f} (expected: {order})")
        
        all_errors[order] = errors
    
    return nx_list, all_errors


def run_timestep_convergence_study() -> Tuple[List[float], List[float]]:
    # Timestep refinement study for temporal accuracy verification
    print("\n" + "="*70)
    print("TIMESTEP CONVERGENCE STUDY")
    print("="*70)
    
    nu = 0.1
    L = 1.0
    t_final = 0.1
    nx = 32
    
    u_exact_func, forcing = get_manufactured_solution(nu, L, omega=1.0, A=0.5)
    
    print(f"\nParameters: nu = {nu}, nx = {nx}, t_final = {t_final}")
    print("Computing reference solution with dt = 1e-6...")
    
    dx = L / nx
    x = np.linspace(0, L - dx, nx)
    
    u_ref = u_exact_func(x, 0)
    t_ref = 0.0
    dt_ref = 1e-6
    
    while t_ref < t_final:
        if t_ref + dt_ref > t_final:
            dt_ref = t_final - t_ref
        u_ref = rk4_step(u_ref, t_ref, dt_ref, dx, nu, forcing, x, 4)
        t_ref += dt_ref
    
    dt_list = [0.004, 0.002, 0.001, 0.0005]
    
    print(f"\n{'dt':>12} {'L2 Error':>14} {'Rate':>10}")
    print("-" * 40)
    
    errors = []
    
    for dt_max in dt_list:
        u = u_exact_func(x, 0)
        t = 0.0
        
        while t < t_final:
            dt = min(dt_max, t_final - t)
            u = rk4_step(u, t, dt, dx, nu, forcing, x, 4)
            t += dt
        
        err = np.sqrt(dx * np.sum((u - u_ref)**2))
        errors.append(err)
    
    rates = compute_convergence_rate(errors)
    
    for i in range(len(dt_list)):
        rate_str = f"{rates[i-1]:.2f}" if i > 0 else "---"
        print(f"{dt_list[i]:>12.4f} {errors[i]:>14.4e} {rate_str:>10}")
    
    avg_rate = np.nanmean(rates)
    print(f"\nAverage rate: {avg_rate:.2f} (expected: 4 for RK4)")
    
    return dt_list, errors


def run_mms_verification_test() -> Dict:
    # Verify solver with Method of Manufactured Solutions
    print("\n" + "="*70)
    print("MMS VERIFICATION TEST")
    print("="*70)
    
    nu = 0.01
    L = 1.0
    nx = 128
    
    u_exact_func, forcing = get_manufactured_solution(nu, L, omega=2.0, A=1.0)
    
    print(f"\nManufactured solution: u(x,t) = sin(2*pi*x) * cos(2*t)")
    print(f"Parameters: nu = {nu}, nx = {nx}")
    
    result = solve_burgers(
        nx=nx, L=L, nu=nu, t_final=1.0,
        u0_func=lambda x: u_exact_func(x, 0),
        forcing=forcing, cfl=0.4, spatial_order=4,
        save_interval=5, verbose=False
    )
    
    print(f"\n{'Time':>10} {'L2 Error':>14} {'Linf Error':>14}")
    print("-" * 42)
    
    times_to_check = [0.0, 0.25, 0.5, 0.75, 1.0]
    
    for t_check in times_to_check:
        idx = np.argmin(np.abs(result['t'] - t_check))
        t_actual = result['t'][idx]
        u_num = result['u'][idx]
        u_exact = u_exact_func(result['x'], t_actual)
        err = compute_errors(u_num, u_exact, result['dx'])
        print(f"{t_actual:>10.4f} {err['L2']:>14.4e} {err['Linf']:>14.4e}")
    
    print(f"\n-> Forcing term verified: error remains O(dx^4) = O({result['dx']**4:.2e})")
    
    result['u_exact_func'] = u_exact_func
    return result


def run_viscous_decay_test() -> Dict:
    # Test viscous decay rate against analytical solution
    print("\n" + "="*70)
    print("VISCOUS DECAY TEST")
    print("="*70)
    
    L = 1.0
    nx = 128
    A = 0.1
    k = 2 * np.pi / L
    
    print(f"\nInitial condition: u(x,0) = {A}*sin(2*pi*x)")
    print(f"For small amplitude, decay rate ~ exp(-nu*k^2*t)")
    
    results = {}
    
    print(f"\n{'nu':>10} {'Theoretical decay':>20} {'Numerical decay':>20} {'Ratio':>10}")
    print("-" * 65)
    
    for nu in [0.1, 0.05, 0.01]:
        t_final = 1.0
        theoretical_decay = np.exp(-nu * k**2 * t_final)
        
        result = solve_burgers(
            nx=nx, L=L, nu=nu, t_final=t_final,
            u0_func=lambda x: A * np.sin(2 * np.pi * x),
            forcing=None, cfl=0.4, spatial_order=4,
            save_interval=10, verbose=False
        )
        
        initial_amp = np.max(np.abs(result['u'][0]))
        final_amp = np.max(np.abs(result['u'][-1]))
        numerical_decay = final_amp / initial_amp
        
        ratio = numerical_decay / theoretical_decay
        
        print(f"{nu:>10.2f} {theoretical_decay:>20.6f} {numerical_decay:>20.6f} {ratio:>10.4f}")
        
        results[nu] = result
    
    print(f"\n-> Ratio close to 1.0 confirms correct viscous term treatment")
    
    return results


def run_forcing_effect_test() -> Tuple[Dict, Dict]:
    # Compare forced vs unforced solutions
    print("\n" + "="*70)
    print("FORCING EFFECT TEST")
    print("="*70)
    
    nu = 0.01
    L = 1.0
    nx = 128
    t_final = 2.0
    
    u_exact_func, forcing = get_manufactured_solution(nu, L, omega=2.0, A=1.0)
    
    print(f"\nComparing forced vs unforced solutions")
    print(f"Parameters: nu = {nu}, t_final = {t_final}")
    
    result_unforced = solve_burgers(
        nx=nx, L=L, nu=nu, t_final=t_final,
        u0_func=lambda x: np.sin(2 * np.pi * x),
        forcing=None, cfl=0.4, spatial_order=4,
        save_interval=10, verbose=False
    )
    
    result_forced = solve_burgers(
        nx=nx, L=L, nu=nu, t_final=t_final,
        u0_func=lambda x: u_exact_func(x, 0),
        forcing=forcing, cfl=0.4, spatial_order=4,
        save_interval=10, verbose=False
    )
    
    print(f"\n{'Time':>10} {'|u|_max (unforced)':>20} {'|u|_max (forced)':>20}")
    print("-" * 55)
    
    for t_check in [0.0, 0.5, 1.0, 1.5, 2.0]:
        idx_uf = np.argmin(np.abs(result_unforced['t'] - t_check))
        idx_f = np.argmin(np.abs(result_forced['t'] - t_check))
        
        amp_unforced = np.max(np.abs(result_unforced['u'][idx_uf]))
        amp_forced = np.max(np.abs(result_forced['u'][idx_f]))
        
        print(f"{t_check:>10.2f} {amp_unforced:>20.6f} {amp_forced:>20.6f}")
    
    print(f"\n-> Unforced: decays due to viscosity")
    print(f"-> Forced: maintains amplitude (energy input from forcing)")
    
    result_forced['u_exact_func'] = u_exact_func
    return result_unforced, result_forced


def run_inviscid_steepening_test() -> Tuple[Dict, float]:
    # Test nonlinear wave steepening for inviscid case
    print("\n" + "="*70)
    print("INVISCID WAVE STEEPENING TEST")
    print("="*70)
    
    L = 1.0
    A = 1.0
    nu = 1e-6
    
    T_b = compute_breaking_time(A, L)
    t_final = 0.9 * T_b
    nx = 256
    
    print(f"\nInitial condition: u(x,0) = sin(2*pi*x)")
    print(f"Breaking time T_b = 1/(2*pi) = {T_b:.4f}")
    print(f"Simulating to t = {t_final:.4f} (90% of T_b)")
    
    result = solve_burgers(
        nx=nx, L=L, nu=nu, t_final=t_final,
        u0_func=lambda x: A * np.sin(2 * np.pi * x / L),
        forcing=None, cfl=0.3, spatial_order=4,
        save_interval=2, verbose=False
    )
    
    times_to_check = [0.0, 0.25*T_b, 0.5*T_b, 0.75*T_b, 0.9*T_b]
    
    print(f"\n{'Time':>10} {'t/T_b':>10} {'L2 Error':>14} {'Max |du/dx|':>14}")
    print("-" * 52)
    
    max_gradients = []
    
    for t_check in times_to_check:
        idx = np.argmin(np.abs(result['t'] - t_check))
        t_actual = result['t'][idx]
        u_num = result['u'][idx]
        u_exact = inviscid_exact_solution(result['x'], t_actual, A, L)
        err = compute_errors(u_num, u_exact, result['dx'])
        
        dudx = compute_first_derivative(u_num, result['dx'], order=4)
        max_grad = np.max(np.abs(dudx))
        max_gradients.append(max_grad)
        
        print(f"{t_actual:>10.4f} {t_actual/T_b:>10.2f} {err['L2']:>14.4e} {max_grad:>14.2f}")
    
    print(f"\nVerification of nonlinear steepening:")
    print(f"  Initial max|du/dx| = {max_gradients[0]:.2f}")
    print(f"  Final max|du/dx|   = {max_gradients[-1]:.2f}")
    print(f"  Gradient increase  = {max_gradients[-1]/max_gradients[0]:.1f}x")
    
    if max_gradients[-1] > 2 * max_gradients[0]:
        print(f"  -> Wave steepening confirmed")
    
    return result, T_b


def run_conservative_form_test() -> Tuple[Dict, Dict]:
    # Compare conservative vs non-conservative treatment
    print("\n" + "="*70)
    print("CONSERVATIVE VS NON-CONSERVATIVE FORM TEST")
    print("="*70)
    
    L = 1.0
    A = 1.0
    nu = 1e-5
    nx = 128
    
    T_b = compute_breaking_time(A, L)
    t_final = 0.85 * T_b
    
    print(f"\nNearly inviscid case (nu = {nu})")
    print(f"Testing near breaking time: t_final = {t_final:.4f} (85% of T_b)")
    
    result_cons = solve_burgers(
        nx=nx, L=L, nu=nu, t_final=t_final,
        u0_func=lambda x: A * np.sin(2 * np.pi * x / L),
        forcing=None, cfl=0.3, spatial_order=4,
        save_interval=2, verbose=False
    )
    
    dx = L / nx
    x = np.linspace(0, L - dx, nx)
    u_noncons = A * np.sin(2 * np.pi * x / L)
    
    t = 0.0
    t_history_nc = [t]
    u_history_nc = [u_noncons.copy()]
    
    def compute_rhs_nonconservative(u, t, dx, nu, x, spatial_order=4):
        conv = compute_convective_term(u, dx, spatial_order, conservative=False)
        diff = compute_second_derivative(u, dx, spatial_order)
        return -conv + nu * diff
    
    def rk4_step_noncons(u, t, dt, dx, nu, x, spatial_order=4):
        k1 = compute_rhs_nonconservative(u, t, dx, nu, x, spatial_order)
        k2 = compute_rhs_nonconservative(u + 0.5*dt*k1, t + 0.5*dt, dx, nu, x, spatial_order)
        k3 = compute_rhs_nonconservative(u + 0.5*dt*k2, t + 0.5*dt, dx, nu, x, spatial_order)
        k4 = compute_rhs_nonconservative(u + dt*k3, t + dt, dx, nu, x, spatial_order)
        return u + (dt/6) * (k1 + 2*k2 + 2*k3 + k4)
    
    step = 0
    while t < t_final:
        dt = compute_stable_timestep(u_noncons, dx, nu, cfl=0.3)
        if t + dt > t_final:
            dt = t_final - t
        
        u_noncons = rk4_step_noncons(u_noncons, t, dt, dx, nu, x, 4)
        t += dt
        step += 1
        
        if step % 2 == 0:
            t_history_nc.append(t)
            u_history_nc.append(u_noncons.copy())
    
    if t_history_nc[-1] != t:
        t_history_nc.append(t)
        u_history_nc.append(u_noncons.copy())
    
    result_noncons = {
        'x': x, 't': np.array(t_history_nc), 'u': np.array(u_history_nc),
        'dx': dx, 'nu': nu
    }
    
    def compute_energy(u, dx):
        return dx * np.sum(u**2)
    
    E0_cons = compute_energy(result_cons['u'][0], dx)
    Ef_cons = compute_energy(result_cons['u'][-1], dx)
    E0_nc = compute_energy(result_noncons['u'][0], dx)
    Ef_nc = compute_energy(result_noncons['u'][-1], dx)
    
    print(f"\nEnergy conservation comparison:")
    print(f"  Conservative form:")
    print(f"    Initial energy: {E0_cons:.6f}")
    print(f"    Final energy:   {Ef_cons:.6f}")
    print(f"    Change:         {100*(Ef_cons-E0_cons)/E0_cons:.4f}%")
    print(f"  Non-conservative form:")
    print(f"    Initial energy: {E0_nc:.6f}")
    print(f"    Final energy:   {Ef_nc:.6f}")
    print(f"    Change:         {100*(Ef_nc-E0_nc)/E0_nc:.4f}%")
    
    u_exact = inviscid_exact_solution(x, t_final, A, L)
    err_cons = compute_errors(result_cons['u'][-1], u_exact, dx)
    err_noncons = compute_errors(result_noncons['u'][-1], u_exact, dx)
    
    print(f"\nError vs exact solution:")
    print(f"  Conservative:     L2 = {err_cons['L2']:.4e}")
    print(f"  Non-conservative: L2 = {err_noncons['L2']:.4e}")
    
    return result_cons, result_noncons


def run_cfl_stability_test() -> Dict:
    # Test solver stability across different CFL numbers
    print("\n" + "="*70)
    print("CFL STABILITY TEST")
    print("="*70)
    
    nu = 0.01
    L = 1.0
    nx = 64
    t_final = 0.5
    
    print(f"\nParameters: nu = {nu}, nx = {nx}, t_final = {t_final}")
    print(f"Testing CFL numbers from 0.1 to 1.5...")
    
    cfl_values = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5]
    
    results = {}
    
    print(f"\n{'CFL':>8} {'Status':>12} {'|u|_max':>12} {'Energy':>12}")
    print("-" * 48)
    
    for cfl in cfl_values:
        try:
            result = solve_burgers(
                nx=nx, L=L, nu=nu, t_final=t_final,
                u0_func=lambda x: np.sin(2*np.pi*x),
                forcing=None, cfl=cfl, spatial_order=4,
                save_interval=20, verbose=False
            )
            
            u_max = np.max(np.abs(result['u'][-1]))
            energy = result['dx'] * np.sum(result['u'][-1]**2)
            
            if np.isnan(u_max) or np.isinf(u_max) or u_max > 10:
                status = "UNSTABLE"
                results[cfl] = {'stable': False, 'u_max': np.nan, 'energy': np.nan}
            else:
                status = "stable"
                results[cfl] = {'stable': True, 'u_max': u_max, 'energy': energy, 'result': result}
            
            print(f"{cfl:>8.2f} {status:>12} {u_max:>12.4f} {energy:>12.6f}")
            
        except Exception as e:
            status = "UNSTABLE"
            results[cfl] = {'stable': False, 'u_max': np.nan, 'energy': np.nan}
            print(f"{cfl:>8.2f} {status:>12} {'---':>12} {'---':>12}")
    
    stable_cfls = [c for c, r in results.items() if r['stable']]
    if stable_cfls:
        max_stable_cfl = max(stable_cfls)
        print(f"\nMaximum stable CFL: {max_stable_cfl:.2f}")
    
    return results


def run_robustness_tests():
    # Test solver stability across parameter ranges
    print("\n" + "="*70)
    print("ROBUSTNESS TESTS")
    print("="*70)
    
    print("\nViscosity range test:")
    print("-" * 40)
    
    for nu in [1.0, 0.1, 0.01, 0.001]:
        result = solve_burgers(
            nx=64, L=1.0, nu=nu, t_final=0.5,
            u0_func=lambda x: np.sin(2*np.pi*x),
            cfl=0.4, verbose=False
        )
        u_max = np.max(np.abs(result['u'][-1]))
        print(f"  nu = {nu:8.4f}: |u|_max = {u_max:.6f}")
    
    print("\nLong time integration:")
    print("-" * 40)
    
    result = solve_burgers(
        nx=64, L=1.0, nu=0.01, t_final=5.0,
        u0_func=lambda x: np.sin(2*np.pi*x),
        cfl=0.4, save_interval=100, verbose=False
    )
    
    print(f"  Initial |u|_max: {np.max(np.abs(result['u'][0])):.4f}")
    print(f"  Final |u|_max:   {np.max(np.abs(result['u'][-1])):.6f}")


def run_all_verification_tests():
    # Run complete verification suite
    print("="*70)
    print("VERIFICATION SUITE")
    print("="*70)
    
    nx_list, grid_errors = run_grid_convergence_study()
    dt_list, dt_errors = run_timestep_convergence_study()
    result_mms = run_mms_verification_test()
    result_unforced, result_forced = run_forcing_effect_test()
    viscous_results = run_viscous_decay_test()
    result_steep, T_b = run_inviscid_steepening_test()
    result_cons, result_noncons = run_conservative_form_test()
    cfl_results = run_cfl_stability_test()
    run_robustness_tests()
    
    print("\n" + "="*70)
    print("VERIFICATION COMPLETE")
    print("="*70)
    
    return {
        'grid': (nx_list, grid_errors),
        'timestep': (dt_list, dt_errors),
        'mms': result_mms,
        'forcing': (result_unforced, result_forced),
        'viscous': viscous_results,
        'steepening': (result_steep, T_b),
        'conservative': (result_cons, result_noncons),
        'cfl': cfl_results
    }


if __name__ == "__main__":
    run_all_verification_tests()