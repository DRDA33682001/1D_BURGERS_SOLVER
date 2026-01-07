# 1D Viscous Burgers Equation Solver

import numpy as np
from typing import Callable, Optional, Dict


def compute_first_derivative(u: np.ndarray, dx: float, order: int = 4) -> np.ndarray:
    # Compute du/dx using central finite differences with periodic BCs
    n = len(u)
    dudx = np.zeros(n)
    
    if order == 2:
        # 2nd order: (u[i+1] - u[i-1]) / (2*dx)
        for i in range(n):
            ip1 = (i + 1) % n
            im1 = (i - 1) % n
            dudx[i] = (u[ip1] - u[im1]) / (2 * dx)
            
    elif order == 4:
        # 4th order: (-u[i+2] + 8*u[i+1] - 8*u[i-1] + u[i-2]) / (12*dx)
        for i in range(n):
            ip2 = (i + 2) % n
            ip1 = (i + 1) % n
            im1 = (i - 1) % n
            im2 = (i - 2) % n
            dudx[i] = (-u[ip2] + 8*u[ip1] - 8*u[im1] + u[im2]) / (12 * dx)
    
    return dudx


def compute_second_derivative(u: np.ndarray, dx: float, order: int = 4) -> np.ndarray:
    # Compute d2u/dx2 using central finite differences with periodic BCs
    n = len(u)
    d2udx2 = np.zeros(n)
    
    if order == 2:
        # 2nd order: (u[i+1] - 2*u[i] + u[i-1]) / dx^2
        for i in range(n):
            ip1 = (i + 1) % n
            im1 = (i - 1) % n
            d2udx2[i] = (u[ip1] - 2*u[i] + u[im1]) / (dx**2)
            
    elif order == 4:
        # 4th order: (-u[i+2] + 16*u[i+1] - 30*u[i] + 16*u[i-1] - u[i-2]) / (12*dx^2)
        for i in range(n):
            ip2 = (i + 2) % n
            ip1 = (i + 1) % n
            im1 = (i - 1) % n
            im2 = (i - 2) % n
            d2udx2[i] = (-u[ip2] + 16*u[ip1] - 30*u[i] + 16*u[im1] - u[im2]) / (12 * dx**2)
    
    return d2udx2


def compute_convective_term(u: np.ndarray, dx: float, order: int = 4, 
                            conservative: bool = True) -> np.ndarray:
    # Compute nonlinear convective term u*du/dx
    if conservative:
        # Conservative form: 0.5 * d(u^2)/dx
        u_squared = u**2
        conv = 0.5 * compute_first_derivative(u_squared, dx, order)
    else:
        # Non-conservative form: u * du/dx
        dudx = compute_first_derivative(u, dx, order)
        conv = u * dudx
    
    return conv


def compute_rhs(u: np.ndarray, t: float, dx: float, nu: float,
                forcing: Optional[Callable], x: np.ndarray,
                spatial_order: int = 4) -> np.ndarray:
    # Compute RHS: -convection + nu*diffusion + forcing
    convection = compute_convective_term(u, dx, spatial_order, conservative=True)
    diffusion = compute_second_derivative(u, dx, spatial_order)
    
    rhs = -convection + nu * diffusion
    
    if forcing is not None and x is not None:
        rhs += forcing(x, t)
    
    return rhs


def rk4_step(u: np.ndarray, t: float, dt: float, dx: float, nu: float,
             forcing: Optional[Callable], x: np.ndarray, 
             spatial_order: int = 4) -> np.ndarray:
    # Advance solution by one timestep using classical RK4
    k1 = compute_rhs(u, t, dx, nu, forcing, x, spatial_order)
    k2 = compute_rhs(u + 0.5*dt*k1, t + 0.5*dt, dx, nu, forcing, x, spatial_order)
    k3 = compute_rhs(u + 0.5*dt*k2, t + 0.5*dt, dx, nu, forcing, x, spatial_order)
    k4 = compute_rhs(u + dt*k3, t + dt, dx, nu, forcing, x, spatial_order)
    
    return u + (dt/6) * (k1 + 2*k2 + 2*k3 + k4)


def compute_stable_timestep(u: np.ndarray, dx: float, nu: float, 
                            cfl: float = 0.5) -> float:
    # Compute stable timestep based on CFL conditions
    u_max = max(np.max(np.abs(u)), 1e-10)
    
    # Convective constraint
    dt_conv = cfl * dx / u_max
    
    # Diffusive constraint
    if nu > 0:
        dt_diff = cfl * dx**2 / (2 * nu)
        dt = min(dt_conv, dt_diff)
    else:
        dt = dt_conv
    
    return dt


def solve_burgers(nx: int, L: float, nu: float, t_final: float,
                  u0_func: Callable, forcing: Optional[Callable] = None,
                  cfl: float = 0.5, spatial_order: int = 4,
                  save_interval: int = 10, verbose: bool = True) -> Dict:
    # Main solver for 1D viscous Burgers equation
    
    # Setup grid
    dx = L / nx
    x = np.linspace(0, L - dx, nx)
    u = u0_func(x)
    
    # Initialize storage
    t = 0.0
    t_history = [t]
    u_history = [u.copy()]
    dt_history = []
    step = 0
    
    if verbose:
        print(f"Burgers Equation Solver")
        print(f"  nx = {nx}, dx = {dx:.4e}")
        print(f"  nu = {nu}")
        print(f"  t_final = {t_final}")
        print("-" * 50)
    
    # Time integration loop
    while t < t_final:
        dt = compute_stable_timestep(u, dx, nu, cfl)
        
        # Adjust final timestep
        if t + dt > t_final:
            dt = t_final - t
        
        # RK4 step
        u = rk4_step(u, t, dt, dx, nu, forcing, x, spatial_order)
        
        t += dt
        step += 1
        dt_history.append(dt)
        
        # Save solution periodically
        if step % save_interval == 0:
            t_history.append(t)
            u_history.append(u.copy())
            
            if verbose and step % (10 * save_interval) == 0:
                print(f"  Step {step}: t = {t:.4f}, dt = {dt:.2e}, |u|_max = {np.max(np.abs(u)):.4f}")
    
    # Save final state
    if t_history[-1] != t:
        t_history.append(t)
        u_history.append(u.copy())
    
    if verbose:
        print("-" * 50)
        print(f"Completed in {step} steps")
    
    return {
        'x': x,
        't': np.array(t_history),
        'u': np.array(u_history),
        'dt_history': np.array(dt_history),
        'nx': nx,
        'dx': dx,
        'nu': nu
    }