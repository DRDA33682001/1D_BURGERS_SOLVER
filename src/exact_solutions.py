#Exact Solutions for Verification


import numpy as np
from scipy.optimize import fsolve
from typing import Callable, Tuple


def get_manufactured_solution(nu: float, L: float = 1.0, 
                              omega: float = 2.0, A: float = 1.0) -> Tuple[Callable, Callable]:
    #Generate manufactured solution and corresponding forcing term for MMS verification.
    k = 2 * np.pi / L
    
    def u_exact(x, t):
        return A * np.sin(k * x) * np.cos(omega * t)
    
    def forcing(x, t):
        sin_kx = np.sin(k * x)
        cos_kx = np.cos(k * x)
        sin_wt = np.sin(omega * t)
        cos_wt = np.cos(omega * t)
        
        # f = du/dt + u*du/dx - nu*d2u/dx2
        f = (-A * omega * sin_kx * sin_wt
             + A**2 * k * sin_kx * cos_kx * cos_wt**2
             + nu * A * k**2 * sin_kx * cos_wt)
        
        return f
    
    return u_exact, forcing


def inviscid_exact_solution(x: np.ndarray, t: float, A: float = 1.0, 
                            L: float = 1.0) -> np.ndarray:
    #Compute exact solution for inviscid Burgers using method of characteristics.
    k = 2 * np.pi / L
    u = np.zeros_like(x)
    
    for i, xi in enumerate(x):
        # Solve implicit equation: u = A*sin(k*(x - u*t))
        def residual(u_val):
            return u_val - A * np.sin(k * (xi - u_val * t))
        
        u_guess = A * np.sin(k * xi)
        
        try:
            u[i] = fsolve(residual, u_guess, full_output=False)[0]
        except:
            u[i] = u_guess
    
    return u


def compute_breaking_time(A: float = 1.0, L: float = 1.0) -> float:
    #Compute breaking time for sine wave initial condition.
    return L / (2 * np.pi * A)