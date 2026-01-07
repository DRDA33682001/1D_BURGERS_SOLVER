# solver.py - Core Numerical Solver

## Overview

This module implements the core numerical solver for the 1D viscous Burgers equation:

$$\frac{\partial u}{\partial t} + u\frac{\partial u}{\partial x} = \nu \frac{\partial^2 u}{\partial x^2} + f(x,t)$$

with periodic boundary conditions on $x \in [0, L]$.

---

## Function: `compute_first_derivative`

### Code

```python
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
```

### What It Does

Computes the first spatial derivative $\frac{\partial u}{\partial x}$ using central finite differences.

### Stencils

**2nd Order:**
$$\left.\frac{\partial u}{\partial x}\right|_i = \frac{u_{i+1} - u_{i-1}}{2\Delta x} + \mathcal{O}(\Delta x^2)$$

**4th Order:**
$$\left.\frac{\partial u}{\partial x}\right|_i = \frac{-u_{i+2} + 8u_{i+1} - 8u_{i-1} + u_{i-2}}{12\Delta x} + \mathcal{O}(\Delta x^4)$$

### Key Design Choices

| Choice | Reason |
|--------|--------|
| Central differences | Symmetric, non dissipative |
| Modular indexing `% n` | Handles periodic BCs without special cases |
| 4th order default | Higher accuracy for smooth solutions |

### Why Central Differences?

| Alternative | Why Not Used |
|-------------|--------------|
| Forward/backward differences | Only 1st order accurate |
| Upwind schemes | Introduce numerical dissipation |
| Spectral methods | More complex, overkill for 1D |

### Periodic BC Implementation

The modular arithmetic `(i + 1) % n` wraps indices:
- `i = n-1` → `ip1 = 0` (wraps to start)
- `i = 0` → `im1 = n-1` (wraps to end)

This treats the domain as a circular array with no explicit boundary conditions.

---

## Function: `compute_second_derivative`

### Code

```python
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
        # 4th order stencil
        for i in range(n):
            ip2 = (i + 2) % n
            ip1 = (i + 1) % n
            im1 = (i - 1) % n
            im2 = (i - 2) % n
            d2udx2[i] = (-u[ip2] + 16*u[ip1] - 30*u[i] + 16*u[im1] - u[im2]) / (12 * dx**2)
    
    return d2udx2
```

### What It Does

Computes the second spatial derivative $\frac{\partial^2 u}{\partial x^2}$ (Laplacian in 1D).

### Stencils

**2nd Order:**
$$\left.\frac{\partial^2 u}{\partial x^2}\right|_i = \frac{u_{i+1} - 2u_i + u_{i-1}}{\Delta x^2} + \mathcal{O}(\Delta x^2)$$

**4th Order:**
$$\left.\frac{\partial^2 u}{\partial x^2}\right|_i = \frac{-u_{i+2} + 16u_{i+1} - 30u_i + 16u_{i-1} - u_{i-2}}{12\Delta x^2} + \mathcal{O}(\Delta x^4)$$

### Key Design Choices

| Choice | Reason |
|--------|--------|
| Central differences | Preserves self adjoint nature of Laplacian |
| Same order as 1st derivative | Consistent truncation error |
| Negative semi definite | Eigenvalues ≤ 0, contributes to stability |

### Stencil Derivation

The 4th-order stencil is derived by:
1. Write Taylor expansions for $u_{i\pm1}$ and $u_{i\pm2}$
2. Combine to eliminate $\mathcal{O}(\Delta x^2)$ error terms
3. Solve for coefficients: $[-1, 16, -30, 16, -1]/12$

---

## Function: `compute_convective_term`

### Code

```python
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
```

### What It Does

Computes the nonlinear convective term $u\frac{\partial u}{\partial x}$.

### Two Forms

**Conservative (divergence) form:**
$$\frac{1}{2}\frac{\partial (u^2)}{\partial x}$$

**Non-conservative (convective) form:**
$$u \frac{\partial u}{\partial x}$$

### Mathematical Equivalence

For smooth solutions, these are identical:
$$\frac{1}{2}\frac{\partial (u^2)}{\partial x} = \frac{1}{2} \cdot 2u\frac{\partial u}{\partial x} = u\frac{\partial u}{\partial x}$$

### Why Conservative Form (Default)?

| Reason | Explanation |
|--------|-------------|
| **Conservation** | Preserves $\int u \, dx$ at discrete level |
| **Shock speeds** | Correctly satisfies Rankine Hugoniot conditions |
| **Energy behavior** | Better control of $\int u^2 \, dx$ evolution |
| **Robustness** | More stable for steep gradients |
| **Best practice** | Standard in CFD for conservation laws |

### When to Use Non-Conservative?

- Theoretical comparison (Section 7.1 of report)
- Smooth solutions far from shocks
- Testing/debugging

---

## Function: `compute_rhs`

### Code

```python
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
```

### What It Does

Computes the right hand side of the semi discrete ODE system:

$$\frac{du}{dt} = -u\frac{\partial u}{\partial x} + \nu\frac{\partial^2 u}{\partial x^2} + f(x,t)$$

### Structure

```
RHS = -convection + nu * diffusion + forcing
    = -[nonlinear term] + [viscous term] + [source term]
```

### Key Design Choices

| Choice | Reason |
|--------|--------|
| Separate term computation | Modularity, testability |
| Optional forcing | Supports both forced and unforced problems |
| Pass `x` and `t` | Forcing can depend on both space and time |

---

## Function: `rk4_step`

### Code

```python
def rk4_step(u: np.ndarray, t: float, dt: float, dx: float, nu: float,
             forcing: Optional[Callable], x: np.ndarray, 
             spatial_order: int = 4) -> np.ndarray:
    # Advance solution by one timestep using classical RK4
    k1 = compute_rhs(u, t, dx, nu, forcing, x, spatial_order)
    k2 = compute_rhs(u + 0.5*dt*k1, t + 0.5*dt, dx, nu, forcing, x, spatial_order)
    k3 = compute_rhs(u + 0.5*dt*k2, t + 0.5*dt, dx, nu, forcing, x, spatial_order)
    k4 = compute_rhs(u + dt*k3, t + dt, dx, nu, forcing, x, spatial_order)
    
    return u + (dt/6) * (k1 + 2*k2 + 2*k3 + k4)
```

### What It Does

Advances the solution by one timestep using the classical 4th order Runge Kutta method.

### RK4 Formula

$$k_1 = F(t_n, u_n)$$
$$k_2 = F(t_n + \tfrac{\Delta t}{2}, u_n + \tfrac{\Delta t}{2}k_1)$$
$$k_3 = F(t_n + \tfrac{\Delta t}{2}, u_n + \tfrac{\Delta t}{2}k_2)$$
$$k_4 = F(t_n + \Delta t, u_n + \Delta t \cdot k_3)$$
$$u_{n+1} = u_n + \frac{\Delta t}{6}(k_1 + 2k_2 + 2k_3 + k_4)$$

### Why RK4?

| Criterion | Why RK4? |
|-----------|----------|
| **Order matching** | 4th order temporal matches 4th order spatial |
| **Explicit** | No linear system solves needed |
| **Stability** | Good region including negative real axis to ≈ -2.78 |
| **Self starting** | No special initialization (unlike multi step methods) |
| **Well established** | Extensively validated, behavior well understood |

### Why Not Other Methods?

| Alternative | Why Not Used |
|-------------|--------------|
| Forward Euler | 1st order too inaccurate |
| RK2 | 2nd order limits overall accuracy |
| Implicit (Crank Nicolson) | Requires solving nonlinear systems |
| Adams Bashforth | Needs special starting procedure |
| Higher order RK | Diminishing returns vs cost |

---

## Function: `compute_stable_timestep`

### Code

```python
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
```

### What It Does

Computes an adaptively stable timestep based on CFL conditions.

### Stability Constraints

**Convective (hyperbolic) constraint:**
$$\Delta t_{conv} = \frac{CFL \cdot \Delta x}{\max|u|}$$

**Diffusive (parabolic) constraint:**
$$\Delta t_{diff} = \frac{CFL \cdot \Delta x^2}{2\nu}$$

**Final timestep:**
$$\Delta t = \min(\Delta t_{conv}, \Delta t_{diff})$$

### Key Design Choices

| Choice | Reason |
|--------|--------|
| `max(u_max, 1e-10)` | Prevents division by zero |
| `cfl = 0.5` default | Safety margin below theoretical limit |
| `min(dt_conv, dt_diff)` | Respects both constraints |
| Recomputed each step | Adapts as solution evolves |

### Physical Interpretation

- **Convective CFL:** Information can't travel more than one cell per timestep
- **Diffusive CFL:** Diffusion can't spread more than one cell per timestep
- **Which dominates?** Depends on grid and viscosity:
  - High ν (viscous): diffusive constraint tighter
  - Low ν (inviscid): convective constraint tighter

---

## Function: `solve_burgers`

### Code

```python
def solve_burgers(nx: int, L: float, nu: float, t_final: float,
                  u0_func: Callable, forcing: Optional[Callable] = None,
                  cfl: float = 0.5, spatial_order: int = 4,
                  save_interval: int = 10, verbose: bool = True) -> Dict:
    # Main solver for 1D viscous Burgers equation
    
    # Setup grid
    dx = L / nx
    x = np.linspace(0, L - dx, nx)
    u = u0_func(x)
    
    # Time integration loop
    while t < t_final:
        dt = compute_stable_timestep(u, dx, nu, cfl)
        
        if t + dt > t_final:
            dt = t_final - t
        
        u = rk4_step(u, t, dt, dx, nu, forcing, x, spatial_order)
        t += dt
        # ... save and print
    
    return {'x': x, 't': t_history, 'u': u_history, ...}
```

### What It Does

Main solver that integrates the Burgers equation from $t=0$ to $t=t_{final}$.

### Algorithm Flow

```
1. Setup grid: x = [0, dx, 2*dx, ..., L-dx]
2. Initialize: u = u0(x)
3. Loop while t < t_final:
   a. Compute stable dt
   b. Adjust if near t_final
   c. RK4 step
   d. Save periodically
4. Return results dictionary
```

### Grid Setup

```python
dx = L / nx
x = np.linspace(0, L - dx, nx)
```

This creates `nx` points from `0` to `L-dx`:
- Point `x[0] = 0`
- Point `x[nx-1] = L - dx`
- Point `x[0]` is periodic neighbor of `x[nx-1]`

### Key Design Choices

| Choice | Reason |
|--------|--------|
| `x = linspace(0, L-dx, nx)` | Periodic domain last point before L |
| Adaptive timestep | Automatic stability |
| `save_interval` | Control memory usage |
| Return dictionary | Easy access to all results |

### Parameters

| Parameter | Type | Description |
|-----------|------|-------------|
| `nx` | `int` | Number of grid points |
| `L` | `float` | Domain length |
| `nu` | `float` | Kinematic viscosity |
| `t_final` | `float` | Final simulation time |
| `u0_func` | `callable` | Initial condition $u_0(x)$ |
| `forcing` | `callable` | Optional forcing $f(x,t)$ |
| `cfl` | `float` | CFL number (default 0.5) |
| `spatial_order` | `int` | Spatial accuracy (2 or 4) |
| `save_interval` | `int` | Save every N steps |
| `verbose` | `bool` | Print progress |

### Returns

Dictionary containing:
- `x`: Grid points array
- `t`: Time history array
- `u`: Solution history (2D array: `[n_times, nx]`)
- `dt_history`: Timestep history
- `nx`, `dx`, `nu`: Problem parameters

---

## Usage Example

```python
import numpy as np
from solver import solve_burgers

# Define initial condition
def u0(x):
    return np.sin(2 * np.pi * x)

# Optional forcing
def forcing(x, t):
    return 0.1 * np.sin(2 * np.pi * x) * np.cos(t)

# Solve
result = solve_burgers(
    nx=128,
    L=1.0,
    nu=0.01,
    t_final=1.0,
    u0_func=u0,
    forcing=forcing,  # or None for unforced
    cfl=0.5,
    spatial_order=4
)

# Access results
x = result['x']
t = result['t']
u_final = result['u'][-1]
u_at_t05 = result['u'][len(result['t'])//2]
```

---

## Summary of Numerical Choices

| Aspect | Choice | Justification |
|--------|--------|---------------|
| Spatial discretization | 4th order central FD | High accuracy, non dissipative |
| Time integration | RK4 | Matches spatial order, explicit |
| Nonlinear term | Conservative form | Conservation, shock speeds |
| Boundary conditions | Periodic (modular) | Simple, full accuracy |
| Timestep | Adaptive CFL | Automatic stability |

---

## References

1. LeVeque, R.J. (2007). *Finite Difference Methods for Ordinary and Partial Differential Equations*. SIAM.
2. Hirsch, C. (2007). *Numerical Computation of Internal and External Flows*. Elsevier.