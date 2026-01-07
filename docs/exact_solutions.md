# exact_solutions.py - Analytical Solutions for Verification

## Overview

This module provides exact analytical solutions used for verifying the numerical solver:

1. **Method of Manufactured Solutions (MMS)** - For verifying the complete solver
2. **Inviscid Exact Solution** - Using method of characteristics
3. **Breaking Time Calculation** - For shock formation prediction

---

## Function: `get_manufactured_solution`

### Code

```python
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
```

### What It Does

Generates a manufactured solution for the Method of Manufactured Solutions (MMS) verification technique.

**Manufactured Solution:**

$$u_{exact}(x,t) = A \sin(kx) \cos(\omega t)$$

where $k = 2\pi/L$.

**Forcing Term Derivation:**

For the Burgers equation $\frac{\partial u}{\partial t} + u\frac{\partial u}{\partial x} = \nu \frac{\partial^2 u}{\partial x^2} + f$, we substitute $u_{exact}$ and solve for $f$:

$$f(x,t) = \underbrace{-A\omega \sin(kx)\sin(\omega t)}_{\text{from } \partial u/\partial t} + \underbrace{A^2 k \sin(kx)\cos(kx)\cos^2(\omega t)}_{\text{from } u \cdot \partial u/\partial x} + \underbrace{\nu A k^2 \sin(kx)\cos(\omega t)}_{\text{from } \nu \cdot \partial^2 u/\partial x^2}$$

### Why MMS?

| Reason | Explanation |
|--------|-------------|
| **Rigorous verification** | Tests ALL terms simultaneously (convection + diffusion + forcing) |
| **Known exact solution** | Provides reference for computing numerical error |
| **Term-by-term verification** | Any implementation error will cause convergence rate degradation |
| **Industry standard** | Widely accepted verification methodology in CFD |

### Why This Specific Solution?

| Choice | Reason |
|--------|--------|
| Sine in space | Smooth, periodic compatible with boundary conditions |
| Cosine in time | Smooth temporal variation, easy to differentiate |
| Single mode | Simple yet exercises all terms in the equation |

### Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `nu` | `float` | required | Viscosity coefficient |
| `L` | `float` | 1.0 | Domain length |
| `omega` | `float` | 2.0 | Temporal angular frequency |
| `A` | `float` | 1.0 | Amplitude |

### Returns

- `u_exact(x, t)` - Function that computes exact solution at any (x, t)
- `forcing(x, t)` - Function that computes required forcing at any (x, t)

---

## Function: `inviscid_exact_solution`

### Code

```python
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
```

### What It Does

Computes the exact solution for the inviscid Burgers equation using the method of characteristics.

**Problem:**

$$\frac{\partial u}{\partial t} + u\frac{\partial u}{\partial x} = 0, \quad u(x,0) = A\sin(kx)$$

**Implicit Solution:**

Along characteristics, $u$ is constant and $\frac{dx}{dt} = u$. This gives:

$$u = A\sin(k(x - ut))$$

This is an implicit equation that must be solved iteratively for each grid point.

### Why This Approach?

| Choice | Reason |
|--------|--------|
| **Method of characteristics** | Provides exact analytical solution for comparison |
| **Implicit formulation** | Correct mathematical form; explicit form doesn't exist |
| **fsolve** | Robust root-finding for nonlinear implicit equations |
| **Initial guess = initial condition** | Good starting point, ensures convergence |
| **Point-by-point solution** | Each x requires separate nonlinear solve |

### Why Not Other Methods?

| Alternative | Why Not Used |
|-------------|--------------|
| Explicit formula | Doesn't exist for nonlinear Burgers |
| Cole-Hopf transform | Only works for viscous case |
| Finite difference | Would give numerical, not exact, solution |

### Physical Interpretation

The method of characteristics shows:

1. **Information propagates along characteristics** where $dx/dt = u$
2. **u is constant along each characteristic** (for inviscid case)
3. **Characteristics are straight lines** with slope $1/u_0$
4. **Characteristics cross** when faster waves overtake slower ones → shock formation

### Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `x` | `np.ndarray` | required | Spatial grid points |
| `t` | `float` | required | Time at which to evaluate solution |
| `A` | `float` | 1.0 | Initial amplitude |
| `L` | `float` | 1.0 | Domain length |

### Returns

`np.ndarray` - Exact solution values at each grid point

### Limitations

- Only valid for $t < T_b$ (before shock formation)
- Convergence may fail very close to breaking time
- Falls back to initial condition if solve fails

---

## Function: `compute_breaking_time`

### Code

```python
def compute_breaking_time(A: float = 1.0, L: float = 1.0) -> float:
    #Compute breaking time for sine wave initial condition.
    return L / (2 * np.pi * A)
```

### What It Does

Computes the time at which the inviscid solution develops a shock (breaking time).

**Formula:**

$$T_b = \frac{L}{2\pi A} = \frac{1}{\max|\partial u_0/\partial x|}$$

### Derivation

For $u_0(x) = A\sin(2\pi x/L)$:

1. **Initial gradient:** $\frac{\partial u_0}{\partial x} = \frac{2\pi A}{L}\cos(2\pi x/L)$

2. **Maximum gradient magnitude:** $\left|\frac{\partial u_0}{\partial x}\right|_{max} = \frac{2\pi A}{L}$

3. **Characteristics cross when:** The Jacobian of the characteristic mapping becomes zero, i.e., $1 + t \cdot \frac{\partial u_0}{\partial x} = 0$

4. **Breaking time:** $T_b = \frac{1}{|(\partial u_0/\partial x)_{min}|} = \frac{L}{2\pi A}$

### Why This Formula?

| Aspect | Explanation |
|--------|-------------|
| **Physical meaning** | Time when gradient becomes infinite |
| **Depends on amplitude** | Larger A → faster steepening → earlier breaking |
| **Depends on wavelength** | Larger L → gentler gradients → later breaking |
| **For A=1, L=1** | $T_b = 1/(2\pi) \approx 0.159$ |

### Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `A` | `float` | 1.0 | Initial amplitude |
| `L` | `float` | 1.0 | Domain length |

### Returns

`float` - Breaking time $T_b$

---

## Usage Example

```python
import numpy as np
from exact_solutions import (get_manufactured_solution, 
                              inviscid_exact_solution, 
                              compute_breaking_time)

# Setup grid
x = np.linspace(0, 1, 128)

# MMS verification
nu = 0.01
u_exact, forcing = get_manufactured_solution(nu)
u_mms = u_exact(x, t=0.5)
f_mms = forcing(x, t=0.5)

# Inviscid exact solution
T_b = compute_breaking_time(A=1.0, L=1.0)  # ≈ 0.159
u_inv = inviscid_exact_solution(x, t=0.9*T_b)  # 90% of breaking time
```

---

## References

1. Whitham, G.B. (1974). *Linear and Nonlinear Waves*. Wiley.
2. LeVeque, R.J. (2002). *Finite Volume Methods for Hyperbolic Problems*. Cambridge.
3. Roache, P.J. (1998). *Verification and Validation in Computational Science and Engineering*. Hermosa.