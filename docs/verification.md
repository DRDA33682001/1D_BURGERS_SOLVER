# verification.py - Systematic Verification Tests

## Overview

This module implements a comprehensive verification suite following best practices in computational science. Verification confirms we are *solving the equations correctly*.

---

## Verification vs Validation

| Concept | Question | Our Focus |
|---------|----------|-----------|
| **Verification** | "Are we solving the equations correctly?" | ✓ Yes |
| **Validation** | "Are we solving the correct equations?" | Not addressed |

---

## Function: `compute_errors`

### Code

```python
def compute_errors(u_numerical: np.ndarray, u_exact: np.ndarray, 
                   dx: float) -> Dict[str, float]:
    # Compute L1, L2, and Linf error norms
    error = u_numerical - u_exact
    return {
        'L1': dx * np.sum(np.abs(error)),
        'L2': np.sqrt(dx * np.sum(error**2)),
        'Linf': np.max(np.abs(error))
    }
```

### What It Does

Computes three standard error norms between numerical and exact solutions.

### Error Norm Definitions

$$L_1 = \Delta x \sum_i |u_i^{num} - u_i^{exact}|$$

$$L_2 = \sqrt{\Delta x \sum_i (u_i^{num} - u_i^{exact})^2}$$

$$L_\infty = \max_i |u_i^{num} - u_i^{exact}|$$

### Why These Norms?

| Norm | What It Measures | Use Case |
|------|------------------|----------|
| $L_1$ | Average absolute error | Global accuracy |
| $L_2$ | RMS error (most common) | Convergence studies |
| $L_\infty$ | Maximum pointwise error | Worst-case behavior |

### Why Include Δx?

The Δx factor makes the norms grid-independent approximations of continuous integrals.

---

## Function: `compute_convergence_rate`

### Code

```python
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
```

### What It Does

Computes observed order of accuracy from a sequence of errors on successively refined grids.

### Formula

$$p = \frac{\log(e_{coarse}/e_{fine})}{\log(r)}$$

where $r$ is the refinement ratio (typically 2).

### Why Check for Small Errors?

The `1e-14` threshold prevents division by zero and spurious rates at machine precision.

### Expected Results

| Scheme | Expected Rate |
|--------|---------------|
| 2nd-order spatial | p ≈ 2 |
| 4th-order spatial | p ≈ 4 |
| RK4 temporal | p ≈ 4 |

---

## Function: `run_grid_convergence_study`

### Code

```python
def run_grid_convergence_study() -> Tuple[List[int], Dict]:
    nu = 0.01
    t_final = 0.5
    nx_list = [32, 64, 128, 256, 512]
    
    u_exact_func, forcing = get_manufactured_solution(nu, L, omega=2.0, A=1.0)
    
    for order in [2, 4]:
        for nx in nx_list:
            result = solve_burgers(nx=nx, spatial_order=order, forcing=forcing, ...)
            err = compute_errors(result['u'][-1], u_exact, result['dx'])
```

### What It Does

Performs systematic mesh refinement to verify spatial accuracy.

### Test Configuration

| Parameter | Value | Reason |
|-----------|-------|--------|
| ν = 0.01 | Moderate viscosity | Smooth solutions |
| t_final = 0.5 | Short time | Limit error accumulation |
| nx = [32, 64, 128, 256, 512] | Factor of 2 refinement | Clean rate calculation |

### Why Use MMS?

Method of Manufactured Solutions provides known exact solution and tests ALL terms simultaneously.

### Expected Output

```
2th-order: Average rate: 2.01 (expected: 2)
4th-order: Average rate: 3.99 (expected: 4)
```

---

## Function: `run_timestep_convergence_study`

### Code

```python
def run_timestep_convergence_study() -> Tuple[List[float], List[float]]:
    # High viscosity and coarse grid so temporal error dominates
    nu = 0.1
    nx = 32
    
    # Reference solution with very small dt
    dt_ref = 1e-6
    
    # Test timesteps
    dt_list = [0.004, 0.002, 0.001, 0.0005]
```

### What It Does

Performs timestep refinement to verify temporal accuracy of RK4.

### Key Design Choices

| Choice | Reason |
|--------|--------|
| High viscosity (ν = 0.1) | Makes problem less stiff |
| Coarse grid (nx = 32) | Spatial error negligible |
| Reference dt = 1e-6 | Essentially exact temporal integration |

### Why Isolate Temporal Error?

To measure temporal convergence, spatial error must be negligible. Coarse grid with smooth solution achieves this.

### Expected Output

```
Average rate: 4.05 (expected: 4 for RK4)
```

---

## Function: `run_mms_verification_test`

### Code

```python
def run_mms_verification_test() -> Dict:
    u_exact_func, forcing = get_manufactured_solution(nu, L, omega=2.0, A=1.0)
    
    result = solve_burgers(
        u0_func=lambda x: u_exact_func(x, 0),
        forcing=forcing, ...
    )
    
    for t_check in [0.0, 0.25, 0.5, 0.75, 1.0]:
        err = compute_errors(u_num, u_exact, result['dx'])
```

### What It Does

Verifies complete solver using Method of Manufactured Solutions.

### What MMS Verifies

| Component | How Tested |
|-----------|------------|
| Convective term | Present in exact solution |
| Diffusive term | Present in exact solution |
| Forcing term | Must match to get correct solution |
| Time integration | Error bounded over time |
| Boundary conditions | Periodic BC handled |

### Expected Output

```
-> Forcing term verified: error remains O(dx^4)
```

---

## Function: `run_viscous_decay_test`

### Code

```python
def run_viscous_decay_test() -> Dict:
    A = 0.1  # Small amplitude
    
    for nu in [0.1, 0.05, 0.01]:
        theoretical_decay = np.exp(-nu * k**2 * t_final)
        numerical_decay = final_amp / initial_amp
        ratio = numerical_decay / theoretical_decay
```

### What It Does

Validates viscous term by comparing to analytical decay rate.

### Theory

For small amplitude, solution decays as:
$$u(x,t) = A e^{-\nu k^2 t} \sin(kx)$$

### Why Small Amplitude?

Small amplitude (A = 0.1) makes nonlinear term negligible, isolating viscous decay.

### Expected Output

```
Ratio close to 1.0 confirms correct viscous term treatment
```

---

## Function: `run_inviscid_steepening_test`

### Code

```python
def run_inviscid_steepening_test() -> Tuple[Dict, float]:
    nu = 1e-6  # Nearly inviscid
    T_b = compute_breaking_time(A, L)
    t_final = 0.9 * T_b
    
    for t_check in times_to_check:
        u_exact = inviscid_exact_solution(result['x'], t_actual)
        max_grad = np.max(np.abs(dudx))
```

### What It Does

Validates nonlinear wave steepening against exact solution from method of characteristics.

### Physical Setup

| Parameter | Value | Reason |
|-----------|-------|--------|
| ν = 1e-6 | Nearly inviscid | Nonlinear effects dominate |
| t_final = 0.9 Tᵦ | 90% of breaking | Before shock forms |

### Verification Metrics

| Metric | Initial | Final |
|--------|---------|-------|
| max\|∂u/∂x\| | 6.28 | ~60 (9.5× increase) |

---

## Function: `run_forcing_effect_test`

### Code

```python
def run_forcing_effect_test() -> Tuple[Dict, Dict]:
    # Unforced: decays
    result_unforced = solve_burgers(forcing=None, ...)
    
    # Forced: maintained
    result_forced = solve_burgers(forcing=forcing, ...)
```

### What It Does

Compares forced vs unforced solutions.

### Expected Behavior

| Solution | Behavior |
|----------|----------|
| Unforced | Amplitude decays |
| Forced | Amplitude maintained |

---

## Function: `run_conservative_form_test`

### Code

```python
def run_conservative_form_test() -> Tuple[Dict, Dict]:
    # Conservative (default)
    result_cons = solve_burgers(...)
    
    # Non-conservative (custom loop with conservative=False)
    conv = compute_convective_term(u, dx, order, conservative=False)
```

### What It Does

Compares conservative vs non-conservative formulations near breaking time.

### Forms Compared

- **Conservative:** ½ ∂(u²)/∂x
- **Non-conservative:** u ∂u/∂x

### Expected Results

Both forms similar for smooth pre-shock solutions.

---

## Function: `run_cfl_stability_test`

### Code

```python
def run_cfl_stability_test() -> Dict:
    cfl_values = [0.1, 0.2, ..., 1.5]
    
    for cfl in cfl_values:
        if np.isnan(u_max) or u_max > 10:
            status = "UNSTABLE"
```

### What It Does

Maps stability boundary for different CFL numbers.

### Expected Results

| CFL Range | Status |
|-----------|--------|
| 0.1 - 1.3 | Stable |
| ≥ 1.5 | Unstable |

---

## Function: `run_robustness_tests`

### Code

```python
def run_robustness_tests():
    # Viscosity range
    for nu in [1.0, 0.1, 0.01, 0.001]:
        result = solve_burgers(nu=nu, ...)
    
    # Long time integration
    result = solve_burgers(t_final=5.0, ...)
```

### What It Does

Tests solver across extreme parameter ranges.

---

## Verification Summary Table

| Test | Expected | Confirms |
|------|----------|----------|
| Grid convergence (2nd) | rate ≈ 2 | Spatial discretization |
| Grid convergence (4th) | rate ≈ 4 | Spatial discretization |
| Timestep convergence | rate ≈ 4 | RK4 implementation |
| MMS error | O(Δx⁴) | All terms correct |
| Viscous decay | ratio ≈ 1 | Diffusion term |
| Inviscid steepening | gradient ↑ 9.5× | Nonlinear term |
| Conservative form | small diff | Formulation choice |
| CFL stability | stable ≤ 1.3 | Timestep selection |

---

## Usage

```python
from verification import run_all_verification_tests

results = run_all_verification_tests()
nx_list, grid_errors = results['grid']
result_steep, T_b = results['steepening']
```

---

## References

1. Roache, P.J. (1998). *Verification and Validation in Computational Science and Engineering*. Hermosa.
2. Oberkampf, W.L. & Roy, C.J. (2010). *Verification and Validation in Scientific Computing*. Cambridge.