# plots.py - Visualization Functions

## Overview

This module provides publication quality plotting functions for visualizing solver results, verification tests, and physical phenomena.

---

## Global Settings

### Code

```python
plt.rcParams['mathtext.fontset'] = 'stix'
plt.rcParams['font.family'] = 'STIXGeneral'
plt.rcParams['font.size'] = 12
```

### Why These Settings?

| Setting | Purpose |
|---------|---------|
| `mathtext.fontset = 'stix'` | LaTeX style math rendering for equations in labels |
| `font.family = 'STIXGeneral'` | Consistent font matching STIX math symbols |
| `font.size = 12` | Readable default size for figures |

### Why Not Use Full LaTeX?

| Approach | Pros | Cons |
|----------|------|------|
| `text.usetex = True` | True LaTeX rendering | Requires LaTeX installation, slower |
| `mathtext` (our choice) | Works without LaTeX, fast | Slightly less perfect rendering |

We chose `mathtext` for portability the code runs without requiring a LaTeX installation.

---

## Function: `plot_solution_evolution`

### Code

```python
def plot_solution_evolution(result: Dict, n_times: int = 5, 
                           title: str = "Viscous Solution Evolution (Unforced)",
                           filename: Optional[str] = None):
    fig, ax = plt.subplots(figsize=(10, 6))
    
    n_saved = len(result['t'])
    indices = np.linspace(0, n_saved - 1, n_times, dtype=int)
    colors = plt.cm.viridis(np.linspace(0, 0.9, n_times))
    
    for i, idx in enumerate(indices):
        t = result['t'][idx]
        u = result['u'][idx]
        ax.plot(result['x'], u, '-', color=colors[i], linewidth=2, label=f'$t = {t:.3f}$')
```

### What It Does

Plots solution profiles at multiple time levels to show evolution.

### Key Design Choices

| Choice | Reason |
|--------|--------|
| `np.linspace` for indices | Evenly spaced time snapshots regardless of save frequency |
| `plt.cm.viridis` colormap | Perceptually uniform, colorblind-friendly |
| `linewidth=2` | Clearly visible lines |
| LaTeX labels `$t = ...$` | Professional appearance |

### Output

`solution_evolution.png` - Shows how solution evolves over time (decay, steepening, etc.)

---

## Function: `plot_convergence`

### Code

```python
def plot_convergence(nx_list: List[int], errors_2nd: List[float], 
                    errors_4th: List[float], filename: Optional[str] = None):
    fig, ax = plt.subplots(figsize=(8, 6))
    
    dx_list = [1.0/nx for nx in nx_list]
    
    # Data points
    ax.loglog(dx_list, errors_2nd, 'bo-', linewidth=2, markersize=8, label='2nd order')
    ax.loglog(dx_list, errors_4th, 'rs-', linewidth=2, markersize=8, label='4th order')
    
    # Reference slopes
    dx_ref = np.array([dx_list[0], dx_list[-1]])
    ax.loglog(dx_ref, errors_2nd[0]*(dx_ref/dx_ref[0])**2, 'b--', alpha=0.5, 
              label=r'$\mathcal{O}(\Delta x^2)$')
    ax.loglog(dx_ref, errors_4th[0]*(dx_ref/dx_ref[0])**4, 'r--', alpha=0.5, 
              label=r'$\mathcal{O}(\Delta x^4)$')
```

### What It Does

Creates log log plot showing grid convergence with reference slopes.

### Key Design Choices

| Choice | Reason |
|--------|--------|
| Log-log scale | Power law relationships appear as straight lines |
| Reference slopes | Visual confirmation of convergence rate |
| Different markers (`o`, `s`) | Distinguish 2nd vs 4th order data |
| Dashed reference lines | Don't obscure data points |

### How Reference Slopes Work

For error $e \propto \Delta x^p$:
- On log-log plot: $\log e = p \log \Delta x + C$
- Slope = order of accuracy $p$
- Reference line: `errors[0] * (dx/dx[0])**p` starts at first data point

### Output

`grid_convergence.png` - Verifies spatial accuracy

---

## Function: `plot_timestep_convergence`

### Code

```python
def plot_timestep_convergence(dt_list: List[float], errors: List[float],
                              filename: Optional[str] = None):
    # Filter out invalid errors
    valid_idx = [i for i, e in enumerate(errors) if e > 0 and not np.isnan(e)]
    dt_valid = [dt_list[i] for i in valid_idx]
    errors_valid = [errors[i] for i in valid_idx]
    
    ax.loglog(dt_valid, errors_valid, 'go-', linewidth=2, markersize=8, label='RK4')
```

### What It Does

Creates log log plot showing timestep convergence for RK4.

### Key Design Choices

| Choice | Reason |
|--------|--------|
| Filter invalid errors | Very small dt can give machine precision errors or NaN |
| Green color | Distinguishes from spatial convergence plots |
| Single reference slope | Only one time integrator (RK4) tested |

### Output

`timestep_convergence.png` - Verifies temporal accuracy (should show slope = 4 for RK4)

---

## Function: `plot_steepening`

### Code

```python
def plot_steepening(result: Dict, T_b: float, filename: Optional[str] = None):
    times = [0, 0.25*T_b, 0.5*T_b, 0.75*T_b, 0.9*T_b]
    
    fig, axes = plt.subplots(2, 3, figsize=(12, 8))
    
    for i, t_target in enumerate(times):
        # ... plot numerical vs exact
        u_exact = inviscid_exact_solution(result['x'], t_actual)
        ax.plot(result['x'], u_num, 'b-', linewidth=2, label='Numerical')
        ax.plot(result['x'], u_exact, 'r--', linewidth=1.5, label='Exact')
    
    # Characteristics diagram in last panel
    ax_char = axes[1, 2]
    for x0 in x0_chars:
        u0 = np.sin(2 * np.pi * x0)
        x_char = (x0 + u0 * t_chars) % 1.0
        ax_char.plot(t_chars, x_char, 'b-', linewidth=0.5, alpha=0.7)
```

### What It Does

Creates 6 panel figure:
- 5 panels: Solution at different $t/T_b$ ratios with exact comparison
- 1 panel: Characteristics diagram

### Key Design Choices

| Choice | Reason |
|--------|--------|
| Times as fractions of $T_b$ | Physical meaning   how close to breaking |
| Numerical + exact overlay | Direct verification against analytical solution |
| Characteristics panel | Shows physical mechanism of steepening |
| `% 1.0` for x_char | Handles periodic wraparound |

### Characteristics Diagram Explanation

Each line shows path of a fluid particle: $x(t) = x_0 + u_0 \cdot t$

- Particles with $u_0 > 0$ move right
- Particles with $u_0 < 0$ move left
- Lines converge → characteristics cross → shock forms at $T_b$

### Output

`wave_steepening.png` - Multi panel verification of inviscid steepening

---

## Function: `plot_steepening_progression`

### Code

```python
def plot_steepening_progression(result: Dict, T_b: float, filename: Optional[str] = None):
    times = [0, 0.25*T_b, 0.5*T_b, 0.75*T_b, 0.9*T_b]
    colors = plt.cm.plasma(np.linspace(0, 0.9, len(times)))
    
    for i, t_target in enumerate(times):
        ax.plot(result['x'], u_num, '-', color=colors[i], linewidth=2,
                label=f'$t/T_b = {t_actual/T_b:.2f}$')
    
    ax.annotate(r'Wave steepens as $t \rightarrow T_b$', 
                xy=(0.55, -0.3), fontsize=11,
                xytext=(0.15, -0.9), 
                arrowprops=dict(arrowstyle='->', color='gray', lw=1.5),
                bbox=dict(boxstyle='round,pad=0.3', facecolor='wheat', alpha=0.7))
```

### What It Does

Single figure showing all time levels overlaid for clear visualization of steepening.

### Key Design Choices

| Choice | Reason |
|--------|--------|
| `plasma` colormap | Good contrast, shows time progression (dark→light) |
| Annotation with arrow | Directs viewer to key feature |
| `bbox` with wheat color | Makes annotation readable over plot |
| Position `(0.15, -0.9)` | Lower left to avoid legend overlap |

### Output

`steepening_progression.png` - Clear single figure visualization

---

## Function: `plot_gradient_evolution`

### Code

```python
def plot_gradient_evolution(result: Dict, T_b: float, filename: Optional[str] = None):
    for idx in range(len(result['t'])):
        dudx = compute_first_derivative(u, result['dx'], order=4)
        max_grad = np.max(np.abs(dudx))
        max_grads.append(max_grad)
    
    ax.plot(np.array(times)/T_b, max_grads, 'b-', linewidth=2)
    ax.axvline(x=1.0, color='r', linestyle='--', linewidth=2, label=r'Breaking time $T_b$')
```

### What It Does

Shows maximum gradient growth over time, demonstrating approach to singularity.

### Key Design Choices

| Choice | Reason |
|--------|--------|
| X-axis as $t/T_b$ | Normalized time shows proximity to breaking |
| Vertical line at $T_b$ | Visual reference for breaking time |
| Uses `compute_first_derivative` | Consistent with solver's gradient computation |

### Physical Meaning

- Gradient starts at $2\pi \approx 6.28$ for $\sin(2\pi x)$
- Should grow toward infinity as $t \to T_b$
- Our test shows ~9.5× increase at $t = 0.9 T_b$

### Output

`gradient_evolution.png` - Quantifies steepening

---

## Function: `plot_mms_verification`

### Code

```python
def plot_mms_verification(result: Dict, u_exact_func, filename: Optional[str] = None):
    times_to_plot = [0.0, 0.5, 1.0]
    
    for i, t_target in enumerate(times_to_plot):
        u_num = result['u'][idx]
        u_exact = u_exact_func(result['x'], t_actual)
        
        error = np.max(np.abs(u_num - u_exact))
        ax.set_title(f'$t = {t_actual:.2f}$, max error $= {error:.2e}$', fontsize=12)
```

### What It Does

3 panel comparison of numerical vs manufactured solution at different times.

### Key Design Choices

| Choice | Reason |
|--------|--------|
| Three time snapshots | Shows error behavior over time |
| Error in title | Quantitative verification at a glance |
| Scientific notation `:.2e` | Appropriate for small errors |

### Output

`mms_verification.png` - Demonstrates solver correctness

---

## Function: `plot_forcing_effect`

### Code

```python
def plot_forcing_effect(result_unforced: Dict, result_forced: Dict, 
                        u_exact_func, filename: Optional[str] = None):
    # Top left: Unforced (decays)
    # Top right: Forced (maintained)
    # Bottom left: Amplitude comparison
    # Bottom right: Error vs exact
```

### What It Does

4-panel comparison showing effect of forcing term.

### Panel Layout

| Panel | Shows |
|-------|-------|
| Top left | Unforced solution decays due to viscosity |
| Top right | Forced solution maintains amplitude |
| Bottom left | Amplitude over time (quantitative) |
| Bottom right | Error vs MMS exact (forcing works correctly) |

### Output

`forcing_effect.png` - Verifies forcing implementation

---

## Function: `plot_viscous_decay`

### Code

```python
def plot_viscous_decay(results: Dict, filename: Optional[str] = None):
    # Theoretical decay: A*exp(-nu*k^2*t)
    amp_theory = amp[0] * np.exp(-nu * k**2 * result['t'])
    ax.plot(result['t'], amp_theory, color=color, linewidth=1.5, linestyle='--')
```

### What It Does

2 panel verification of viscous term against theoretical decay rate.

### Theoretical Background

For small amplitude, linearized solution:
$$u(x,t) \approx A e^{-\nu k^2 t} \sin(kx)$$

where $k = 2\pi/L$.

### Output

`viscous_decay.png` - Verifies diffusion term

---

## Function: `plot_conservative_comparison`

### Code

```python
def plot_conservative_comparison(result_cons: Dict, result_noncons: Dict, ...):
    # Energy evolution
    energy_cons = [dx * np.sum(result_cons['u'][i]**2) for i in range(...)]
    energy_cons_norm = [e/E0 for e in energy_cons]
```

### What It Does

4-panel comparison of conservative vs non conservative formulations.

### Panel Layout

| Panel | Shows |
|-------|-------|
| Top left | Final solution profiles |
| Top right | Difference between methods |
| Bottom left | Normalized energy $E(t)/E(0)$ |
| Bottom right | Maximum gradient evolution |

### Why Energy Matters

Conservative form should preserve discrete energy better this plot verifies that.

### Output

`conservative_comparison.png` - Validates formulation choice

---

## Function: `plot_cfl_stability`

### Code

```python
def plot_cfl_stability(cfl_results: Dict, filename: Optional[str] = None):
    if stable_cfls:
        ax.scatter(stable_cfls, [1]*len(stable_cfls), c='green', s=100, 
                   marker='o', label='Stable', zorder=3)
    if unstable_cfls:
        ax.scatter(unstable_cfls, [1]*len(unstable_cfls), c='red', s=100, 
                   marker='x', label='Unstable', zorder=3)
```

### What It Does

3-panel CFL stability analysis.

### Panel Layout

| Panel | Shows |
|-------|-------|
| Left | Stability diagram (green=stable, red=unstable) |
| Middle | Solution magnitude vs CFL |
| Right | Energy vs CFL |

### Output

`cfl_stability.png` - Maps stability boundary

---

## Function: `plot_cfl_solutions`

### Code

```python
def plot_cfl_solutions(cfl_results: Dict, filename: Optional[str] = None):
    cfl_to_plot = [0.3, 0.5, 0.7, 0.9]
    cfl_to_plot = [c for c in cfl_to_plot if c in stable_results]
```

### What It Does

Overlays solution profiles for different stable CFL values.

### Purpose

Shows that stable solutions are consistent regardless of CFL choice.

### Output

`cfl_solutions.png` - Demonstrates solution consistency

---

## Output Summary

| Filename | Purpose | Panels |
|----------|---------|--------|
| `solution_evolution.png` | Show solution over time | 1 |
| `grid_convergence.png` | Verify spatial accuracy | 1 |
| `timestep_convergence.png` | Verify temporal accuracy | 1 |
| `wave_steepening.png` | Inviscid steepening + exact | 6 |
| `steepening_progression.png` | Clear steepening view | 1 |
| `gradient_evolution.png` | Gradient growth | 1 |
| `mms_verification.png` | MMS comparison | 3 |
| `forcing_effect.png` | Forced vs unforced | 4 |
| `viscous_decay.png` | Diffusion verification | 2 |
| `conservative_comparison.png` | Form comparison | 4 |
| `cfl_stability.png` | Stability diagram | 3 |
| `cfl_solutions.png` | CFL consistency | 1 |

---

## Usage Example

```python
from plots import plot_convergence, plot_steepening
from verification import run_grid_convergence_study, run_inviscid_steepening_test

# Run tests
nx_list, errors = run_grid_convergence_study()
result, T_b = run_inviscid_steepening_test()

# Generate plots
plot_convergence(nx_list, errors[2], errors[4], filename='results/grid_convergence.png')
plot_steepening(result, T_b, filename='results/wave_steepening.png')
```