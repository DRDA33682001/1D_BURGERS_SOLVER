# 1D Burgers Equation Solver

A numerical solver for the one dimensional viscous Burgers equation with periodic boundary conditions.

## Equation

$$\frac{\partial u}{\partial t} + u\frac{\partial u}{\partial x} = \nu \frac{\partial^2 u}{\partial x^2} + f(x,t)$$

## Features

- 4th order central finite differences for spatial discretization
- 4th order Runge Kutta time integration
- Conservative form treatment of nonlinear term
- Adaptive CFL based timestep selection
- Comprehensive verification suite

## Repository Structure

```
1D_BURGERS_SOLVER/
├── docs/                          # Documentation
│   ├── exact_solutions.md
│   ├── plots.md
│   ├── solver.md
│   └── verification.md
├── results/                       # Output plots
│   ├── cfl_solutions.png
│   ├── cfl_stability.png
│   ├── conservative_comparison.png
│   ├── forcing_effect.png
│   ├── gradient_evolution.png
│   ├── grid_convergence.png
│   ├── mms_verification.png
│   ├── solution_evolution.png
│   ├── steepening_progression.png
│   ├── timestep_convergence.png
│   ├── viscous_decay.png
│   └── wave_steepening.png
├── src/                           # Source code
│   ├── __init__.py
│   ├── exact_solutions.py
│   ├── plots.py
│   ├── solver.py
│   └── verification.py
├── LICENSE
├── main.py                        # Entry point
├── README.md
├── REPORT.md                      # Technical report
└── requirements.txt
```

## Installation

```bash
pip install -r requirements.txt
```

## Quick Start

```python
import numpy as np
import sys
sys.path.insert(0, 'src')
from solver import solve_burgers

# Define initial condition
def u0(x):
    return np.sin(2 * np.pi * x)

# Solve
result = solve_burgers(
    nx=128,
    L=1.0,
    nu=0.01,
    t_final=1.0,
    u0_func=u0
)

# Access solution
x = result['x']
u_final = result['u'][-1]
```

## Run All Tests

```bash
python main.py
```

This runs the complete verification suite and generates all plots in the `results/` directory.

## Documentation

Detailed documentation for each module is available in the `docs/` folder:

| File | Description |
|------|-------------|
| `solver.md` | Core solver functions, stencils, numerical choices |
| `exact_solutions.md` | MMS and inviscid exact solutions |
| `verification.md` | All verification tests and methodology |
| `plots.md` | Plotting functions and output descriptions |

## Results Preview

### Grid Convergence
![Grid Convergence](results/grid_convergence.png)

### Wave Steepening
![Wave Steepening](results/steepening_progression.png)

### Viscous Decay
![Viscous Decay](results/viscous_decay.png)

## Technical Report

See [REPORT.md](REPORT.md) for the complete technical report including:
- Mathematical formulation
- Numerical method justifications
- Verification results
- Analysis and conclusions

## License

MIT License - see [LICENSE](LICENSE) for details.