# DiAnOpt

DiAnOpt is a finite element framework written in [JAX](https://github.com/jax-ml/jax)
for axisymmetric flow, heat transfer and thermoelastic analysis. It is built
with differentiable design optimization in mind: everything that depends on
nodal coordinates, material properties or the solution is JAX code, and the
sparse linear solve has a discrete-adjoint gradient.

The repository includes one worked example: a cooled turbine disk (**TWD**)
with an air-filled rotating cavity, analysed in the meridional (r, z) plane.

## What the TWD example solves

The analysis runs in one direction, each step feeding the next:

1. **Rotating cavity flow.** Incompressible, steady flow in the rotating frame
   (Coriolis and centrifugal terms), discretized with axisymmetric Q2-Q1
   Taylor-Hood elements (`AXTH21`) with three velocity components (u, v, w)
   and pressure. The nonlinear problem is solved by Newton or Picard
   iteration, with the rotational Reynolds number stepped up to the target.
2. **Conjugate heat transfer.** One temperature field over the disk, the
   spacer and the air (`AXAD9`). The air velocity from step 1 supplies the
   advection term. Inlet and rim temperatures are prescribed.
3. **Thermoelastic stress.** Axisymmetric elasticity in the two solids
   (`AXE9`) under thermal strain and centrifugal load. The drum-shaft
   attachment is either a distributed elastic support or clamped.
4. **Post-processing.** Gauss-point stresses, least-squares recovery of nodal
   stresses, von Mises stress, support reactions, mass and heat balance
   checks, plots and VTK files.

All quantities are in SI units. The material properties in the driver are
representative values, not certified material data.

## Repository layout

```
DiAnOpt/                    the package
    fengine.py              DOF numbering, element inputs, quadrature,
                            reduced-system assembly, linear solver backends
                            with adjoint, nonlinear (Newton/Picard) iteration
    elibrary.py             element routines: CAD, AXAD, CTH21, AXTH21,
                            AXTH21 Newton tangent, AXE
    geometry.py             lines, circular arcs, cubic Hermite curves,
                            transfinite (Coons) patches
    mesh.py                 patch meshing, stitching, subdomain and
                            pressure-mesh extraction, mesh plots
    boundary_support.py     elastic (spring) supports on boundary edges
    post.py                 stress recovery (JAX) and VTK export (NumPy)
generate_mesh.py            builds the TWD geometry and Q9 mesh, saves TWD_Mesh.npz
run_cht_stress_elastic.py   flow, heat transfer and stress analysis on the saved mesh
requirements.txt            Python dependencies
```

Two generated items are not tracked in git: `TWD_Mesh.npz`, the mesh
archive written by `generate_mesh.py`, and `results/`, the VTK output
folder created by `run_cht_stress_elastic.py`.

## Requirements

Tested with:

| Package | Version |
|---|---|
| Python | 3.13 |
| jax, jaxlib | 0.10.0 |
| numpy | 2.4 |
| scipy | 1.17 |
| matplotlib | 3.11 |
| pypardiso (optional) | 0.4.7 |

```
pip install -r requirements.txt
```

`pypardiso` provides the Intel MKL PARDISO solver. It is optional and is
installed only on x86-64 machines, where MKL is available. Without it,
DiAnOpt warns and falls back to SciPy SuperLU.

## Running the example

From the repository root:

```
python generate_mesh.py
python run_cht_stress_elastic.py
```

Run `generate_mesh.py` once after cloning, since the mesh archive is not in
the repository. After that it only needs to be rerun after changing the
geometry, the mesh subdivisions or the region assignments. Operating conditions, material
properties and boundary conditions are set in `run_cht_stress_elastic.py`.

The driver prints a summary of each stage, shows plots when
`SHOW_PLOTS = True`, and writes these files to `results/`:

| File | Contents |
|---|---|
| `TWD_Fluid.vtk` | velocity components, meridional speed, fluid temperature |
| `TWD_Pressure.vtk` | gauge pressure |
| `TWD_Temperature.vtk` | temperature over the whole domain |
| `TWD_Stress_Elastic.vtk` or `TWD_Stress_Clamped.vtk` | displacements, stress components, von Mises stress |

The files are legacy VTK and open in ParaView. The meridional plane is
written as the VTK XY plane (r along X, z along Y).

## Main settings

In `run_cht_stress_elastic.py`:

| Setting | Meaning |
|---|---|
| `LINEAR_SOLVER` | `"pardiso"` (default), `"superlu"` or `"dense"` |
| `USE_NEWTON` | `1` Newton-Raphson, `0` Picard |
| `NONLIN` | `1` nonlinear flow, `0` linear rotating flow |
| `RE_ROT_TARGET` | target rotational Reynolds number, rho·omega·R²/mu |
| `MASS_FLOW_RATE` | coolant mass flow for the modeled half, kg/s |
| `TIN`, `TRIM`, `T_REF` | inlet, rim and stress-free temperatures, K |
| `STRUCTURAL_SUPPORT_MODE` | `"elastic"` or `"clamped"` drum-shaft attachment |

The solver backend can also be changed from code with
`fengine.set_linear_solver(name)`. The dense backend is meant for small
verification problems and refuses systems larger than
`fengine.DENSE_MAX_FREE_DOFS` (20,000 free DOFs).

## Conventions

- **DOF ordering is by component:** all u_r DOFs, then all u_z DOFs. For
  `AXTH21` the element ordering is [u0..u8, v0..v8, w0..w8, p0..p3].
  Element routines must follow the same ordering.
- **Element integrals are per radian.** The 2π factor is omitted in the
  elements and applied in the driver to reactions, heat flows and mass flows.
- **IDs are zero-based in code.** Curve and patch numbers in comments and
  figures are one-based, which is why the driver subtracts 1.
- **Region IDs:** 0 = disk, 1 = spacer, 2 = air.
- **JAX float64** must be enabled at the top of every driver script:
  `jax.config.update("jax_enable_x64", True)`.

## Differentiability

The sparse linear solve (`fengine.solve_sparse_system`) has a custom
discrete-adjoint VJP for all three backends, and the stress recovery in
`post.py` is JAX code, so gradients can flow from a linear solve to stress
outputs. Two parts are not yet differentiable: the mesh generation (which
builds node coordinates in NumPy) and the nonlinear flow iteration (a Python
loop; an implicit adjoint at the converged state is not implemented yet).

## Author

Niharika Akula

## License

MIT License. Copyright (c) 2026 Niharika Akula. See [LICENSE](LICENSE).
