"""Run TWD CFD, conjugate heat transfer and thermoelastic analysis on a cached mesh.

Run generate_mesh.py first, and rerun it only after changing mesh or geometry
settings. Change operating conditions, material properties and BCs here.
All VTK files are written to the problem-specific results directory.
"""
from pathlib import Path
import json
import time
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import matplotlib.pyplot as plt
from DiAnOpt import mesh as msh
import numpy as np
import matplotlib.tri as mtri
from DiAnOpt import fengine as fe
from DiAnOpt import post as pst


from DiAnOpt import elibrary as el



# Linear solver: "pardiso" (falls back to SuperLU if unavailable),
# "superlu", or "dense" (small verification problems only).
LINEAR_SOLVER = "pardiso"
USE_NEWTON = 1  # 0: Picard, 1: Newton-Raphson
fe.set_linear_solver(LINEAR_SOLVER)

# post.py (stress recovery) uses the same fengine backend selected above.
from DiAnOpt import boundary_support as bnd


PROBLEM_DIR = Path(__file__).resolve().parent
MESH_FILE = PROBLEM_DIR / "TWD_Mesh.npz"
RESULTS_DIR = PROBLEM_DIR / "results"
MESH_FORMAT_VERSION = 1


# ============================================================
# ANALYSIS PARAMETERS (SI)
# ============================================================
NONLIN = 1                    # 0: linear rotating flow; 1: nonlinear (USE_NEWTON selects solver)
# Rotational Reynolds number: Re_theta = rho*omega*R**2/mu.
# R is the outer disk radius stored in the mesh archive.
RE_ROT_TARGET = 500 # 3686.702702702703 gives the previous nominal 2 rad/s
if RE_ROT_TARGET == 0.0:
    RE_ROT_NUMBERS = [0.0]
else:
    RE_ROT_NUMBERS = [0.0,0.05*RE_ROT_TARGET,0.10*RE_ROT_TARGET,
                      0.25*RE_ROT_TARGET,0.50*RE_ROT_TARGET,
                      0.75*RE_ROT_TARGET,RE_ROT_TARGET]
# Set RE_ROT_TARGET = 0.0 for a nonrotating case (in either mode).
# Linear mode uses only the last value; nonlinear mode uses all stages.
MASS_FLOW_RATE = 3.1965705250276144e-5  # kg/s, modeled half; former Re_in = 100
# Air density, viscosity and inlet mass flow are fixed during continuation.
TIN = 300.0                   # K
TRIM = 600.0                  # K
T_REF = 300.0                 # K, stress-free temperature of both solids
MAX_ITERATIONS = 150
TOLERANCE = 1.0e-3
RELAXATION_FACTOR = 1
SHOW_PLOTS = True

# Representative constant properties, not certified material data.
property_cards = [
    {"name": "Disk (nickel alloy)", "thermal_conductivity": 15.0,
     "elastic_modulus": 200.0e9, "poisson_ratio": 0.30,
     "thermal_expansion": 13.0e-6, "density": 8200.0},
    {"name": "Spacer (titanium alloy)", "thermal_conductivity": 7.0,
     "elastic_modulus": 110.0e9, "poisson_ratio": 0.34,
     "thermal_expansion": 8.6e-6, "density": 4430.0},
    {"name": "Air", "thermal_conductivity": 0.0263,
     "density": 1.18, "dynamic_viscosity": 1.85e-5, "specific_heat": 1006.0}
]

# Figure numbers converted to zero-based Python IDs.
inlet_curves = np.array([53])-1
outlet_curves = np.array([16,21])-1
symmetry_curves = np.array([49,44,39,34,27,22,7,1])-1
rim_curves = np.array([26,33])-1
structural_support_curves = np.array([48])-1  # Drum-shaft attachment

# Boundary support model: "elastic" (distributed springs) or "clamped".
# In elastic mode both spring coefficients are per unit surface area
# (N/m^3), NOT nodal spring constants (N/m).
STRUCTURAL_SUPPORT_MODE = "elastic"

# Illustrative shaft properties and effective deformation length.
# These are an initial estimate; calibrate with a shaft/joint model.
SHAFT_ELASTIC_MODULUS = 200.0e9        # Pa
SHAFT_POISSON_RATIO = 0.30
SHAFT_EFFECTIVE_LENGTH = 0.05         # m
SUPPORT_STIFFNESS_SCALE = 1.0

SHAFT_SHEAR_MODULUS = SHAFT_ELASTIC_MODULUS/(2.0*(1.0+SHAFT_POISSON_RATIO))
SUPPORT_K_R = SUPPORT_STIFFNESS_SCALE*SHAFT_SHEAR_MODULUS/SHAFT_EFFECTIVE_LENGTH
SUPPORT_K_Z = SUPPORT_STIFFNESS_SCALE*SHAFT_ELASTIC_MODULUS/SHAFT_EFFECTIVE_LENGTH

# ============================================================
# DRIVER UTILITIES
# ============================================================

def get_boundary_nodes(mesh_data,curve_ids):
    if hasattr(msh,"get_curve_nodes"):
        return msh.get_curve_nodes(mesh_data,curve_ids)
    # Compatibility with mesh.py versions without the convenience function.
    node_ids = []
    for curve_id in curve_ids:
        for nodes in mesh_data["curve_nodes"][curve_id].values():
            node_ids.extend(nodes)
    return np.unique(np.asarray(node_ids,dtype=int))


def get_prescribed_data(bc_values):
    prescribed_dofs = np.array(sorted(bc_values),dtype=int)
    prescribed_values = jnp.array([bc_values[dof] for dof in prescribed_dofs])
    return prescribed_dofs,prescribed_values


def solve_sparse_linear(element_code,geometry_mesh,fields,dof_data,
                        property_set,nodal_data,quadrature_data,sparse_data,
                        prescribed_values,reference_solution,
                        boundary_contributions=None):
    element_inputs = fe.prepare_element_inputs(
        element_code,geometry_mesh,fields,dof_data,property_set,nodal_data,
        solution=reference_solution,quadrature_data=quadrature_data)
    ke,loads = fe.compute_elements_jit(el.element_library[element_code],element_inputs)

    if boundary_contributions is not None:
        boundary_data,edge_ke,edge_fe = boundary_contributions
        ke,loads = bnd.add_boundary_contributions(
            ke,loads,boundary_data,edge_ke,edge_fe
        )

    values,rhs = fe.assemble_sparse_system(ke,loads,sparse_data,prescribed_values)
    free_solution = fe.solve_sparse_system(values,rhs,sparse_data)
    solution = fe.reconstruct_solution(free_solution,sparse_data,prescribed_values)
    if not np.all(np.isfinite(np.asarray(solution))):
        raise RuntimeError("Non-finite sparse linear solution.")
    residual = fe.compute_sparse_matrix_vector_product(values,free_solution,sparse_data)-rhs
    scale = fe.compute_sparse_matrix_vector_product(
        jnp.abs(values),jnp.abs(free_solution),sparse_data)+jnp.abs(rhs)
    error = jnp.max(jnp.abs(residual)/jnp.maximum(scale,jnp.finfo(scale.dtype).tiny))
    print(f"Linear solve: normalized residual = {float(error):.3e}")
    return solution,ke,loads


def integrate_boundary_flow(mesh_data,curve_ids,u,w,normal,temperature=None):
    # Q9 boundary integration, full 2*pi*r measure. Inlet/outlet are straight.
    coords = np.asarray(mesh_data["glrz"])
    u,w = np.asarray(u),np.asarray(w)
    if temperature is not None:
        temperature = np.asarray(temperature)
    points,weights = np.polynomial.legendre.leggauss(3)
    integral = 0.0
    for curve_id in curve_ids:
        patch_nodes = mesh_data["curve_nodes"][curve_id]
        if len(patch_nodes) != 1:
            raise ValueError("Expected a subdomain exterior curve.")
        nodes = next(iter(patch_nodes.values()))
        if len(nodes) < 3 or len(nodes)%2 != 1:
            raise ValueError("Expected ordered Q9 boundary nodes.")
        for i in range(0,len(nodes)-2,2):
            edge = nodes[i:i+3]
            edge_coords = coords[edge]
            for xi,weight in zip(points,weights):
                n = np.array([0.5*xi*(xi-1),1-xi**2,0.5*xi*(xi+1)])
                dn = np.array([xi-0.5,-2*xi,xi+0.5])
                r = n @ edge_coords[:,0]
                ds = np.linalg.norm(dn @ edge_coords)
                value = normal[0]*(n @ u[edge])+normal[1]*(n @ w[edge])
                if temperature is not None:
                    value = value*(n @ temperature[edge])
                integral += 2*np.pi*r*ds*weight*value
    return integral


def plot_field(mesh_data,values,title,label):
    # Element-local triangulation avoids bridging solid holes in fluid plots.
    coords = mesh_data["glrz"]
    triangles = []
    for element in mesh_data["elem_conn"]:
        if len(element) == 9:
            boundary = [0,4,1,5,2,6,3,7]
            for i in range(8):
                triangles.append([element[8],element[boundary[i]],element[boundary[(i+1)%8]]])
        else:
            triangles.append([element[0],element[1],element[2]])
            triangles.append([element[0],element[2],element[3]])
    tri = mtri.Triangulation(coords[:,0],coords[:,1],np.asarray(triangles))
    fig,ax = plt.subplots(figsize=(12,5))
    image = ax.tripcolor(tri,np.asarray(values),shading="gouraud")
    fig.colorbar(image,ax=ax,label=label)
    ax.set_xlabel("Radial coordinate, r (m)")
    ax.set_ylabel("Axial coordinate, z (m)")
    ax.set_title(title)
    ax.set_aspect("equal",adjustable="box")
    fig.tight_layout()
    return fig,ax


def decode_mesh_data(node,archive):
    """Reconstruct the complete mesh dictionaries from the saved NPZ arrays."""
    kind = node["kind"]

    if kind == "dict":
        data = {}
        for key,item in node["items"]:
            data[decode_mesh_data(key,archive)] = decode_mesh_data(item,archive)
        return data

    if kind in ("list","tuple","set","frozenset"):
        items = []
        for item in node["items"]:
            items.append(decode_mesh_data(item,archive))
        if kind == "tuple":
            return tuple(items)
        if kind == "set":
            return set(items)
        if kind == "frozenset":
            return frozenset(items)
        return items

    if kind == "numpy_array":
        return archive[node["name"]]
    if kind == "numpy_scalar":
        if "dtype" in node:
            return np.dtype(node["dtype"]).type(node["value"])
        return archive[node["name"]][()]
    if kind == "jax_array":
        return jnp.asarray(archive[node["name"]])
    if kind == "scalar":
        return node["value"]

    raise ValueError(f"Unrecognized mesh archive entry: {kind}")


def load_mesh_data(mesh_file=MESH_FILE):
    mesh_file = Path(mesh_file)
    if not mesh_file.is_file():
        raise FileNotFoundError(
            f"Mesh archive not found: {mesh_file}. Run generate_mesh.py first.")

    with np.load(mesh_file,allow_pickle=False) as archive:
        version = int(archive["format_version"].item())
        if version != MESH_FORMAT_VERSION:
            raise ValueError("Incompatible mesh archive. Rerun generate_mesh.py.")
        manifest = json.loads(archive["manifest"].item())
        mesh_data = decode_mesh_data(manifest,archive)

    return mesh_data


def run_structural_analysis(global_mesh,temperature,quadrature_data,omega):

    # ============================================================
    # SOLID SUBDOMAIN EXTRACTION AND TEMPERATURE TRANSFER
    # ============================================================

    # The cached global mesh already stores the property ID and patch ID
    # of every element. Identify the solid patches directly from that data
    # rather than depending on geometry variables in generate_mesh.py.
    global_prop_ids = np.asarray(global_mesh["elem_prop_ids"]).reshape(-1)
    global_patch_ids = np.asarray(global_mesh["elem_patch_ids"]).reshape(-1)
    solid_element_mask = np.isin(global_prop_ids,[0,1])
    solid_patch_ids = np.unique(global_patch_ids[solid_element_mask])

    if solid_patch_ids.size == 0:
        raise ValueError("No solid patches found in the cached global mesh.")

    solid_mesh = msh.extract_subdomain_mesh(global_mesh,solid_patch_ids)
    master_solid_nodes = solid_mesh["subdomain_to_global"]
    solid_temperature = temperature[master_solid_nodes]
    num_solid_nodes = len(solid_mesh["glrz"])

    # The extraction routine retains the original material IDs:
    # 0 = disk, 1 = spacer. The fluid is excluded from elasticity.
    solid_prop_ids = np.asarray(solid_mesh["elem_prop_ids"])
    if not np.all(np.isin(solid_prop_ids,[0,1])):
        raise ValueError("Unexpected material ID in the structural mesh.")

    # ============================================================
    # STRUCTURAL PROPERTIES, DOFS AND BOUNDARY CONDITIONS
    # ============================================================

    structural_element_code = "AXE9"

    structural_fields = {
        "displacement": {"mesh": solid_mesh,"num_components": 2}
    }

    structural_dof_data = fe.generate_dof_mapping(structural_fields)
    displacement_dofs = structural_dof_data["field_dofs"]["displacement"]

    # Separate material properties for disk and spacer.
    # The centrifugal force rho*omega^2*r is computed inside ELAXE.
    structural_properties = {
        "elastic_modulus": jnp.array([card["elastic_modulus"]
                                      for card in property_cards[:2]]),
        "poisson_ratio": jnp.array([card["poisson_ratio"]
                                    for card in property_cards[:2]]),
        "thermal_expansion": jnp.array([card["thermal_expansion"]
                                        for card in property_cards[:2]]),
        "density": jnp.array([card["density"]
                             for card in property_cards[:2]]),
        "angular_velocity": omega
    }

    structural_nodal_data = {
        "temperature_change": solid_temperature-T_REF,
        "body_force": jnp.zeros((num_solid_nodes,2))
    }

    # Apply the selected drum-shaft attachment model on Curve 48.
    # The disk and spacer remain perfectly bonded; other surfaces are
    # traction-free. Do not add a separate point constraint.
    for curve_id in structural_support_curves:
        if curve_id not in solid_mesh["curve_nodes"]:
            raise ValueError(f"Support Curve {curve_id+1} is absent from the solid mesh.")

    support_nodes = np.unique(np.asarray(
        get_boundary_nodes(solid_mesh,structural_support_curves),dtype=int))
    if support_nodes.size == 0:
        raise ValueError("No structural support nodes found on the specified curves.")

    structural_bc = {}
    boundary_contributions = None

    # VTK indicators distinguish an elastic attachment from a fixed BC.
    support_region = np.zeros(num_solid_nodes,dtype=int)
    support_region[support_nodes] = 1
    fixed_support = np.zeros(num_solid_nodes,dtype=int)

    if STRUCTURAL_SUPPORT_MODE == "elastic":

        spring_stiffness = np.array([SUPPORT_K_R,SUPPORT_K_Z],dtype=float)

        if (not np.all(np.isfinite(spring_stiffness)) or
                spring_stiffness[0] < 0.0 or spring_stiffness[1] <= 0.0):
            raise ValueError("Require finite k_r >= 0 and k_z > 0 for the elastic support.")

        # Precompute the owning element and local edge DOF mappings.
        # Geometry-dependent edge matrices are computed with JAX.
        boundary_data = bnd.prepare_boundary_edges(
            solid_mesh,structural_support_curves
        )

        # Use zero reference displacement for the shaft attachment.
        # All structural DOFs remain free; the springs provide restraint.
        edge_ke,edge_fe = bnd.compute_axisymmetric_elastic_support(
            solid_mesh["glrz"],boundary_data,spring_stiffness
        )

        boundary_contributions = (boundary_data,edge_ke,edge_fe)

    elif STRUCTURAL_SUPPORT_MODE == "clamped":

        for node_id in support_nodes:
            structural_bc[displacement_dofs[0,node_id]] = 0.0
            structural_bc[displacement_dofs[1,node_id]] = 0.0

        fixed_support[support_nodes] = 1

    else:

        raise ValueError('STRUCTURAL_SUPPORT_MODE must be "elastic" or "clamped".')

    structural_prescribed_dofs,structural_prescribed_values = (
        get_prescribed_data(structural_bc)
    )

    structural_sparse_data = fe.prepare_sparse_assembly(
        structural_dof_data,structural_prescribed_dofs
    )

    print("\nTHERMOELASTIC ANALYSIS")
    print(f"Solid nodes                  : {num_solid_nodes}")
    print(f"Solid elements               : {len(solid_mesh['elem_conn'])}")
    print(f"Structural DOFs              : {structural_dof_data['num_dofs']}")
    print(f"Free structural DOFs         : {len(structural_sparse_data['free_dofs'])}")
    print(f"Stress-free temperature      : {T_REF:.3f} K")
    print(f"Angular velocity             : {omega:.6e} rad/s")
    print(f"Structural support mode      : {STRUCTURAL_SUPPORT_MODE}")
    print("Support curves               :",structural_support_curves+1)
    print(f"Support nodes                : {len(support_nodes)}")
    print(f"Prescribed structural DOFs   : {len(structural_prescribed_dofs)}")
    if STRUCTURAL_SUPPORT_MODE == "elastic":
        print(f"Radial support stiffness     : {SUPPORT_K_R:.6e} N/m^3")
        print(f"Axial support stiffness      : {SUPPORT_K_Z:.6e} N/m^3")
        print(f"Integrated support edges     : {len(boundary_data['element_ids'])}")

    # ============================================================
    # SPARSE LINEAR THERMOELASTIC SOLUTION
    # ============================================================

    structural_solution,structural_ke,structural_fe = solve_sparse_linear(
        structural_element_code,solid_mesh,structural_fields,
        structural_dof_data,structural_properties,structural_nodal_data,
        quadrature_data,structural_sparse_data,
        structural_prescribed_values,None,
        boundary_contributions=boundary_contributions
    )

    u_r = structural_solution[displacement_dofs[0]]
    u_z = structural_solution[displacement_dofs[1]]
    displacement_magnitude = jnp.sqrt(u_r*u_r+u_z*u_z)

    # Actual spring force on the structure is F_s - K_s*U, not the
    # total assembled residual (which is near zero at the free DOFs).
    # In clamped mode recover the usual essential-BC reactions instead.
    if STRUCTURAL_SUPPORT_MODE == "elastic":

        radial_support_reaction,axial_support_reaction = (
            bnd.compute_elastic_support_reactions(
                structural_solution,displacement_dofs,
                boundary_data,edge_ke,edge_fe
            )
        )

    else:

        structural_element_dofs = jnp.asarray(structural_dof_data["element_dofs"])
        local_displacements = structural_solution[structural_element_dofs]
        local_residual = (jnp.einsum("eij,ej->ei",structural_ke,local_displacements)
                          - structural_fe)
        structural_reactions = jnp.zeros(structural_dof_data["num_dofs"],
                                         dtype=structural_solution.dtype)
        structural_reactions = structural_reactions.at[structural_element_dofs].add(
            local_residual
        )
        radial_support_reaction = 2.0*jnp.pi*jnp.sum(
            structural_reactions[displacement_dofs[0,support_nodes]]
        )
        axial_support_reaction = 2.0*jnp.pi*jnp.sum(
            structural_reactions[displacement_dofs[1,support_nodes]]
        )

    # ============================================================
    # GAUSS-POINT STRESSES AND GLOBAL LEAST-SQUARES RECOVERY
    # ============================================================

    structural_element_inputs = fe.prepare_element_inputs(
        structural_element_code,solid_mesh,structural_fields,
        structural_dof_data,structural_properties,structural_nodal_data,
        quadrature_data=quadrature_data
    )

    gauss_stresses = pst.compute_axisymmetric_gauss_stresses(
        structural_element_inputs,structural_dof_data,structural_solution
    )

    von_mises_gauss = pst.compute_von_mises_stress(gauss_stresses)

    # Independent of coordinates for fixed topology and quadrature.
    recovery_data = pst.prepare_nodal_recovery(solid_mesh,quadrature_data)

    nodal_stresses = pst.recover_nodal_values(gauss_stresses,recovery_data)
    von_mises_nodal = pst.compute_von_mises_stress(nodal_stresses)

    if (not np.all(np.isfinite(np.asarray(gauss_stresses))) or
        not np.all(np.isfinite(np.asarray(nodal_stresses)))):
        raise RuntimeError("Non-finite stresses from thermoelastic analysis.")

    # Gauss-point maxima are reported independently of nodal smoothing.
    element_max_von_mises = jnp.max(von_mises_gauss,axis=1)
    peak_element,peak_gp = np.unravel_index(
        np.argmax(np.asarray(von_mises_gauss)),von_mises_gauss.shape
    )
    peak_shape_functions = quadrature_data["q9_shape_functions"][peak_gp]
    peak_coords = peak_shape_functions @ solid_mesh["glrz"][
        solid_mesh["elem_conn"][peak_element]
    ]

    print("\nTHERMOELASTIC SOLUTION SUMMARY")
    print(f"Solid temperature range      : [{float(jnp.min(solid_temperature)):.4f}, "
          f"{float(jnp.max(solid_temperature)):.4f}] K")
    print(f"Radial displacement range    : [{float(jnp.min(u_r))*1.e3:.6e}, "
          f"{float(jnp.max(u_r))*1.e3:.6e}] mm")
    print(f"Axial displacement range     : [{float(jnp.min(u_z))*1.e3:.6e}, "
          f"{float(jnp.max(u_z))*1.e3:.6e}] mm")
    print(f"Maximum displacement         : {float(jnp.max(displacement_magnitude))*1.e3:.6e} mm")
    print(f"Maximum support displacement  : {float(jnp.max(displacement_magnitude[support_nodes]))*1.e3:.6e} mm")
    print(f"Integrated radial reaction   : {float(radial_support_reaction):.6e} N")
    print(f"Integrated axial reaction    : {float(axial_support_reaction):.6e} N")
    print(f"Maximum von Mises (Gauss)    : {float(jnp.max(von_mises_gauss))*1.e-6:.6e} MPa")
    print(f"Maximum von Mises (nodal)    : {float(jnp.max(von_mises_nodal))*1.e-6:.6e} MPa")
    print(f"Peak Gauss point (r,z)       : {peak_coords} m")
    print(f"Peak stress material         : {property_cards[solid_prop_ids[peak_element]]['name']}")

    # The global nodal projection smooths stresses across the bonded
    # disk-spacer interface. Preserve raw Gauss stresses for optimization.
    return {
        "solid_mesh": solid_mesh,
        "solid_temperature": solid_temperature,
        "structural_solution": structural_solution,
        "u_r": u_r,
        "u_z": u_z,
        "displacement_magnitude": displacement_magnitude,
        "gauss_stresses": gauss_stresses,
        "nodal_stresses": nodal_stresses,
        "von_mises_gauss": von_mises_gauss,
        "von_mises_nodal": von_mises_nodal,
        "element_max_von_mises": element_max_von_mises,
        "structural_dof_data": structural_dof_data,
        "structural_sparse_data": structural_sparse_data,
        "recovery_data": recovery_data,
        "support_mode": STRUCTURAL_SUPPORT_MODE,
        "support_nodes": support_nodes,
        "support_region": support_region,
        "fixed_support": fixed_support,
        "boundary_contributions": boundary_contributions,
        "radial_support_reaction": float(radial_support_reaction),
        "axial_support_reaction": float(axial_support_reaction)
    }


def main():

    # ============================================================
    # LOAD THE PRECOMPUTED MESH
    # ============================================================
    start_time = time.perf_counter()
    mesh_data = load_mesh_data()

    global_mesh = mesh_data["global_mesh"]
    fluid_mesh = mesh_data["fluid_mesh"]
    pressure_mesh = mesh_data["pressure_mesh"]

    print(f"Loaded mesh        : {MESH_FILE}")
    print(f"Global nodes       : {len(global_mesh['glrz'])}")
    print(f"Global elements    : {len(global_mesh['elem_conn'])}")
    print(f"Fluid nodes        : {len(fluid_mesh['glrz'])}")
    print(f"Pressure nodes     : {len(pressure_mesh['glrz'])}")
    print(f"Mesh load time     : {time.perf_counter()-start_time:.3f} s")

    # ============================================================
    # FLUID DOF MAPPING AND BOUNDARY CONDITIONS
    # ============================================================
    # These depend on the analysis and remain in the driver.
    quadrature_data = fe.precompute_quadrature_data()
    fluid_fields = {
        "velocity": {"mesh": fluid_mesh,"num_components": 3},
        "pressure": {"mesh": pressure_mesh,"num_components": 1}
    }
    fluid_dof_data = fe.generate_dof_mapping(fluid_fields)
    velocity_dofs = fluid_dof_data["field_dofs"]["velocity"]
    pressure_dofs = fluid_dof_data["field_dofs"]["pressure"][0]

    rho = property_cards[2]["density"]
    mu_air = property_cards[2]["dynamic_viscosity"]
    cp = property_cards[2]["specific_heat"]
    if NONLIN not in (0,1):
        raise ValueError("NONLIN must be 0 or 1.")
    if (len(RE_ROT_NUMBERS) == 0
        or any(not np.isfinite(re) or re < 0.0 for re in RE_ROT_NUMBERS)
        or any(re_next <= re_prev for re_prev,re_next in
               zip(RE_ROT_NUMBERS,RE_ROT_NUMBERS[1:]))):
        raise ValueError("Provide nonnegative, strictly increasing rotational Reynolds numbers.")
    if not np.isfinite(MASS_FLOW_RATE) or MASS_FLOW_RATE <= 0.0:
        raise ValueError("MASS_FLOW_RATE must be positive and finite.")
    if not np.isfinite(rho) or rho <= 0.0 or not np.isfinite(mu_air) or mu_air <= 0.0:
        raise ValueError("Air density and viscosity must be positive and finite.")

    # Rotational Reynolds number and angular speed (SI units).
    disk_radius = mesh_data["disk_radius"]
    if not np.isfinite(disk_radius) or disk_radius <= 0.0:
        raise ValueError("The outer disk radius must be positive and finite.")
    re_rot_target = float(RE_ROT_NUMBERS[-1])
    omega_target = re_rot_target*mu_air/(rho*disk_radius**2)

    # Prescribe mass flow independently of rotation. Retain the same inlet
    # velocity profile and its area-weighted mean as in the original driver.
    a = mesh_data["inlet_inner_radius"]
    b = mesh_data["inlet_outer_radius"]
    if not 0.0 < a < b <= disk_radius:
        raise ValueError("Invalid annular inlet radii.")
    inlet_area = np.pi*(b**2-a**2)
    hydraulic_diameter = 2.0*(b-a)
    mass_flow_rate = MASS_FLOW_RATE
    u_mean = mass_flow_rate/(rho*inlet_area)

    # Throughflow quantities are diagnostics, not continuation parameters.
    re_inlet = rho*u_mean*hydraulic_diameter/mu_air
    coolant_flow_coefficient = mass_flow_rate/(mu_air*disk_radius)
    print("\nFLUID OPERATING CONDITIONS")
    print(f"Outer disk radius            : {disk_radius:.6e} m")
    print(f"Target rotational Re         : {re_rot_target:g}")
    print(f"Target angular velocity      : {omega_target:.6e} rad/s")
    print(f"Target rotational speed      : {omega_target*60.0/(2.0*np.pi):.6e} rpm")
    print(f"Inlet Reynolds number        : {re_inlet:g}")
    print(f"Coolant flow coefficient Cw  : {coolant_flow_coefficient:.6e} (modeled half)")
    print(f"Mean inlet axial speed       : {u_mean:.6e} m/s")
    print(f"Prescribed coolant mass flow : {mass_flow_rate:.6e} kg/s (modeled half)")
    print(f"Dynamic viscosity            : {mu_air:.6e} Pa.s")

    # All exposed fluid curves except inlet, outlet and symmetry are walls.
    fluid_boundary_curves = np.array([curve_id for curve_id,patch_nodes
        in fluid_mesh["curve_nodes"].items() if len(patch_nodes)==1],dtype=int)
    open_curves = np.concatenate([inlet_curves,outlet_curves,symmetry_curves])
    if not np.all(np.isin(open_curves,fluid_boundary_curves)):
        raise ValueError("A specified fluid boundary is not on the subdomain boundary.")
    wall_curves = np.setdiff1d(fluid_boundary_curves,open_curves)
    print("No-slip wall curves (figure IDs):",wall_curves+1)
    inlet_nodes = get_boundary_nodes(fluid_mesh,inlet_curves)
    wall_nodes = get_boundary_nodes(fluid_mesh,wall_curves)
    symmetry_nodes = get_boundary_nodes(fluid_mesh,symmetry_curves)
    outlet_nodes = get_boundary_nodes(fluid_mesh,outlet_curves)

    # Co-rotating coolant, with a parabolic axial profile that vanishes at both
    # wall corners. Its annular area-weighted mean is Umean.
    fluid_bc = {}
    for node_id in inlet_nodes:
        r = fluid_mesh["glrz"][node_id,0]
        s = np.clip((r-a)/(b-a),0.0,1.0)
        fluid_bc[velocity_dofs[0,node_id]] = 0.0
        fluid_bc[velocity_dofs[1,node_id]] = 0.0
        fluid_bc[velocity_dofs[2,node_id]] = -6.0*u_mean*s*(1.0-s)

    # Symmetry: w=0 and natural zero tangential traction.
    for node_id in symmetry_nodes:
        fluid_bc[velocity_dofs[2,node_id]] = 0.0

    # No slip in the rotating frame. Wall conditions take precedence at corners.
    for node_id in wall_nodes:
        for component in range(3):
            fluid_bc[velocity_dofs[component,node_id]] = 0.0

    # Outlet: zero total traction (gauge reference); do not pin pressure as well.
    fluid_prescribed_dofs,fluid_prescribed_values = get_prescribed_data(fluid_bc)
    fluid_sparse_data = fe.prepare_sparse_assembly(fluid_dof_data,fluid_prescribed_dofs)
    print(f"Fluid DOFs: {fluid_dof_data['num_dofs']}, free: {len(fluid_sparse_data['free_dofs'])}")

    # ============================================================
    # SPARSE AXISYMMETRIC CFD SOLUTION
    # ============================================================
    fluid_element_code = "AXTH21"
    fluid_properties = {"density": rho,"dynamic_viscosity": mu_air,
                        "angular_velocity": omega_target}
    fluid_nodal_data = {}
    zero_reference = jnp.zeros(fluid_dof_data["num_dofs"])

    # Zero reference velocity suppresses ALL momentum convection contributions.
    # Inlet velocity is imposed separately during sparse assembly.
    if NONLIN == 0:
        fluid_solution,_,_ = solve_sparse_linear(
            fluid_element_code,fluid_mesh,fluid_fields,fluid_dof_data,
            fluid_properties,fluid_nodal_data,quadrature_data,fluid_sparse_data,
            fluid_prescribed_values,zero_reference)
    else:
        # Linear starting solution at the first rotational Reynolds number.
        omega_start = RE_ROT_NUMBERS[0]*mu_air/(rho*disk_radius**2)
        fluid_properties["angular_velocity"] = omega_start
        fluid_solution,_,_ = solve_sparse_linear(
            fluid_element_code,fluid_mesh,fluid_fields,fluid_dof_data,
            fluid_properties,fluid_nodal_data,quadrature_data,fluid_sparse_data,
            fluid_prescribed_values,zero_reference)

        if USE_NEWTON == 1:
            fluid_element_function = el.ELAXTH21_NEWTON
        else:
            fluid_element_function = el.ELAXTH21
        # Increase rotation at fixed physical viscosity and coolant mass flow.
        # The previous stage solution initializes the next nonlinear solve.
        for re_rot in RE_ROT_NUMBERS:
            omega_stage = re_rot*mu_air/(rho*disk_radius**2)
            fluid_properties["angular_velocity"] = omega_stage
            field_scales = {
                "velocity": max(u_mean,1.0e-8),
                "pressure": max(rho*u_mean**2,mu_air*u_mean/hydraulic_diameter,
                                rho*omega_stage**2*disk_radius**2,1.0e-8)
            }
            print(f"\nNONLINEAR CFD: Re_theta = {re_rot:g}, omega = {omega_stage:.6e} rad/s")
            fluid_solution,convergence_data = fe.solve_nonlinear_sparse_system(
                fluid_element_code, fluid_element_function,
                fluid_mesh,fluid_fields,fluid_dof_data,fluid_properties,
                fluid_nodal_data,quadrature_data,fluid_sparse_data,
                fluid_prescribed_values,fluid_solution,field_scales,
                max_iterations=MAX_ITERATIONS,tolerance=TOLERANCE,
                relaxation_factor=RELAXATION_FACTOR)

    u = fluid_solution[velocity_dofs[0]]
    v = fluid_solution[velocity_dofs[1]]
    w = fluid_solution[velocity_dofs[2]]
    pressure = fluid_solution[pressure_dofs]
    mdot_in = -rho*integrate_boundary_flow(fluid_mesh,inlet_curves,u,w,[0.0,1.0])
    mdot_out = rho*integrate_boundary_flow(fluid_mesh,outlet_curves,u,w,[1.0,0.0])
    print("\nFLUID SOLUTION SUMMARY")
    print(f"Rotational Reynolds number  : {rho*fluid_properties['angular_velocity']*disk_radius**2/mu_air:g}")
    print(f"Angular velocity            : {fluid_properties['angular_velocity']:.6e} rad/s")
    print(f"Inlet Reynolds number       : {re_inlet:g}")
    print(f"Coolant flow coefficient Cw : {coolant_flow_coefficient:.6e} (modeled half)")
    print(f"Inlet mass flow             : {mdot_in:.8e} kg/s")
    print(f"Outlet net mass flow        : {mdot_out:.8e} kg/s")
    print(f"Relative mass imbalance     : {abs(mdot_out-mdot_in)/mdot_in:.6e}")
    print(f"Maximum relative speed      : {float(jnp.max(jnp.sqrt(u*u+v*v+w*w))):.6e} m/s")
    print(f"Gauge pressure range         : [{float(jnp.min(pressure)):.6e}, {float(jnp.max(pressure)):.6e}] Pa")
    if float(jnp.min(u[outlet_nodes])) < -1.0e-6*u_mean:
        print("WARNING: local outlet backflow; inspect before interpreting results.")

    # ============================================================
    # GLOBAL AXISYMMETRIC CONJUGATE HEAT TRANSFER
    # ============================================================
    num_thermal_nodes = len(global_mesh["glrz"])
    thermal_fields = {"temperature": {"mesh": global_mesh,"num_components": 1}}
    thermal_dof_data = fe.generate_dof_mapping(thermal_fields)
    temperature_dofs = thermal_dof_data["field_dofs"]["temperature"][0]
    thermal_properties = {"diffusion_coefficient": jnp.array([
        card["thermal_conductivity"] for card in property_cards])}

    # Transfer radial and axial velocity to the master mesh. No interpolation.
    # With no slip at the interfaces, all solid element advection remains zero.
    advection = jnp.zeros((num_thermal_nodes,2))
    master_fluid_nodes = fluid_mesh["subdomain_to_global"]
    advection = advection.at[master_fluid_nodes,0].set(rho*cp*u)
    advection = advection.at[master_fluid_nodes,1].set(rho*cp*w)
    solid_elements = global_mesh["elem_conn"][global_mesh["elem_prop_ids"] != 2]
    if np.any(np.asarray(advection)[solid_elements] != 0.0):
        raise ValueError("Nonzero advection in a solid element; check interface BCs.")
    thermal_nodal_data = {"advection": advection,"source": jnp.zeros(num_thermal_nodes)}

    # Prescribed inlet and rim temperatures; zero conductive flux elsewhere.
    thermal_inlet_nodes = get_boundary_nodes(global_mesh,inlet_curves)
    thermal_rim_nodes = get_boundary_nodes(global_mesh,rim_curves)
    if np.intersect1d(thermal_inlet_nodes,thermal_rim_nodes).size:
        raise ValueError("Conflicting thermal boundary conditions.")
    thermal_bc = {}
    for node_id in thermal_inlet_nodes:
        thermal_bc[temperature_dofs[node_id]] = TIN
    for node_id in thermal_rim_nodes:
        thermal_bc[temperature_dofs[node_id]] = TRIM
    thermal_prescribed_dofs,thermal_prescribed_values = get_prescribed_data(thermal_bc)
    thermal_sparse_data = fe.prepare_sparse_assembly(thermal_dof_data,thermal_prescribed_dofs)
    print(f"\nThermal DOFs: {thermal_dof_data['num_dofs']}, free: {len(thermal_sparse_data['free_dofs'])}")

    thermal_solution,thermal_ke,thermal_fe = solve_sparse_linear(
        "AXAD9",global_mesh,thermal_fields,thermal_dof_data,thermal_properties,
        thermal_nodal_data,quadrature_data,thermal_sparse_data,
        thermal_prescribed_values,None)
    temperature = thermal_solution[temperature_dofs]

    # Recover heat supplied at temperature-prescribed nodes from reactions.
    # Element routines omit 2*pi, so multiply the reactions by 2*pi for watts.
    thermal_element_dofs = jnp.asarray(thermal_dof_data["element_dofs"])
    local_temperature = thermal_solution[thermal_element_dofs]
    local_residual = jnp.einsum("eij,ej->ei",thermal_ke,local_temperature)-thermal_fe
    thermal_reactions = jnp.zeros(thermal_dof_data["num_dofs"])
    thermal_reactions = thermal_reactions.at[thermal_element_dofs].add(local_residual)
    heat_rim = 2*np.pi*float(jnp.sum(thermal_reactions[temperature_dofs[thermal_rim_nodes]]))
    heat_inlet = 2*np.pi*float(jnp.sum(thermal_reactions[temperature_dofs[thermal_inlet_nodes]]))
    fluid_temperature = temperature[master_fluid_nodes]
    heat_advected_out = rho*cp*integrate_boundary_flow(
        fluid_mesh,outlet_curves,u,w,[1.0,0.0],fluid_temperature-TIN)
    heat_advected_in = rho*cp*integrate_boundary_flow(
        fluid_mesh,inlet_curves,u,w,[0.0,1.0],fluid_temperature-TIN)
    heat_advected_net = heat_advected_out+heat_advected_in
    heat_balance_error = abs(heat_rim+heat_inlet-heat_advected_net)/max(abs(heat_rim),1.0e-12)
    print("\nCHT SOLUTION SUMMARY")
    print(f"Temperature range            : [{float(jnp.min(temperature)):.4f}, {float(jnp.max(temperature)):.4f}] K")
    print(f"Heat input at rim            : {heat_rim:.6e} W")
    print(f"Conductive heat input inlet  : {heat_inlet:.6e} W (negative = loss)")
    print(f"Net advected heat            : {heat_advected_net:.6e} W")
    print(f"Relative heat balance error  : {heat_balance_error:.6e}")
    if mdot_out > 0:
        print(f"Bulk outlet temperature      : {TIN+heat_advected_out/(mdot_out*cp):.4f} K")
    if float(jnp.min(temperature)) < min(TIN,TRIM)-0.01 or float(jnp.max(temperature)) > max(TIN,TRIM)+0.01:
        print("WARNING: temperature overshoot/undershoot; check refinement and Galerkin stability.")

    # ============================================================
    # SOLID THERMOELASTIC ANALYSIS
    # ============================================================
    structural_results = run_structural_analysis(
        global_mesh,temperature,quadrature_data,
        fluid_properties["angular_velocity"]
    )
    solid_mesh = structural_results["solid_mesh"]
    nodal_stresses = structural_results["nodal_stresses"]

    # ============================================================
    # POST-PROCESSING
    # ============================================================
    if SHOW_PLOTS:
        msh.plot_mesh(global_mesh,show_node_labels=False,show_elem_labels=False)
        plot_field(fluid_mesh,jnp.sqrt(u*u+w*w),"Meridional velocity magnitude","m/s")
        plot_field(fluid_mesh,v,"Relative swirl velocity","m/s")
        plot_field(pressure_mesh,pressure,"Gauge pressure","Pa")
        plot_field(global_mesh,temperature,"Conjugate heat transfer: temperature","K")
        plot_field(solid_mesh,structural_results["displacement_magnitude"]*1.e3,
                   "Thermoelastic displacement magnitude","mm")
        plot_field(solid_mesh,structural_results["von_mises_nodal"]*1.e-6,
                   "Recovered von Mises stress","MPa")
        plt.show()

    # ============================================================
    # EXPORT RESULTS TO VTK
    # ============================================================

    RESULTS_DIR.mkdir(exist_ok=True)

    # Meridional velocity vector for streamline visualization
    velocity_meridional = jnp.stack(
        [u, w, jnp.zeros_like(u)], axis=1
    )

    # Export fluid results
    pst.write_vtk(
        str(RESULTS_DIR / "TWD_Fluid.vtk"),
        fluid_mesh,
        point_data={
            "radial_velocity": u,
            "swirl_velocity": v,
            "axial_velocity": w,
            "velocity_meridional": velocity_meridional,
            "meridional_speed": jnp.sqrt(u * u + w * w),
            "relative_speed": jnp.sqrt(u * u + v * v + w * w),
            "temperature": temperature[master_fluid_nodes]
        }
    )

    # Export pressure results
    pst.write_vtk(
        str(RESULTS_DIR / "TWD_Pressure.vtk"),
        pressure_mesh,
        point_data={
            "pressure": pressure
        }
    )

    # Export global thermal results
    pst.write_vtk(
        str(RESULTS_DIR / "TWD_Temperature.vtk"),
        global_mesh,
        point_data={
            "temperature": temperature
        }
    )

    # Export the structural results on the solid-only mesh.
    # Stress values are in Pa; displacements are in m.
    displacement_vector = jnp.stack([
        structural_results["u_r"],structural_results["u_z"],
        jnp.zeros_like(structural_results["u_r"])
    ],axis=1)

    # Separate elastic and clamped files facilitate BC sensitivity studies.
    structural_vtk_name = (
        "TWD_Stress_Elastic.vtk" if STRUCTURAL_SUPPORT_MODE == "elastic"
        else "TWD_Stress_Clamped.vtk"
    )

    pst.write_vtk(
        str(RESULTS_DIR / structural_vtk_name),
        solid_mesh,
        point_data={
            "temperature": structural_results["solid_temperature"],
            "support_region": structural_results["support_region"],
            "fixed_support": structural_results["fixed_support"],
            "radial_displacement": structural_results["u_r"],
            "axial_displacement": structural_results["u_z"],
            "displacement": displacement_vector,
            "displacement_magnitude": structural_results["displacement_magnitude"],
            "stress_rr": nodal_stresses[:,0],
            "stress_zz": nodal_stresses[:,1],
            "stress_tt": nodal_stresses[:,2],
            "stress_rz": nodal_stresses[:,3],
            "von_mises": structural_results["von_mises_nodal"]
        },
        cell_data={
            "max_gauss_von_mises": structural_results["element_max_von_mises"]
        },
        linearize=True
    )

    return {"global_mesh": global_mesh,"fluid_mesh": fluid_mesh,
            "pressure_mesh": pressure_mesh,"fluid_solution": fluid_solution,
            "u": u,"v": v,"w": w,"pressure": pressure,"temperature": temperature,
            "mdot_in": mdot_in,"mdot_out": mdot_out,"heat_balance_error": heat_balance_error,
            "rotational_reynolds_number": re_rot_target,
            "angular_velocity": float(fluid_properties["angular_velocity"]),
            "inlet_reynolds_number": re_inlet,
            "coolant_flow_coefficient": coolant_flow_coefficient,
            "prescribed_mass_flow_rate": mass_flow_rate,
            "structural_results": structural_results}


if __name__ == "__main__":
    results = main()
