"""DiAnOpt finite element engine.

Contents
--------
1. Element input requirements and registry
2. Degree-of-freedom management
3. Element input preparation and vectorized element computation
4. Reconstruction of the global solution vector
5. Quadrature and shape function data
6. Reduced system assembly (free-free entries in CSC slots)
7. Linear solve with a discrete-adjoint VJP, and nonlinear iterations

Enable JAX float64 in the main driver before creating numerical arrays.

Linear solver backend
---------------------
All backends share the same reduced-system assembly; only the linear
solve differs:

    "pardiso" : Intel MKL PARDISO via pypardiso (default, multithreaded)
    "superlu" : SciPy SuperLU (splu), requires only SciPy
    "dense"   : jnp.linalg.solve on the densified reduced matrix, for
                small verification problems only

Select the backend with set_linear_solver(name). If PARDISO is requested
but pypardiso cannot be imported, the solver falls back to SuperLU and
issues a RuntimeWarning. The dense backend raises an error for systems
larger than DENSE_MAX_FREE_DOFS free DOFs.
"""

import warnings
from threading import Lock

import numpy as np
import jax
import jax.numpy as jnp
from scipy.sparse import csc_matrix, csr_matrix
from scipy.sparse.linalg import splu

# ==========================================================
# Element Input Requirements
# ==========================================================

elasticity_inputs = {
    "properties": (
        "elastic_modulus",
        "poisson_ratio",
        "thermal_expansion"
    ),
    "nodal_data": {
        "temperature_change": (),
        "body_force": (2,)
    },
    "solution_fields": {}
}


axisymmetric_elasticity_inputs = {
    **elasticity_inputs,
    "properties": elasticity_inputs["properties"] + (
        "density",
        "angular_velocity"
    )
}


advection_diffusion_inputs = {
    "properties": (
        "diffusion_coefficient",
    ),
    "nodal_data": {
        "advection": (2,),
        "source": ()
    },
    "solution_fields": {}
}


taylor_hood_inputs = {
    "properties": (
        "density",
        "dynamic_viscosity"
    ),
    "nodal_data": {},
    "solution_fields": {
        "velocity": (2, 9),
        "pressure": (1, 4)
    }
}

axisymmetric_taylor_hood_inputs = {
    "properties": (
        "density",
        "dynamic_viscosity",
        "angular_velocity"
    ),
    "nodal_data": {},
    "solution_fields": {
        "velocity": (3, 9),
        "pressure": (1, 4)
    }
}


# ==========================================================
# Element Input Registry
# ==========================================================
#
# Element code : (number of geometry nodes, input requirements)

element_input_registry = {
    "CPS4"   : (4, elasticity_inputs),
    "CPS9"   : (9, elasticity_inputs),
    "CPE4"   : (4, elasticity_inputs),
    "CPE9"   : (9, elasticity_inputs),
    "CAD4"   : (4, advection_diffusion_inputs),
    "CAD9"   : (9, advection_diffusion_inputs),
    "AXE4"   : (4, axisymmetric_elasticity_inputs),
    "AXE9"   : (9, axisymmetric_elasticity_inputs),
    "AXAD4"  : (4, advection_diffusion_inputs),
    "AXAD9"  : (9, advection_diffusion_inputs),
    "CTH21"  : (9, taylor_hood_inputs),
    "AXTH21" : (9, axisymmetric_taylor_hood_inputs)
}


# ==========================================================
# Degree-of-Freedom Management
# ==========================================================

def generate_dof_mapping(fields):

    field_dofs = {}
    element_dof_blocks = []
    num_dofs = 0
    num_elements = None

    for field_name, field_data in fields.items():

        # Extract field information
        mesh = field_data["mesh"]
        num_components = field_data["num_components"]

        elem_conn = np.asarray(mesh["elem_conn"])
        num_nodes = len(mesh["glrz"])

        # Check consistency of field meshes
        if num_elements is None:
            num_elements = elem_conn.shape[0]

        elif elem_conn.shape[0] != num_elements:
            raise ValueError("Field meshes must have the same number of elements.")

        # Generate global DOF numbering for the field
        dofs = num_dofs + np.arange(num_components * num_nodes).reshape(num_components, num_nodes)

        field_dofs[field_name] = dofs

        # Generate element-level DOF connectivity
        elem_dofs = dofs[:, elem_conn].transpose(1, 0, 2)

        elem_dofs = elem_dofs.reshape(num_elements,num_components * elem_conn.shape[1])

        element_dof_blocks.append(elem_dofs)

        # Update global DOF count
        num_dofs += num_components * num_nodes

    # Combine DOF connectivity of all fields
    element_dofs = np.concatenate(element_dof_blocks, axis=1)

    return {"num_dofs": num_dofs, "field_dofs": field_dofs, "element_dofs": element_dofs}

# =============================================================================
# NOTES ON DEGREE-OF-FREEDOM MANAGEMENT
# =============================================================================
#
# 1. PURPOSE
# ----------
# The generate_dof_mapping() function generates the global degree-of-freedom
# numbering and the corresponding element-level local-to-global DOF mapping.
#
# The function is independent of the element formulation and the underlying
# physics. It requires only the following information for each solution field:
#
#     a) The mesh associated with the field.
#     b) The number of independent components of the field at each node.
#
# A field may represent displacement, temperature, velocity, pressure, or
# any other primary solution variable.
#
#
# 2. USAGE FOR DIFFERENT ELEMENT FORMULATIONS
# -------------------------------------------
#
# Case 1: Elasticity
# ------------------
# Applicable elements: CPS4, CPS9, CPE4, CPE9, AXE4 and AXE9.
#
# The displacement field has two components at each node.
#
# fields = {
#     "displacement": {
#         "mesh": mesh,
#         "num_components": 2
#     }
# }
#
# dof_data = generate_dof_mapping(fields)
#
#
# Case 2: Advection-Diffusion
# ---------------------------
# Applicable elements: CAD4, CAD9, AXAD4 and AXAD9.
#
# The scalar field has one component at each node. This field may represent
# temperature, concentration, or any other scalar transported quantity.
#
# fields = {
#     "scalar": {
#         "mesh": mesh,
#         "num_components": 1
#     }
# }
#
# dof_data = generate_dof_mapping(fields)
#
#
# Case 3: Taylor-Hood Elements
# ----------------------------
# Applicable elements: CTH21 and AXTH21.
#
# The velocity field has two components at each Q9 node, whereas the
# pressure field has one component at each Q4 node.
#
# The pressure mesh is extracted from the velocity/geometry mesh rather
# than being generated independently.
#
# pressure_mesh = extract_pressure_mesh(velocity_mesh)
#
# fields = {
#     "velocity": {
#         "mesh": velocity_mesh,
#         "num_components": 2
#     },
#     "pressure": {
#         "mesh": pressure_mesh,
#         "num_components": 1
#     }
# }
#
# dof_data = generate_dof_mapping(fields)
#
# Note that not a single line of the DOF generation function changes
# depending on the element formulation. There are no element-specific
# if-else statements in the function.
#
#
# 3. DOF ORDERING CONVENTION
# -------------------------
# Component-wise DOF ordering is adopted at both the global and element
# levels, as opposed to node-wise (interleaved) DOF ordering.
#
# For a two-component field with n nodes:
#
#     Component-wise ordering (adopted):
#     [u0, u1, ..., un-1, v0, v1, ..., vn-1]
#
#     Node-wise ordering (not adopted):
#     [u0, v0, u1, v1, ..., un-1, vn-1]
#
# For Taylor-Hood elements, the ordering at the global level is:
#
#     [all u-velocity DOFs, all v-velocity DOFs, all pressure DOFs]
#
# The corresponding ordering at the element level is:
#
#     [u0, ..., u8, v0, ..., v8, p0, ..., p3]
#
# The order in which fields are inserted into the input dictionary
# determines the order in which their DOFs are numbered and concatenated.
#
# IMPORTANT:
# The ordering adopted within the element computation functions in
# elibrary.py MUST be consistent with the ordering adopted here.
#
#
# 4. UNDERSTANDING THE RETURNED DICTIONARY
# ----------------------------------------
#
# The function returns a dictionary containing the following information:
#
# Key             Description
# --------------  -----------------------------------------------------------
# num_dofs        Total number of global degrees of freedom.
#
# field_dofs      Dictionary containing the global DOF indices associated
#                 with each solution field and its individual components.
#
# element_dofs    Element-level local-to-global DOF connectivity array.
#
#
# 4.1. num_dofs
# -------------
# This quantity represents the total number of unknowns prior to the
# imposition of essential boundary conditions or other constraints.
#
# For elasticity:
#     num_dofs = 2 * num_nodes
#
# For advection-diffusion:
#     num_dofs = num_nodes
#
# For Taylor-Hood elements:
#     num_dofs = 2 * num_velocity_nodes + num_pressure_nodes
#
# This quantity is useful during the initialization of global arrays.
#
#
# 4.2. field_dofs
# ---------------
# For each field, the corresponding DOF array has the dimensions:
#
#     (num_components, num_nodes)
#
# For example, for a Taylor-Hood formulation:
#
# u_dofs = dof_data["field_dofs"]["velocity"][0]
# v_dofs = dof_data["field_dofs"]["velocity"][1]
# p_dofs = dof_data["field_dofs"]["pressure"][0]
#
# The global DOF associated with the second velocity component at
# global velocity node 5 can be obtained as:
#
# dof = dof_data["field_dofs"]["velocity"][1, 5]
#
# This dictionary is particularly useful for:
#
#     a) Imposing essential and natural boundary conditions.
#     b) Extracting individual fields from the global solution vector.
#     c) Extracting element-level solution quantities.
#     d) Updating solution fields during nonlinear iterations.
#     e) Post-processing and visualization.
#
# For example, given a global solution vector:
#
# u = solution[dof_data["field_dofs"]["velocity"][0]]
# v = solution[dof_data["field_dofs"]["velocity"][1]]
# p = solution[dof_data["field_dofs"]["pressure"][0]]
#
#
# 4.3. element_dofs
# -----------------
# This is a two-dimensional array having the dimensions:
#
#     (num_elements, num_element_dofs)
#
# Each row contains the global DOF indices corresponding to the local
# DOFs of a particular element.
#
# The DOF connectivity of element e can be extracted as:
#
# elem_dofs = dof_data["element_dofs"][e]
#
# The number of DOFs per element for the currently supported elements is:
#
# Element Codes       Element DOFs    Element Matrix Dimensions
# ------------------  --------------  -------------------------
# CPS4, CPE4, AXE4          8                  8 x 8
# CPS9, CPE9, AXE9         18                 18 x 18
# CAD4, AXAD4               4                  4 x 4
# CAD9, AXAD9               9                  9 x 9
# CTH21, AXTH21            22                 22 x 22
#
# The element_dofs array provides all the connectivity information
# required for the assembly of element matrices and vectors into their
# global counterparts.
#
# Consequently, the global assembler does not need to know the element
# type, the governing equations, the number of nodes, or the nature of
# the solution fields.
#
#
# 5. MIXED INTERPOLATION
# ----------------------
# One of the important features of this implementation is that different
# solution fields need not share the same mesh or interpolation order.
#
# For example, in a Taylor-Hood element:
#
#     Geometry interpolation : Q9 (biquadratic)
#     Velocity interpolation : Q9 (biquadratic)
#     Pressure interpolation : Q4 (bilinear)
#
# The velocity and pressure fields have their own nodal connectivity
# and independent global DOF numbering within the global system.
#
# The function simply generates the DOF connectivity of each field
# independently and subsequently concatenates the resulting arrays.
#
# This eliminates the need for a separate DOF management function for
# mixed finite element formulations.
#
#
# 6. ASSUMPTIONS AND IMPLEMENTATION CONSIDERATIONS
# ------------------------------------------------
# a) All participating field meshes must have the same number of elements.
#
# b) Corresponding rows of the element connectivity arrays of different
#    field meshes must represent the same physical element.
#
# c) Each field must have a consistent local node ordering in accordance
#    with its corresponding shape functions.
#
# d) Node numbering and DOF numbering follow zero-based Python indexing.
#
# e) Node indices must be contiguous within each field mesh and must
#    correspond to valid entries in the associated nodal coordinate array.
#
# f) The function assumes a constant number of components per node for
#    each field and a constant number of element nodes within each field.
#
# g) NumPy is used instead of JAX because DOF numbering is a topological
#    operation that does not require automatic differentiation.
#
# h) The DOF mapping need not be recomputed when nodal coordinates,
#    material properties, or solution quantities change, provided the
#    mesh topology and field definitions remain unchanged.
#
# i) The DOF mapping should preferably be generated once and reused
#    throughout the assembly and solution procedures, including nonlinear
#    iterations and design optimization iterations with fixed topology.
#
#
# 7. EXTENSIBILITY
# ----------------
# The function is not restricted to the currently supported elements.
# Additional solution fields can be introduced by simply adding new
# entries to the fields dictionary.
#
# This provides a foundation for the future implementation of coupled
# and multiphysics finite element formulations.
#
# However, formulations involving fields defined over different physical
# subdomains (e.g., conjugate heat transfer) will require additional
# bookkeeping or element grouping to establish the appropriate
# correspondence between field meshes and physical elements.
#
# The underlying philosophy is to isolate all DOF-related bookkeeping
# from the element computation and global assembly procedures.
#
# =============================================================================

# ==========================================================
# Element Function Input Management
# ==========================================================

def prepare_element_inputs(element_code, geometry_mesh, fields,
                           dof_data, property_set, nodal_data,
                           solution=None, quadrature_data=None):

    # Retrieve element input requirements
    num_element_nodes, requirements = (element_input_registry[element_code])

    # Extract global mesh information
    coords = jnp.asarray(geometry_mesh["glrz"])
    elem_conn = jnp.asarray(geometry_mesh["elem_conn"])
    elem_prop_ids = jnp.asarray(geometry_mesh["elem_prop_ids"]).reshape(-1)

    num_elements = elem_conn.shape[0]
    num_nodes = coords.shape[0]

    # Check geometry connectivity
    if elem_conn.shape != (num_elements, num_element_nodes):
        raise ValueError("Geometry connectivity does not match element code.")

    if elem_prop_ids.shape != (num_elements,):
        raise ValueError("One property ID is required per element.")

    # Initialize element input dictionary
    element_inputs = {}


    # 1. Geometric data
    # =================

    element_inputs["coords"] = coords[elem_conn]

    # 2. Material and physical properties
    # ===================================

    for name in requirements["properties"]:
        values = jnp.asarray(property_set[name])
        # Property common to all elements
        if values.ndim == 0:
            element_inputs[name] = jnp.broadcast_to(values, (num_elements,))

        # Property varying with element property ID
        elif values.ndim == 1:
            element_inputs[name] = values[elem_prop_ids]
        else:
            raise ValueError(f"Invalid property array for {name}.")


    # 3. Prescribed nodal data
    # ========================

    for name, value_shape in requirements["nodal_data"].items():
        values = jnp.asarray(nodal_data[name])
        if values.shape != (num_nodes,) + value_shape:
            raise ValueError(f"Invalid nodal data shape for {name}.")

        element_inputs[name] = values[elem_conn]

    # 4. Current solution data
    # ========================

    if requirements["solution_fields"]:
        if solution is None:
            raise ValueError("Current solution vector is required.")

        solution = jnp.asarray(solution)

        if solution.shape != (dof_data["num_dofs"],):
            raise ValueError("Invalid global solution vector shape.")

    for name, (num_components, num_field_nodes) in (requirements["solution_fields"].items()):

        # Extract connectivity of the particular field
        field_conn = jnp.asarray(fields[name]["mesh"]["elem_conn"])

        field_dofs = jnp.asarray(dof_data["field_dofs"][name])

        # Check consistency
        if field_conn.shape != (num_elements, num_field_nodes):
            raise ValueError(f"Invalid field connectivity for {name}.")

        if field_dofs.shape[0] != num_components:
            raise ValueError(f"Invalid number of components for {name}.")

        # Extract element-level DOF connectivity
        local_dofs = field_dofs[:, field_conn].transpose(1, 2, 0)

        # Extract element-level solution quantities
        values = solution[local_dofs]

        # Remove redundant component axis for scalar fields
        element_inputs[name] = (values[..., 0] if num_components == 1 else values)


    # 5. Shared numerical data
    # ========================

    if quadrature_data is not None:
        element_inputs["quadrature"] = jax.tree_util.tree_map(
            lambda values: jnp.broadcast_to(
                jnp.asarray(values),
                (num_elements,) + jnp.shape(values)
            ),
            quadrature_data
        )

    return element_inputs


# ==========================================================
# Vectorized Element Computation
# ==========================================================

def compute_elements(element_function, element_inputs):

    # Vectorize the element computation function
    vectorized_function = jax.vmap(element_function, in_axes=0)

    # Compute element matrices and vectors
    ke, fe = vectorized_function(element_inputs)

    return ke, fe


# Shared jitted version; the element function is a static argument
compute_elements_jit = jax.jit(compute_elements, static_argnums=0)

# ==========================================================
# Reconstruction of Global Solution Vector
# ==========================================================

def reconstruct_solution(free_solution, dof_partition, prescribed_values):

    # Extract free and prescribed DOFs
    free_dofs = jnp.asarray(dof_partition["free_dofs"])
    prescribed_dofs = jnp.asarray(dof_partition["prescribed_dofs"])

    free_solution = jnp.asarray(free_solution)
    prescribed_values = jnp.asarray(prescribed_values)

    # Check consistency of input arrays
    if free_solution.shape != free_dofs.shape:
        raise ValueError("Invalid shape of free solution.")

    if prescribed_values.shape != prescribed_dofs.shape:
        raise ValueError("Invalid shape of prescribed values.")

    # Determine the total number of global DOFs
    num_dofs = len(free_dofs) + len(prescribed_dofs)

    # Initialize the global solution vector
    solution_dtype = jnp.result_type(free_solution, prescribed_values)
    solution = jnp.zeros(num_dofs, dtype=solution_dtype)

    # Insert computed solution values
    solution = solution.at[free_dofs].set(free_solution)

    # Insert prescribed solution values
    solution = solution.at[prescribed_dofs].set(prescribed_values)

    return solution


# ==========================================================
# Precomputation of Quadrature and Shape Function Data
# ==========================================================

def precompute_quadrature_data():

    # Number of Gauss points per natural coordinate direction
    num_gauss_points = 3
    num_integration_points = num_gauss_points**2

    # Obtain one-dimensional Gauss points and weights
    points_1d, weights_1d = np.polynomial.legendre.leggauss(num_gauss_points)

    # Initialize quadrature arrays
    gauss_points = np.zeros((num_integration_points, 2))
    gauss_weights = np.zeros(num_integration_points)

    # Initialize Q4 shape function arrays
    q4_shape_functions = np.zeros((num_integration_points, 4))
    q4_shape_derivatives = np.zeros((num_integration_points, 4, 2))

    # Initialize Q9 shape function arrays
    q9_shape_functions = np.zeros((num_integration_points, 9))
    q9_shape_derivatives = np.zeros((num_integration_points, 9, 2))

    # Mapping of Q9 local nodes to one-dimensional shape functions
    q9_node_indices = np.array([
        [0, 0],    # Node 0: Bottom-left
        [2, 0],    # Node 1: Bottom-right
        [2, 2],    # Node 2: Top-right
        [0, 2],    # Node 3: Top-left
        [1, 0],    # Node 4: Bottom-middle
        [2, 1],    # Node 5: Right-middle
        [1, 2],    # Node 6: Top-middle
        [0, 1],    # Node 7: Left-middle
        [1, 1]     # Node 8: Center
    ])

    # Initialize integration point counter
    gp = 0

    # Loop over integration points
    for j in range(num_gauss_points):
        for i in range(num_gauss_points):

            # Extract natural coordinates
            xi = points_1d[i]
            eta = points_1d[j]

            # Store integration point coordinates and weight
            gauss_points[gp] = [xi, eta]
            gauss_weights[gp] = weights_1d[i] * weights_1d[j]

            # ----------------------------------------------
            # Q4 Shape Functions
            # ----------------------------------------------

            q4_shape_functions[gp] = 0.25 * np.array([
                (1 - xi) * (1 - eta),
                (1 + xi) * (1 - eta),
                (1 + xi) * (1 + eta),
                (1 - xi) * (1 + eta)
            ])

            # Derivatives with respect to xi
            q4_shape_derivatives[gp, :, 0] = 0.25 * np.array([
                -(1 - eta),
                 (1 - eta),
                 (1 + eta),
                -(1 + eta)
            ])

            # Derivatives with respect to eta
            q4_shape_derivatives[gp, :, 1] = 0.25 * np.array([
                -(1 - xi),
                -(1 + xi),
                 (1 + xi),
                 (1 - xi)
            ])

            # ----------------------------------------------
            # Q9 Shape Functions
            # ----------------------------------------------

            # One-dimensional shape functions along xi
            lx = np.array([
                0.5 * xi * (xi - 1),
                1 - xi**2,
                0.5 * xi * (xi + 1)
            ])

            # One-dimensional shape functions along eta
            ly = np.array([
                0.5 * eta * (eta - 1),
                1 - eta**2,
                0.5 * eta * (eta + 1)
            ])

            # Derivatives with respect to xi
            dlx = np.array([
                xi - 0.5,
                -2 * xi,
                xi + 0.5
            ])

            # Derivatives with respect to eta
            dly = np.array([
                eta - 0.5,
                -2 * eta,
                eta + 0.5
            ])

            # Construct two-dimensional Q9 shape functions
            for a in range(9):

                ix = q9_node_indices[a, 0]
                iy = q9_node_indices[a, 1]

                q9_shape_functions[gp, a] = lx[ix] * ly[iy]

                q9_shape_derivatives[gp, a, 0] = dlx[ix] * ly[iy]

                q9_shape_derivatives[gp, a, 1] = lx[ix] * dly[iy]

            # Increment integration point counter
            gp += 1

    # Return precomputed quadrature data
    return {
        "gauss_points": gauss_points,
        "gauss_weights": gauss_weights,
        "q4_shape_functions": q4_shape_functions,
        "q4_shape_derivatives": q4_shape_derivatives,
        "q9_shape_functions": q9_shape_functions,
        "q9_shape_derivatives": q9_shape_derivatives
    }




# ==========================================================
# Linear Solver Backend Selection
# ==========================================================

_LINEAR_SOLVERS = ("pardiso", "superlu", "dense")

# Largest reduced system accepted by the dense backend.
# A dense float64 matrix needs 8*n^2 bytes (20,000 DOFs: about 3.2 GB).
DENSE_MAX_FREE_DOFS = 20000

# Requested backend; resolved to an available backend on first use
_requested_solver = "pardiso"
_active_solver = None
_pardiso_solver = None

# PARDISO's internal solver state is not thread-safe
_pardiso_lock = Lock()


def set_linear_solver(name="pardiso"):
    """Select "pardiso", "superlu" or "dense"; return the backend used.

    PARDISO and SuperLU are chosen when each solve executes. The dense
    backend is pure JAX and is fixed when a function is traced, so JAX
    compilation caches are cleared whenever the selection switches
    between the dense and the sparse backends.
    """
    global _requested_solver, _active_solver

    name = str(name).lower()
    if name not in _LINEAR_SOLVERS:
        raise ValueError(f"Linear solver must be one of {_LINEAR_SOLVERS}.")

    previous_solver = _active_solver or _requested_solver

    _requested_solver = name
    _active_solver = None
    active_solver = _resolve_linear_solver()

    if (previous_solver == "dense") != (active_solver == "dense"):
        jax.clear_caches()

    return active_solver


def get_linear_solver():
    """Return the backend that is used for linear solves."""
    return _resolve_linear_solver()


def _resolve_linear_solver():
    """Import the requested backend once; fall back to SuperLU if needed."""
    global _active_solver, _pardiso_solver

    if _active_solver is not None:
        return _active_solver

    if _requested_solver == "pardiso":
        try:
            # pypardiso's shared solver instance; on Windows, several
            # instances calling PARDISO can crash Python
            from pypardiso.scipy_aliases import pypardiso_solver
        except (ImportError, OSError) as error:
            warnings.warn(
                f"PARDISO requested but pypardiso is unavailable ({error}). "
                "Falling back to SciPy SuperLU.",
                RuntimeWarning, stacklevel=3)
            _active_solver = "superlu"
        else:
            _pardiso_solver = pypardiso_solver
            _active_solver = "pardiso"
    else:
        _active_solver = _requested_solver

    return _active_solver


# ==========================================================
# Reduced System Assembly
# ==========================================================

def prepare_sparse_assembly(dof_data, prescribed_dofs):
    """Precompute the reduced CSC structure and assembly maps (outside JIT)."""
    num_dofs = int(dof_data["num_dofs"])
    element_dofs = np.asarray(dof_data["element_dofs"], dtype=np.int64)
    prescribed_dofs = np.asarray(prescribed_dofs, dtype=np.int64)

    if num_dofs < 0 or element_dofs.ndim != 2 or prescribed_dofs.ndim != 1:
        raise ValueError("Invalid DOF data or prescribed DOF array.")
    if np.any(element_dofs < 0) or np.any(element_dofs >= num_dofs):
        raise ValueError("Invalid element DOF indices.")
    if np.any(prescribed_dofs < 0) or np.any(prescribed_dofs >= num_dofs):
        raise ValueError("Invalid prescribed DOF indices.")
    if np.unique(prescribed_dofs).size != prescribed_dofs.size:
        raise ValueError("Prescribed DOFs must be unique.")

    # Map global DOFs to free and prescribed equation numbers.
    free_mask = np.ones(num_dofs, dtype=bool)
    free_mask[prescribed_dofs] = False
    free_dofs = np.flatnonzero(free_mask)
    num_free = len(free_dofs)

    free_map = np.full(num_dofs, -1, dtype=np.int64)
    free_map[free_dofs] = np.arange(num_free)
    prescribed_map = np.full(num_dofs, -1, dtype=np.int64)
    prescribed_map[prescribed_dofs] = np.arange(len(prescribed_dofs))

    # Global row and column numbers for flattened element matrices.
    num_element_dofs = element_dofs.shape[1]
    rows = np.repeat(element_dofs, num_element_dofs, axis=1).reshape(-1)
    cols = np.tile(element_dofs, (1, num_element_dofs)).reshape(-1)
    free_rows = free_map[rows]
    free_cols = free_map[cols]

    # Free-free entries: identify unique CSC entries in column-major order.
    ff_positions = np.flatnonzero((free_rows >= 0) & (free_cols >= 0))
    ff_rows = free_rows[ff_positions]
    ff_cols = free_cols[ff_positions]
    keys = ff_cols * num_free + ff_rows
    unique_keys, ff_slots = np.unique(keys, return_inverse=True)

    if num_free > 0:
        csc_rows = unique_keys % num_free
        csc_cols = unique_keys // num_free
    else:
        csc_rows = np.empty(0, dtype=np.int64)
        csc_cols = np.empty(0, dtype=np.int64)

    col_counts = np.bincount(csc_cols, minlength=num_free)
    csc_indptr = np.concatenate(([0], np.cumsum(col_counts)))

    # Free-prescribed entries: contribute directly to the reduced RHS.
    fp_positions = np.flatnonzero((free_rows >= 0) & (free_cols < 0))
    fp_rows = free_rows[fp_positions]
    fp_cols = prescribed_map[cols[fp_positions]]

    # Element load entries associated with free equations.
    force_rows = free_map[element_dofs.reshape(-1)]
    force_positions = np.flatnonzero(force_rows >= 0)
    force_rows = force_rows[force_positions]

    sparse_data = {
        "element_dofs": element_dofs,
        "free_dofs": free_dofs,
        "prescribed_dofs": prescribed_dofs,
        "ff_positions": ff_positions,
        "ff_slots": ff_slots,
        "fp_positions": fp_positions,
        "fp_rows": fp_rows,
        "fp_cols": fp_cols,
        "force_positions": force_positions,
        "force_rows": force_rows,
        "csc_rows": csc_rows,
        "csc_cols": csc_cols,
        "csc_indptr": csc_indptr,
    }
    return {key: jnp.asarray(value) for key, value in sparse_data.items()}


@jax.jit
def assemble_sparse_system(ke, fe, sparse_data, prescribed_values):
    """Assemble Kff nonzero values and Ff - Kfp Up without dense matrices."""
    num_elements, num_element_dofs = sparse_data["element_dofs"].shape
    if ke.shape != (num_elements, num_element_dofs, num_element_dofs):
        raise ValueError("Unexpected element matrix shape.")
    if fe.shape not in ((num_elements, num_element_dofs),
                        (num_elements, num_element_dofs, 1)):
        raise ValueError("Unexpected element vector shape.")
    if prescribed_values.shape != sparse_data["prescribed_dofs"].shape:
        raise ValueError("Prescribed values must match prescribed DOF order.")

    ke_flat = ke.reshape(-1)
    fe_flat = fe.reshape(-1)
    num_free = sparse_data["free_dofs"].size
    num_nonzeros = sparse_data["csc_rows"].size
    dtype = jnp.result_type(ke, fe, prescribed_values)

    # Assemble free-free matrix entries into the precomputed CSC slots.
    values = jnp.zeros(num_nonzeros, dtype=dtype)
    ff_values = ke_flat[sparse_data["ff_positions"]].astype(dtype)
    values = values.at[sparse_data["ff_slots"]].add(ff_values)

    # Assemble the reduced load vector.
    rhs = jnp.zeros(num_free, dtype=dtype)
    force_values = fe_flat[sparse_data["force_positions"]].astype(dtype)
    rhs = rhs.at[sparse_data["force_rows"]].add(force_values)

    # Account for nonzero essential boundary conditions.
    fp_values = ke_flat[sparse_data["fp_positions"]]
    up = prescribed_values[sparse_data["fp_cols"]]
    rhs = rhs.at[sparse_data["fp_rows"]].add(-fp_values * up)
    return values, rhs


# ----------------------------------------------------------
# Factorization reuse
# ----------------------------------------------------------
#
# The most recent factorization is kept and reused whenever the next
# solve has an identical matrix (same CSC data, indices and indptr).
# This covers the adjoint (transpose) solve that follows a forward solve
# and repeated solves with the same matrix. Matrices are compared
# exactly, so a changed matrix is always refactorized.
#
#   SuperLU : the splu factor is cached here; A^T solves use trans="T".
#   PARDISO : pypardiso keeps its own factorization of the last matrix.
#             The CSC arrays of A are passed unchanged: as a CSC matrix
#             for A x = b, and as a CSR matrix (i.e. A^T) for A^T y = g.
#             Both reuse the same factorization.

_superlu_cache = {"key": None, "factor": None}


def clear_factorization_cache():
    """Release the stored factorization of the most recent matrix."""
    _superlu_cache["key"] = None
    _superlu_cache["factor"] = None

    # pypardiso forgets the matrix, so the next solve refactorizes;
    # PARDISO's internal factor memory is reused by that factorization
    if _pardiso_solver is not None:
        with _pardiso_lock:
            _pardiso_solver.remove_stored_factorization()


def _matches_cached_matrix(key, data, indices, indptr):
    return (key is not None
            and np.array_equal(key[0], indptr)
            and np.array_equal(key[1], indices)
            and np.array_equal(key[2], data))


def _solve_superlu(data, vector, indices, indptr, transpose):
    """Solve with SciPy SuperLU on the reduced CSC matrix."""
    data = np.asarray(data)
    vector = np.asarray(vector)
    indices = np.asarray(indices)
    indptr = np.asarray(indptr)
    n = vector.shape[0]

    if not _matches_cached_matrix(_superlu_cache["key"], data, indices, indptr):
        # Drop the old factor before building the new one to limit memory
        _superlu_cache.update(key=None, factor=None)
        matrix = csc_matrix((data, indices, indptr), shape=(n, n))
        _superlu_cache["factor"] = splu(matrix)
        _superlu_cache["key"] = (indptr.copy(), indices.copy(), data.copy())

    trans = "T" if transpose else "N"
    solution = _superlu_cache["factor"].solve(vector, trans=trans)
    return np.asarray(solution, dtype=vector.dtype).reshape(vector.shape)


def _solve_pardiso(data, vector, indices, indptr, transpose):
    """Solve with multithreaded MKL PARDISO on the reduced CSC matrix."""
    data = np.asarray(data, dtype=np.float64)
    vector = np.asarray(vector)
    indices = np.asarray(indices)
    indptr = np.asarray(indptr)
    n = vector.shape[0]

    # Same arrays in both cases, so pypardiso recognizes the same matrix:
    # CSC(data) is A, and CSR(data) is A^T.
    if transpose:
        matrix = csr_matrix((data, indices, indptr), shape=(n, n))
    else:
        matrix = csc_matrix((data, indices, indptr), shape=(n, n))

    with _pardiso_lock:
        if not _pardiso_solver._is_already_factorized(matrix):
            _pardiso_solver.factorize(matrix)
        solution = _pardiso_solver.solve(matrix, vector.astype(np.float64))

    return np.asarray(solution, dtype=vector.dtype).reshape(vector.shape)


def _solve_dense(values, rhs, sparse_data, transpose):
    """Densify the reduced matrix and solve with jnp.linalg.solve."""
    num_free = rhs.shape[0]

    if num_free > DENSE_MAX_FREE_DOFS:
        raise ValueError(
            f"Dense linear solver is limited to {DENSE_MAX_FREE_DOFS} free DOFs; "
            f"this system has {num_free} (dense matrix about "
            f"{8.0 * num_free**2 / 1.0e9:.1f} GB). "
            "Use set_linear_solver('pardiso') or set_linear_solver('superlu').")

    dtype = jnp.result_type(values, rhs)
    matrix = jnp.zeros((num_free, num_free), dtype=dtype)
    matrix = matrix.at[sparse_data["csc_rows"],
                       sparse_data["csc_cols"]].add(values.astype(dtype))

    if transpose:
        matrix = matrix.T

    return jnp.linalg.solve(matrix, rhs.astype(dtype))


def _solve_sparse_lu(values, rhs, sparse_data, transpose=False):
    """Internal linear solve; not differentiated directly (see custom VJP)."""
    if rhs.size == 0:
        return rhs

    # The dense backend is pure JAX and is selected at trace time
    if _resolve_linear_solver() == "dense":
        return _solve_dense(values, rhs, sparse_data, transpose)

    def solve_on_cpu(data, vector, indices, indptr):
        # The backend is resolved at execution time, not at trace time
        if _resolve_linear_solver() == "pardiso":
            return _solve_pardiso(data, vector, indices, indptr, transpose)
        return _solve_superlu(data, vector, indices, indptr, transpose)

    result = jax.ShapeDtypeStruct(rhs.shape, rhs.dtype)
    return jax.pure_callback(solve_on_cpu, result, values, rhs,
                             sparse_data["csc_rows"],
                             sparse_data["csc_indptr"],
                             vmap_method="sequential")


@jax.custom_vjp
def solve_sparse_system(values, rhs, sparse_data):
    """Solve the reduced system with a custom discrete-adjoint VJP.

    rhs may be one vector (num_free,) or several right-hand sides
    (num_free, num_rhs); all are solved with a single factorization.
    """
    return _solve_sparse_lu(values, rhs, sparse_data)


def _solve_sparse_system_forward(values, rhs, sparse_data):
    solution = _solve_sparse_lu(values, rhs, sparse_data)
    saved_data = (values, solution, sparse_data)
    return solution, saved_data


def _solve_sparse_system_backward(saved_data, solution_bar):
    values, solution, sparse_data = saved_data

    # Solve the transpose system for the adjoint variables.
    adjoint = _solve_sparse_lu(values, solution_bar, sparse_data,
                               transpose=True)

    # Differentiate only stored entries; never form a dense outer product.
    rows = sparse_data["csc_rows"]
    cols = sparse_data["csc_cols"]
    values_bar = -adjoint[rows] * solution[cols]

    # Several right-hand sides share the matrix: sum their contributions
    if values_bar.ndim == 2:
        values_bar = jnp.sum(values_bar, axis=1)

    rhs_bar = adjoint

    # The integer assembly structure is not differentiated.
    return values_bar, rhs_bar, None


solve_sparse_system.defvjp(_solve_sparse_system_forward,
                           _solve_sparse_system_backward)


@jax.jit
def compute_sparse_matrix_vector_product(values,vector,sparse_data):

    # Extract the row and column indices
    rows = sparse_data["csc_rows"]
    cols = sparse_data["csc_cols"]

    # Initialize the resulting vector
    product = jnp.zeros_like(vector)

    # Accumulate the contributions from the nonzero entries
    product = product.at[rows].add(values*vector[cols])

    return product


# ==========================================================
# Sparse Nonlinear Solution Procedure (Picard or Newton Iterations)
# ==========================================================
#
# The iteration type is set by element_function: a Picard element
# returns the lagged-coefficient system, a Newton element returns the
# consistent tangent in total-solution form. Both satisfy
# ke @ new_solution = fe, so the same loop serves both.

def solve_nonlinear_sparse_system(element_code,
                                  element_function,
                                  geometry_mesh,
                                  fields,
                                  dof_data,
                                  property_set,
                                  nodal_data,
                                  quadrature_data,
                                  sparse_data,
                                  prescribed_values,
                                  initial_solution,
                                  field_scales,
                                  max_iterations=100,
                                  tolerance=1.0e-6,
                                  relaxation_factor=1.0):

    # Check iteration parameters
    if not 0.0 < relaxation_factor <= 1.0:
        raise ValueError("Invalid relaxation factor.")

    if max_iterations < 1 or tolerance <= 0.0:
        raise ValueError("Invalid iteration controls.")

    # Extract free and prescribed DOFs
    free_dofs = sparse_data["free_dofs"]
    prescribed_dofs = sparse_data["prescribed_dofs"]

    # Initialize solution
    previous_solution = jnp.asarray(initial_solution,dtype=float)

    prescribed_values = jnp.asarray(
        prescribed_values,dtype=previous_solution.dtype
    )

    if previous_solution.shape != (dof_data["num_dofs"],):
        raise ValueError("Invalid initial solution shape.")

    if prescribed_values.shape != prescribed_dofs.shape:
        raise ValueError("Invalid prescribed values shape.")

    # Ensure that the initial solution satisfies essential BCs
    previous_solution = previous_solution.at[
        prescribed_dofs
    ].set(prescribed_values)

    # Construct reference scales for convergence assessment
    solution_scales = np.ones(dof_data["num_dofs"])

    for field_name,field_dofs in dof_data["field_dofs"].items():

        scale = field_scales[field_name]

        if not np.isfinite(scale) or scale <= 0.0:
            raise ValueError("Field scales must be positive and finite.")

        solution_scales[field_dofs] = scale

    solution_scales = jnp.asarray(
        solution_scales,dtype=previous_solution.dtype
    )

    # Handle the case where all DOFs are prescribed
    if len(free_dofs) == 0:

        convergence_data = {
            "iterations": 0,
            "update_error": 0.0,
            "residual_error": 0.0
        }

        return previous_solution,convergence_data

    # ======================================================
    # Nonlinear Iteration Loop
    # ======================================================

    for iteration in range(1,max_iterations+1):

        # Prepare element inputs using the preceding solution
        element_inputs = prepare_element_inputs(
            element_code,
            geometry_mesh,
            fields,
            dof_data,
            property_set,
            nodal_data,
            solution=previous_solution,
            quadrature_data=quadrature_data
        )

        # Compute element matrices and vectors
        ke,fe = compute_elements_jit(
            element_function,element_inputs
        )

        # Assemble the reduced sparse system
        values,rhs = assemble_sparse_system(
            ke,fe,sparse_data,prescribed_values
        )

        # Solve the linearized sparse system
        free_solution = solve_sparse_system(
            values,rhs,sparse_data
        )

        # Reconstruct complete trial solution
        trial_solution = reconstruct_solution(
            free_solution,sparse_data,prescribed_values
        )

        # --------------------------------------------------
        # Convergence Assessment
        # --------------------------------------------------

        # Compute change in solution before relaxation
        solution_change = trial_solution-previous_solution

        # Determine solution normalization scales
        scale = jnp.maximum(
            solution_scales,jnp.abs(previous_solution)
        )

        # Compute normalized solution change
        update_error = float(
            jnp.max(jnp.abs(solution_change)/scale)
        )

        # Compute nonlinear residual at the preceding solution
        previous_free_solution = previous_solution[free_dofs]

        residual = compute_sparse_matrix_vector_product(
            values,previous_free_solution,sparse_data
        ) - rhs

        # Normalize residual contributions
        residual_scale = compute_sparse_matrix_vector_product(
            jnp.abs(values),scale[free_dofs],sparse_data
        ) + jnp.abs(rhs)

        # Prevent division by zero
        residual_scale = jnp.maximum(
            residual_scale,jnp.finfo(residual_scale.dtype).tiny
        )

        residual_error = float(
            jnp.max(jnp.abs(residual)/residual_scale)
        )

        # Check for numerical failure
        if not np.isfinite(update_error) or not np.isfinite(residual_error):
            raise RuntimeError("Non-finite nonlinear iterate or residual.")

        # Print iteration information
        print(
            f"Iteration: {iteration:4d} | "
            f"Update error: {update_error:.6e} | "
            f"Residual error: {residual_error:.6e}"
        )

        # Check convergence
        if update_error <= tolerance and residual_error <= tolerance:

            print("Nonlinear solution converged.")

            convergence_data = {
                "iterations": iteration,
                "update_error": update_error,
                "residual_error": residual_error
            }

            # Return the latest iterate (one solve beyond the residual check)
            return trial_solution,convergence_data

        # --------------------------------------------------
        # Update Solution with Under-Relaxation
        # --------------------------------------------------

        previous_solution = (
            previous_solution
            + relaxation_factor*solution_change
        )

    # Report failure to converge
    raise RuntimeError(
        f"Nonlinear iteration did not converge in {max_iterations} iterations."
    )
