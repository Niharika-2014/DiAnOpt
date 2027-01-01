"""DiAnOpt post-processing: stress recovery and VTK output.

Section 1. Stress recovery (JAX, differentiable)
    Gauss-point axisymmetric stresses, global least-squares projection to
    nodes, and von Mises stress. These functions are jitted JAX code and
    may be used in optimization objectives and constraints.

Section 2. VTK output (NumPy)
    Legacy ASCII VTK export of Q4/Q9 meridional meshes and fields.
    Not differentiated.
"""

import numpy as np
import jax
import jax.numpy as jnp

from .fengine import (
    prepare_sparse_assembly,
    assemble_sparse_system,
    solve_sparse_system
)


# ##########################################################
# SECTION 1. STRESS RECOVERY (JAX, DIFFERENTIABLE)
# ##########################################################

# ==========================================================
# Gauss-Point Stress Computation: AXE4 and AXE9
# ==========================================================

def compute_element_axisymmetric_gauss_stresses(element_inputs,
                                               element_displacements):

    coords = element_inputs["coords"]
    elastic_modulus = element_inputs["elastic_modulus"]
    poisson_ratio = element_inputs["poisson_ratio"]
    thermal_expansion = element_inputs["thermal_expansion"]
    nodal_temperature_change = element_inputs["temperature_change"]

    quadrature = element_inputs["quadrature"]
    num_element_nodes = coords.shape[0]

    if num_element_nodes == 4:

        shape_functions = quadrature["q4_shape_functions"]
        shape_derivatives = quadrature["q4_shape_derivatives"]

    elif num_element_nodes == 9:

        shape_functions = quadrature["q9_shape_functions"]
        shape_derivatives = quadrature["q9_shape_derivatives"]

    else:

        raise ValueError("Only AXE4 and AXE9 elements are supported.")

    # Component-wise ordering, as in ELAXE
    u_r = element_displacements[:num_element_nodes]
    u_z = element_displacements[num_element_nodes:]

    # Isotropic Lamé coefficients
    mu = elastic_modulus / (2.0 * (1.0 + poisson_ratio))

    lam = (elastic_modulus * poisson_ratio /
           ((1.0 + poisson_ratio) * (1.0 - 2.0 * poisson_ratio)))

    gauss_stresses = []
    num_integration_points = shape_functions.shape[0]

    for gp in range(num_integration_points):

        n = shape_functions[gp]
        dn = shape_derivatives[gp]

        # Shape-function derivatives in physical coordinates
        jacobian = coords.T @ dn
        dn_dx = jnp.linalg.solve(jacobian.T, dn.T).T

        n_r = dn_dx[:, 0]
        n_z = dn_dx[:, 1]

        r = n @ coords[:, 0]

        # Total strains (engineering shear strain convention)
        strain_rr = n_r @ u_r
        strain_zz = n_z @ u_z
        strain_tt = (n @ u_r) / r
        strain_rz = n_z @ u_r + n_r @ u_z

        # Subtract isotropic thermal strain
        temperature_change = n @ nodal_temperature_change
        thermal_strain = thermal_expansion * temperature_change

        elastic_rr = strain_rr - thermal_strain
        elastic_zz = strain_zz - thermal_strain
        elastic_tt = strain_tt - thermal_strain

        elastic_trace = elastic_rr + elastic_zz + elastic_tt

        # Stress components: [sigma_rr, sigma_zz, sigma_tt, tau_rz]
        stress_rr = lam * elastic_trace + 2.0 * mu * elastic_rr
        stress_zz = lam * elastic_trace + 2.0 * mu * elastic_zz
        stress_tt = lam * elastic_trace + 2.0 * mu * elastic_tt
        stress_rz = mu * strain_rz

        stress = jnp.stack([stress_rr, stress_zz, stress_tt, stress_rz])
        gauss_stresses.append(stress)

    return jnp.stack(gauss_stresses, axis=0)


@jax.jit
def compute_axisymmetric_gauss_stresses(element_inputs, dof_data, solution):
    """Return stresses with shape (num_elements, num_gauss_points, 4).

    element_inputs is the batched AXE4/AXE9 dictionary already produced
    by prepare_element_inputs. solution is the complete displacement
    solution including prescribed DOFs.
    """

    element_dofs = jnp.asarray(dof_data["element_dofs"])
    solution = jnp.asarray(solution)

    num_element_nodes = element_inputs["coords"].shape[1]

    if element_dofs.shape != (element_inputs["coords"].shape[0],
                              2 * num_element_nodes):
        raise ValueError("Invalid structural element DOF connectivity.")

    if solution.ndim != 1:
        raise ValueError("Expected a complete 1D displacement solution.")

    element_displacements = solution[element_dofs]

    compute_element_stresses = jax.vmap(
        compute_element_axisymmetric_gauss_stresses, in_axes=(0, 0)
    )

    return compute_element_stresses(element_inputs, element_displacements)


# ==========================================================
# Preparation of Global Least-Squares Stress Recovery
# ==========================================================

def prepare_nodal_recovery(mesh_data, quadrature_data):
    """Precompute the unweighted global least-squares matrix (outside JIT).

    Uses one scalar recovery DOF per mesh node, without prescribed DOFs.
    The matrix is independent of coordinates and material properties.
    Reuse the returned data while mesh connectivity and quadrature remain
    unchanged. Every node must belong to at least one element.
    """

    elem_conn = np.asarray(mesh_data["elem_conn"])
    num_nodes = len(mesh_data["glrz"])

    if elem_conn.ndim != 2 or elem_conn.shape[1] not in (4, 9):
        raise ValueError("Only Q4 and Q9 meshes are supported.")

    if (num_nodes == 0 or elem_conn.shape[0] == 0 or
            not np.issubdtype(elem_conn.dtype, np.integer) or
            np.any(elem_conn < 0) or np.any(elem_conn >= num_nodes)):
        raise ValueError("Invalid mesh connectivity.")

    if np.unique(elem_conn).size != num_nodes:
        raise ValueError("The recovery mesh contains unused nodes.")

    num_elements, num_element_nodes = elem_conn.shape

    if num_element_nodes == 4:
        shape_functions = quadrature_data["q4_shape_functions"]
    else:
        shape_functions = quadrature_data["q9_shape_functions"]

    # Check that the local sampling matrix has full column rank
    shape_functions = np.asarray(shape_functions)

    if (shape_functions.ndim != 2 or
            shape_functions.shape[1] != num_element_nodes or
            np.linalg.matrix_rank(shape_functions) != num_element_nodes):
        raise ValueError("Rank-deficient Gauss-point sampling matrix.")

    n = jnp.asarray(shape_functions)

    # Chandrupatla's unweighted least-squares element matrix: N^T N
    element_matrix = n.T @ n

    ke = jnp.broadcast_to(
        element_matrix,
        (num_elements, num_element_nodes, num_element_nodes)
    )

    # Use the existing sparse assembler with no essential BCs
    recovery_dof_data = {
        "num_dofs": num_nodes,
        "element_dofs": elem_conn
    }

    prescribed_dofs = np.empty(0, dtype=int)
    prescribed_values = jnp.zeros(0, dtype=n.dtype)

    sparse_data = prepare_sparse_assembly(
        recovery_dof_data, prescribed_dofs
    )

    fe = jnp.zeros((num_elements, num_element_nodes), dtype=n.dtype)

    matrix_values, _ = assemble_sparse_system(
        ke, fe, sparse_data, prescribed_values
    )

    recovery_data = {
        "shape_functions": n,
        "sparse_data": sparse_data,
        "matrix_values": matrix_values
    }

    return recovery_data


# ==========================================================
# Global Least-Squares Projection to Mesh Nodes
# ==========================================================

@jax.jit
def recover_nodal_values(gauss_values, recovery_data):
    """Recover any scalar or multicomponent Gauss-point field.

    Input:  (num_elements, num_gauss_points)
            or (num_elements, num_gauss_points, num_components)
    Output: (num_nodes,) or (num_nodes, num_components), respectively.
    """

    n = recovery_data["shape_functions"]
    sparse_data = recovery_data["sparse_data"]
    matrix_values = recovery_data["matrix_values"]

    elem_conn = sparse_data["element_dofs"]
    num_nodes = sparse_data["free_dofs"].size

    gauss_values = jnp.asarray(gauss_values)

    # Treat scalar quantities as single-component fields
    scalar_field = gauss_values.ndim == 2

    if scalar_field:
        gauss_values = gauss_values[:, :, None]

    if (gauss_values.ndim != 3 or
            gauss_values.shape[:2] != (elem_conn.shape[0], n.shape[0]) or
            gauss_values.shape[2] == 0):
        raise ValueError("Invalid Gauss-point field shape.")

    num_components = gauss_values.shape[2]

    # Use a common floating-point precision for matrix and RHS
    dtype = jnp.result_type(matrix_values, gauss_values)
    matrix_values = matrix_values.astype(dtype)
    gauss_values = gauss_values.astype(dtype)

    # Element right-hand sides: N^T a
    # Apply the same sampling matrix to every element and component
    element_rhs = n.astype(dtype).T @ gauss_values

    # Assemble the global RHS for all components
    rhs = jnp.zeros((num_nodes, num_components), dtype=dtype)
    rhs = rhs.at[elem_conn].add(element_rhs)

    # Solve all components together with a single factorization
    nodal_values = solve_sparse_system(matrix_values, rhs, sparse_data)

    if scalar_field:
        return nodal_values[:, 0]

    return nodal_values


# ==========================================================
# Von Mises Equivalent Stress
# ==========================================================

def compute_von_mises_stress(stresses):
    """Compute von Mises stress from [..., rr, zz, tt, rz] stresses."""

    stresses = jnp.asarray(stresses)

    if stresses.ndim < 1 or stresses.shape[-1] != 4:
        raise ValueError("Expected four axisymmetric stress components.")

    stress_rr = stresses[..., 0]
    stress_zz = stresses[..., 1]
    stress_tt = stresses[..., 2]
    stress_rz = stresses[..., 3]

    von_mises_squared = (
        0.5 * ((stress_rr - stress_zz)**2 +
               (stress_zz - stress_tt)**2 +
               (stress_tt - stress_rr)**2)
        + 3.0 * stress_rz**2
    )

    return jnp.sqrt(von_mises_squared)


# ##########################################################
# SECTION 2. VTK OUTPUT (NUMPY)
# ##########################################################

def write_vtk(file_name,mesh_data,point_data=None,cell_data=None,
              linearize=False):
    """Write a Q4 or Q9 meridional mesh and its fields to a legacy VTK file.

    Coordinates are (r,z,0) in VTK's Cartesian (X,Y,Z) coordinates.
    Fields may be scalars (n,) or Cartesian display vectors (n,3).
    If linearize=True, each Q9 is exported as four Q4 cells for visualization.
    The original finite element mesh is not modified.
    """
    glrz = np.asarray(mesh_data["glrz"],dtype=float)
    elem_conn = np.asarray(mesh_data["elem_conn"])

    if glrz.ndim != 2 or glrz.shape[1] != 2:
        raise ValueError("Expected nodal coordinates with shape (n,2).")
    if elem_conn.ndim != 2 or elem_conn.shape[1] not in (4,9):
        raise ValueError("Only Q4 and Q9 elements are supported.")
    if (not np.issubdtype(elem_conn.dtype,np.integer) or
        np.any(elem_conn < 0) or np.any(elem_conn >= len(glrz))):
        raise ValueError("Invalid element connectivity.")

    num_nodes = len(glrz)
    num_original_elements = len(elem_conn)
    nodes_per_element = elem_conn.shape[1]

    # Embed the meridional plane in the VTK XY plane.
    coords = np.zeros((num_nodes,3))
    coords[:,0:2] = glrz

    # Collect cell fields, including material and patch IDs when available.
    cell_fields = {}
    for name in ("elem_prop_ids","elem_patch_ids"):
        if name in mesh_data:
            cell_fields[name] = mesh_data[name]
    if cell_data is not None:
        cell_fields.update(cell_data)
    point_fields = {} if point_data is None else point_data

    def validate_fields(fields,num_entries):
        checked_fields = {}
        for name,values in fields.items():
            values = np.asarray(values)
            if not isinstance(name,str) or not name or any(c.isspace() for c in name):
                raise ValueError("VTK field names must not contain whitespace.")
            if values.shape not in ((num_entries,),(num_entries,3)):
                raise ValueError(f"Invalid shape for VTK field {name}.")
            checked_fields[name] = values
        return checked_fields

    point_fields = validate_fields(point_fields,num_nodes)
    cell_fields = validate_fields(cell_fields,num_original_elements)

    # Optionally subdivide Q9 cells into Q4 cells for post-processing.
    if linearize and nodes_per_element == 9:
        subcells = np.array([[0,4,8,7],
                             [4,1,5,8],
                             [8,5,2,6],
                             [7,8,6,3]],dtype=int)
        elem_conn = elem_conn[:,subcells].reshape(-1,4)
        nodes_per_element = 4
        for name,values in cell_fields.items():
            cell_fields[name] = np.repeat(values,4,axis=0)

    num_elements = len(elem_conn)
    # DiAnOpt's node ordering agrees with these VTK cell types.
    vtk_cell_type = 9 if nodes_per_element == 4 else 28

    def write_fields(file,fields,section,num_entries):
        if not fields:
            return
        file.write(f"\n{section} {num_entries}\n")
        for name,values in fields.items():
            if values.ndim == 1:
                if np.issubdtype(values.dtype,np.integer):
                    file.write(f"SCALARS {name} int 1\n")
                    file.write("LOOKUP_TABLE default\n")
                    np.savetxt(file,values,fmt="%d")
                else:
                    file.write(f"SCALARS {name} double 1\n")
                    file.write("LOOKUP_TABLE default\n")
                    np.savetxt(file,values,fmt="%.16e")
            else:
                file.write(f"VECTORS {name} double\n")
                np.savetxt(file,values,fmt="%.16e")

    with open(file_name,"w",encoding="ascii") as file:
        file.write("# vtk DataFile Version 3.0\n")
        file.write("DiAnOpt finite element results\n")
        file.write("ASCII\n")
        file.write("DATASET UNSTRUCTURED_GRID\n")

        # Nodal coordinates
        file.write(f"POINTS {num_nodes} double\n")
        np.savetxt(file,coords,fmt="%.16e")

        # Element connectivity (zero-based)
        file.write(f"\nCELLS {num_elements} {num_elements*(nodes_per_element+1)}\n")
        for element_nodes in elem_conn:
            file.write(str(nodes_per_element)+" "+
                       " ".join(str(node_id) for node_id in element_nodes)+"\n")

        # VTK element types
        file.write(f"\nCELL_TYPES {num_elements}\n")
        np.savetxt(file,np.full(num_elements,vtk_cell_type),fmt="%d")

        # Solution fields
        write_fields(file,point_fields,"POINT_DATA",num_nodes)
        write_fields(file,cell_fields,"CELL_DATA",num_elements)

    print(f"VTK results written to {file_name}")
