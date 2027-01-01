"""Consistent elastic boundary supports for DiAnOpt Q4 and Q9 elements.

The integration measure is r*ds (per radian), consistent with ELAXE.
Only the edge topology is precomputed in NumPy. Geometry, stiffness and
reference-displacement calculations use JAX, so they can be differentiated.
"""

import numpy as np
import jax.numpy as jnp


# ==========================================================
# Identify Exterior Element Edges on Specified Curves
# ==========================================================

def prepare_boundary_edges(mesh_data,curve_ids):
    """Return the element and local/global node maps for the boundary.

    Curve IDs and node IDs are zero-based. Curve node sequences must be
    ordered along the curve, as in DiAnOpt's mesh_data["curve_nodes"].
    This is a topological operation; perform it outside JIT and reuse the
    result for meshes with unchanged connectivity.
    """

    elem_conn = np.asarray(mesh_data["elem_conn"],dtype=int)
    num_element_nodes = elem_conn.shape[1]

    if num_element_nodes == 4:
        local_edges = [[0,1],[1,2],[2,3],[3,0]]
    elif num_element_nodes == 9:
        local_edges = [[0,4,1],[1,5,2],[2,6,3],[3,7,0]]
    else:
        raise ValueError("Boundary support currently requires Q4 or Q9 elements.")

    num_edge_nodes = len(local_edges[0])
    edge_stride = num_edge_nodes-1
    requested_edges = {}

    # An exterior curve must belong to exactly one patch of this subdomain.
    # Split each ordered sequence into complete element edges.
    for curve_id in curve_ids:

        if curve_id not in mesh_data["curve_nodes"]:
            raise ValueError(f"Curve {curve_id+1} is absent from this mesh.")

        patch_nodes = mesh_data["curve_nodes"][curve_id]
        if len(patch_nodes) != 1:
            raise ValueError(f"Curve {curve_id+1} is not an exterior subdomain curve.")

        nodes = np.asarray(next(iter(patch_nodes.values())),dtype=int)
        if (nodes.ndim != 1 or len(nodes) < num_edge_nodes or
                (len(nodes)-1)%edge_stride != 0 or np.any(nodes < 0)):
            raise ValueError(f"Invalid ordered edge nodes on Curve {curve_id+1}.")

        for i in range(0,len(nodes)-1,edge_stride):

            edge_nodes = nodes[i:i+num_edge_nodes]
            edge_key = tuple(sorted(edge_nodes))

            if edge_key in requested_edges:
                raise ValueError("A boundary element edge was requested more than once.")

            requested_edges[edge_key] = []

    if not requested_edges:
        raise ValueError("No elastic-support boundary edges were specified.")

    # Locate the unique owning element and its local edge node indices.
    # The unordered key allows either orientation of the curve nodes.
    for element_id,element_nodes in enumerate(elem_conn):

        for local_nodes in local_edges:

            global_nodes = element_nodes[local_nodes]
            edge_key = tuple(sorted(global_nodes))

            if edge_key in requested_edges:
                requested_edges[edge_key].append(
                    (element_id,local_nodes,global_nodes)
                )

    element_ids = []
    local_node_ids = []
    global_node_ids = []

    for owners in requested_edges.values():

        if len(owners) != 1:
            raise ValueError("A requested boundary edge does not have a unique "
                             "owning element. Check the curve-node map.")

        element_id,local_nodes,global_nodes = owners[0]

        element_ids.append(element_id)
        local_node_ids.append(local_nodes)
        global_node_ids.append(global_nodes)

    local_node_ids = np.asarray(local_node_ids,dtype=int)

    # DiAnOpt component-wise DOF ordering: all radial DOFs, all axial DOFs.
    local_dof_ids = np.concatenate([
        local_node_ids,
        local_node_ids+num_element_nodes
    ],axis=1)

    return {
        "element_ids": jnp.asarray(element_ids,dtype=int),
        "local_dof_ids": jnp.asarray(local_dof_ids,dtype=int),
        "global_node_ids": jnp.asarray(global_node_ids,dtype=int)
    }


# ==========================================================
# Axisymmetric Elastic-Support Edge Integration
# ==========================================================

def compute_axisymmetric_elastic_support(coords,boundary_data,
                                         spring_stiffness,
                                         reference_displacement=None):
    """Compute consistent edge matrices and loads for t = -k*(u-u_ref).

    coords: current mesh coordinates, shape (num_nodes,2), in (r,z).
    spring_stiffness: [k_r,k_z], in N/m^3 for SI coordinates.
    reference_displacement: optional (num_nodes,2) reference field, in m,
                            or constant [u_ref_r,u_ref_z]. Default is zero.

    Both spring coefficients must be nonnegative; ensure sufficient
    restraint to eliminate rigid modes. Three-point Gauss integration
    is used on each edge. The common 2*pi multiplier is omitted.
    """

    coords = jnp.asarray(coords)
    edge_nodes = boundary_data["global_node_ids"]
    edge_coords = coords[edge_nodes]
    num_edges,num_edge_nodes = edge_nodes.shape

    spring_stiffness = jnp.asarray(spring_stiffness,dtype=coords.dtype)
    if spring_stiffness.shape != (2,):
        raise ValueError("Specify radial and axial spring stiffness coefficients.")

    k_r,k_z = spring_stiffness

    # Precompute the one-dimensional quadrature and shape data.
    gauss_points,gauss_weights = np.polynomial.legendre.leggauss(3)
    gauss_points = jnp.asarray(gauss_points,dtype=coords.dtype)
    gauss_weights = jnp.asarray(gauss_weights,dtype=coords.dtype)

    if num_edge_nodes == 2:

        n = jnp.stack([
            0.5*(1.0-gauss_points),
            0.5*(1.0+gauss_points)
        ],axis=1)

        dn = jnp.broadcast_to(
            jnp.asarray([-0.5,0.5],dtype=coords.dtype),(3,2))

    elif num_edge_nodes == 3:

        n = jnp.stack([
            0.5*gauss_points*(gauss_points-1.0),
            1.0-gauss_points**2,
            0.5*gauss_points*(gauss_points+1.0)
        ],axis=1)

        dn = jnp.stack([
            gauss_points-0.5,
            -2.0*gauss_points,
            gauss_points+0.5
        ],axis=1)

    else:
        raise ValueError("Expected two-node or three-node boundary edges.")

    # Interpolate physical radius and boundary tangent at every Gauss point.
    radius = jnp.einsum("gi,ei->eg",n,edge_coords[:,:,0])
    tangent = jnp.einsum("gi,eid->egd",dn,edge_coords)
    jacobian = jnp.linalg.norm(tangent,axis=2)

    # Axisymmetric surface measure per radian: r*|dx/dxi|*w.
    integration_weight = radius*jacobian*gauss_weights[None,:]

    # Scalar consistent edge mass matrix: integral N^T N r ds.
    edge_mass = jnp.einsum("gi,eg,gj->eij",n,integration_weight,n)

    # Spring matrix with the same component-wise ordering as ELAXE.
    zero = jnp.zeros_like(edge_mass)
    upper = jnp.concatenate([k_r*edge_mass,zero],axis=2)
    lower = jnp.concatenate([zero,k_z*edge_mass],axis=2)
    edge_ke = jnp.concatenate([upper,lower],axis=1)

    # RHS contribution: K_s * U_ref. If the support datum is stationary,
    # U_ref = 0 and only the stiffness contribution is needed.
    if reference_displacement is None:

        edge_fe = jnp.zeros((num_edges,2*num_edge_nodes),dtype=coords.dtype)

    else:

        reference_displacement = jnp.asarray(reference_displacement,
                                              dtype=coords.dtype)

        if reference_displacement.shape == (2,):
            reference_displacement = jnp.broadcast_to(
                reference_displacement,coords.shape)

        if reference_displacement.shape != coords.shape:
            raise ValueError("Invalid shape of reference displacement.")

        edge_reference = reference_displacement[edge_nodes]
        reference_dofs = jnp.concatenate([
            edge_reference[:,:,0],
            edge_reference[:,:,1]
        ],axis=1)

        edge_fe = jnp.einsum("eij,ej->ei",edge_ke,reference_dofs)

    return edge_ke,edge_fe


# ==========================================================
# Add Boundary Contributions to the Owning Element Arrays
# ==========================================================

def add_boundary_contributions(ke,fe,boundary_data,edge_ke,edge_fe):
    """Scatter each edge contribution into its existing element matrix.

    No new global nonzero entries or degrees of freedom are introduced.
    Reuse the ordinary sparse assembly after calling this function.
    """

    element_ids = boundary_data["element_ids"]
    local_dofs = boundary_data["local_dof_ids"]

    ke = ke.at[
        element_ids[:,None,None],
        local_dofs[:,:,None],
        local_dofs[:,None,:]
    ].add(edge_ke)

    fe = fe.at[element_ids[:,None],local_dofs].add(edge_fe)

    return ke,fe


# ==========================================================
# Evaluate Elastic-Support Reactions
# ==========================================================

def compute_elastic_support_reactions(solution,displacement_dofs,
                                      boundary_data,edge_ke,edge_fe):
    """Return the radial and axial integrated support reactions in N.

    For a meridional model these are 2*pi times the integrated edge forces
    F_s - K_s U; the radial value is a scalar circumferential integral,
    not a net Cartesian force.
    """

    solution = jnp.asarray(solution)
    displacement_dofs = jnp.asarray(displacement_dofs)
    edge_nodes = boundary_data["global_node_ids"]
    num_edge_nodes = edge_nodes.shape[1]

    radial_dofs = displacement_dofs[0,edge_nodes]
    axial_dofs = displacement_dofs[1,edge_nodes]

    edge_dofs = jnp.concatenate([radial_dofs,axial_dofs],axis=1)
    edge_displacement = solution[edge_dofs]

    edge_reaction = edge_fe-jnp.einsum("eij,ej->ei",edge_ke,edge_displacement)

    radial_reaction = 2.0*jnp.pi*jnp.sum(edge_reaction[:,:num_edge_nodes])
    axial_reaction = 2.0*jnp.pi*jnp.sum(edge_reaction[:,num_edge_nodes:])

    return radial_reaction,axial_reaction
