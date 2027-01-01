
import numpy as np
from .geometry import evaluate_transfinite_patch
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon

def generate_parametric_nodes(num_subdivisions, nodes_per_element, bias):

    if nodes_per_element not in (4, 9):
        raise ValueError('Only Q4 and Q9 elements are supported.')

    if not np.isfinite(bias):
        raise ValueError('Bias must be finite.')

    uniform_coords = np.linspace(0.0, 1.0, num_subdivisions + 1)

    # Generate the parametric coordinates of the corner nodes
    if np.isclose(bias, 0.0):
        corner_coords = uniform_coords
    elif bias > 0.0:
        corner_coords = np.expm1(-bias * uniform_coords) / np.expm1(-bias)
    else:
        corner_coords = 1.0 - np.expm1(bias * (1.0 - uniform_coords)) / np.expm1(bias)

    # For Q4 elements, only the corner nodes are required
    if nodes_per_element == 4:
        parametric_nodes = corner_coords
    # For Q9 elements, introduce the intermediate nodes
    else:
        parametric_nodes = np.zeros(2 * num_subdivisions + 1)
        parametric_nodes[0::2] = corner_coords
        parametric_nodes[1::2] = 0.5 * (corner_coords[:-1] + corner_coords[1:])

    # Check for repeated parametric nodes due to excessive bias
    if np.any(np.diff(parametric_nodes) <= 0.0):
        raise ValueError('Bias is too large: repeated parametric nodes.')

    return parametric_nodes

def mesh_patch(patch_id, patch_conn, evaluate_curves, evaluate_points,
               curve_conn, design_variables, fixed_parameters,
               num_subdivisions_array = np.array([10,10]),
               nodes_per_element = 4,
               bias_array = np.array([0.0,0.0,0.0,0.0])):

    # Reminder: order of curves in patch_conn and biases in bias_array
    # is {c0(s), c1(s), d0(t), d1(t)}

    # 1. Process the input data
    # =========================

    if nodes_per_element not in (4, 9):
        raise ValueError('Only Q4 and Q9 elements are supported.')

    num_subdivisions_s, num_subdivisions_t = num_subdivisions_array

    if (not np.all(np.isfinite(num_subdivisions_array)) or
        num_subdivisions_s < 1 or num_subdivisions_t < 1 or
        int(num_subdivisions_s) != num_subdivisions_s or
        int(num_subdivisions_t) != num_subdivisions_t):
        raise ValueError('Subdivisions must be positive integers.')

    num_subdivisions_s = int(num_subdivisions_s)
    num_subdivisions_t = int(num_subdivisions_t)

    if np.shape(bias_array) != (4,):
        raise ValueError('bias_array must contain four edge biases.')

    bias_c0, bias_c1, bias_d0, bias_d1 = bias_array

    c0_id, c1_id, d0_id, d1_id = patch_conn[patch_id]

    point_array = evaluate_points(design_variables, fixed_parameters)

    # 2. Generate the parametric nodal distributions on the edges
    # ===========================================================
    s_c0 = generate_parametric_nodes(num_subdivisions_s, nodes_per_element, bias_c0)
    s_c1 = generate_parametric_nodes(num_subdivisions_s, nodes_per_element, bias_c1)
    t_d0 = generate_parametric_nodes(num_subdivisions_t, nodes_per_element, bias_d0)
    t_d1 = generate_parametric_nodes(num_subdivisions_t, nodes_per_element, bias_d1)

    num_nodes_s = len(s_c0)
    num_nodes_t = len(t_d0)

    num_nodes = num_nodes_s * num_nodes_t
    num_elements = num_subdivisions_s * num_subdivisions_t


    # 3. Generate the parametric nodal coordinates
    # ============================================

    # Auxiliary uniformly distributed parametric coordinates
    u_nodes = np.linspace(0.0, 1.0, num_nodes_s)
    v_nodes = np.linspace(0.0, 1.0, num_nodes_t)

    # Patch-local node numbering
    node_grid = np.arange(num_nodes).reshape(num_nodes_t, num_nodes_s)

    parametric_coords = np.zeros((num_nodes, 2))

    for j in range(num_nodes_t):
        for i in range(num_nodes_s):

            u = u_nodes[i]
            v = v_nodes[j]

            # Linearly blend the opposing edge distributions
            s = (1.0 - v) * s_c0[i] + v * s_c1[i]
            t = (1.0 - u) * t_d0[j] + u * t_d1[j]

            node_id = node_grid[j, i]

            parametric_coords[node_id, :] = [s, t]

    # 4. Generate the element connectivity matrix
    # ===========================================

    elem_conn = np.zeros((num_elements, nodes_per_element), dtype=int)

    if nodes_per_element == 4:
        step = 1
    else:
        step = 2

    elem_id = 0

    for j in range(num_subdivisions_t):
        for i in range(num_subdivisions_s):

            row = j * step
            col = i * step

            # Corner nodes (common to Q4 and Q9 elements)
            elem_conn[elem_id, 0] = node_grid[row, col]
            elem_conn[elem_id, 1] = node_grid[row, col + step]
            elem_conn[elem_id, 2] = node_grid[row + step, col + step]
            elem_conn[elem_id, 3] = node_grid[row + step, col]

            # Additional nodes for Q9 elements
            if nodes_per_element == 9:
                elem_conn[elem_id, 4] = node_grid[row, col + 1]
                elem_conn[elem_id, 5] = node_grid[row + 1, col + 2]
                elem_conn[elem_id, 6] = node_grid[row + 2, col + 1]
                elem_conn[elem_id, 7] = node_grid[row + 1, col]
                elem_conn[elem_id, 8] = node_grid[row + 1, col + 1]

            # Check the validity of the element in parametric space
            p0, p1, p2, p3 = parametric_coords[elem_conn[elem_id, :4]]

            bottom = p1 - p0
            top = p2 - p3
            left = p3 - p0
            right = p2 - p1

            for s_tangent in (bottom, top):
                for t_tangent in (left, right):

                    det_j = (s_tangent[0] * t_tangent[1]
                             - s_tangent[1] * t_tangent[0])

                    if det_j <= 0.0:
                        raise ValueError(
                            f'Invalid bias: folded parametric element {elem_id}.')

            elem_id += 1

    # 5. Generate the physical nodal coordinates
    # ==========================================

    glrz = np.zeros((num_nodes, 2))
    for node_id in range(num_nodes):
        s, t = parametric_coords[node_id]
        glrz[node_id, :] = evaluate_transfinite_patch(
                                s, t,
                                c0_id, c1_id, d0_id, d1_id,
                                evaluate_curves, point_array, curve_conn,
                                design_variables, fixed_parameters)


    # 6. Extract the nodes located on the patch edges
    # ===============================================
    max_edge_nodes = max(num_nodes_s, num_nodes_t)
    edge_nodes = np.full((4, max_edge_nodes), -1, dtype=int)

    # c0: Bottom edge (s = 0 to 1)
    edge_nodes[0, :num_nodes_s] = node_grid[0, :]
    # c1: Top edge (s = 0 to 1)
    edge_nodes[1, :num_nodes_s] = node_grid[-1, :]
    # d0: Left edge (t = 0 to 1)
    edge_nodes[2, :num_nodes_t] = node_grid[:, 0]
    # d1: Right edge (t = 0 to 1)
    edge_nodes[3, :num_nodes_t] = node_grid[:, -1]


    print(f'PATCH MESHING COMPLETE: PATCH {patch_id}')
    print(f'Element type          : Q{nodes_per_element}')
    print(f'Subdivisions along s  : {num_subdivisions_s}')
    print(f'Subdivisions along t  : {num_subdivisions_t}')
    print(f'Number of nodes       : {glrz.shape[0]}')
    print(f'Number of elements    : {elem_conn.shape[0]}')
    print('.' * 50)
    mesh_data = {'elem_conn': elem_conn, 'glrz': glrz, 'edge_nodes': edge_nodes,
                 'edge_params': [s_c0, s_c1, t_d0, t_d1]}


    return mesh_data



def merge_meshes(meshes_to_merge, patch_conn,
                 stitched_edges, prop_assignment_list):


    # Process and validate the input data
    # ===================================

    num_patches = len(meshes_to_merge)
    if num_patches == 0:
        raise ValueError('At least one patch mesh is required.')

    if np.shape(patch_conn) != (num_patches, 4):
        raise ValueError('patch_conn must contain four curves per patch.')

    prop_assignment_list = np.asarray(prop_assignment_list)

    if (prop_assignment_list.shape != (num_patches,) or
        not np.issubdtype(prop_assignment_list.dtype, np.integer) or
        np.any(prop_assignment_list < 0)):
        raise ValueError('Provide one nonnegative integer property ID per patch.')

    nodes_per_element = meshes_to_merge[0]['elem_conn'].shape[1]

    if nodes_per_element not in (4, 9):
        raise ValueError('Only Q4 and Q9 elements are supported.')

    # Identify the patches and local edges associated with each curve
    curve_to_edges = {}

    for patch_id in range(num_patches):

        if meshes_to_merge[patch_id]['elem_conn'].shape[1] != nodes_per_element:
            raise ValueError('All patches must have the same element type.')

        for edge_id in range(4):

            curve_id = patch_conn[patch_id][edge_id]

            if curve_id not in curve_to_edges:
                curve_to_edges[curve_id] = []

            curve_to_edges[curve_id].append((patch_id, edge_id))


    # SWEEP 0: Preliminary sequential node numbering
    # ==============================================

    sweep_0 = []
    glrz_list = []
    node_offset = 0

    for mesh in meshes_to_merge:
        num_nodes = mesh['glrz'].shape[0]
        temporary_ids = np.arange(node_offset, node_offset + num_nodes)

        sweep_0.append(temporary_ids)
        glrz_list.append(mesh['glrz'])
        node_offset += num_nodes

    # Collect the coordinates of all nodes before merging

    glrz_unmerged = np.concatenate(glrz_list, axis=0)

    # Initialize the temporary node identities

    temporary_node_ids = np.arange(node_offset)

    # SWEEP 1: Sequentially process the stitches
    # ==========================================
    for curve_id in stitched_edges:
        edge_pair = curve_to_edges.get(curve_id, [])
        if len(edge_pair) != 2 or edge_pair[0][0] == edge_pair[1][0]:
            raise ValueError(
                f'Curve {curve_id} must belong to two distinct patches.')

        patch_a, edge_a = edge_pair[0]
        patch_b, edge_b = edge_pair[1]
        mesh_a = meshes_to_merge[patch_a]
        mesh_b = meshes_to_merge[patch_b]

        # Extract the local node IDs along the common curve
        nodes_a = mesh_a['edge_nodes'][edge_a]
        nodes_b = mesh_b['edge_nodes'][edge_b]

        # Remove padding entries
        nodes_a = nodes_a[nodes_a != -1]
        nodes_b = nodes_b[nodes_b != -1]

        # Check subdivision compatibility
        if len(nodes_a) != len(nodes_b):
            raise ValueError(
                f'Incompatible subdivisions on curve {curve_id}.')

        # Check bias compatibility if edge parameters are available
        if 'edge_params' in mesh_a and 'edge_params' in mesh_b:
            params_a = mesh_a['edge_params'][edge_a]
            params_b = mesh_b['edge_params'][edge_b]
            if not np.allclose(params_a, params_b,
                               rtol=0.0, atol=1e-12):
                raise ValueError(
                    f'Incompatible bias on curve {curve_id}.')

        # Obtain the preliminary node identities from Sweep 0
        ids_a = sweep_0[patch_a][nodes_a]
        ids_b = sweep_0[patch_b][nodes_b]

        # Process corresponding node pairs
        for id_a, id_b in zip(ids_a, ids_b):

            # Obtain the currently surviving identities
            current_a = temporary_node_ids[id_a]
            current_b = temporary_node_ids[id_b]

            # Designate master and slave identities
            master_id = min(current_a, current_b)
            slave_id = max(current_a, current_b)

            # Replace all occurrences of the slave identity
            if master_id != slave_id:
                temporary_node_ids[temporary_node_ids == slave_id] = master_id


    # SWEEP 2: Establish the final global node numbering
    # ==================================================

    surviving_ids, final_node_ids = np.unique(temporary_node_ids, return_inverse=True)

    # Collect the coordinates of the surviving nodes
    glrz = glrz_unmerged[surviving_ids]

    local_to_global = []
    elem_conn_list = []
    elem_prop_ids_list = []

    for patch_id in range(num_patches):

        mesh = meshes_to_merge[patch_id]

        # Establish the final local-to-global node map
        node_map = final_node_ids[sweep_0[patch_id]]

        local_to_global.append(node_map)

        # Transform the local element connectivity
        patch_elem_conn = node_map[mesh['elem_conn']]

        elem_conn_list.append(patch_elem_conn)

        # Assign property IDs to the elements of the patch
        num_elements = mesh['elem_conn'].shape[0]
        patch_prop_ids = np.full(num_elements, prop_assignment_list[patch_id], dtype=int)

        elem_prop_ids_list.append(patch_prop_ids)

    # Assemble the global element connectivity and property IDs
    elem_conn = np.concatenate(elem_conn_list, axis=0)
    elem_prop_ids = np.concatenate(elem_prop_ids_list)

    # Establish the curve-to-global-node associations
    # ===============================================

    curve_nodes = {}
    for curve_id, patch_edges in curve_to_edges.items():
        curve_nodes[curve_id] = {}
        for patch_id, edge_id in patch_edges:
            local_nodes = meshes_to_merge[patch_id]['edge_nodes'][edge_id]
            local_nodes = local_nodes[local_nodes != -1]
            global_nodes = local_to_global[patch_id][local_nodes]
            curve_nodes[curve_id][patch_id] = global_nodes


    # Collect the global mesh data
    # ============================
    mesh_data = {'elem_conn': elem_conn, 'glrz': glrz, 'elem_prop_ids': elem_prop_ids,
                 'local_to_global': local_to_global, 'curve_nodes': curve_nodes}

    # Store the patch ID associated with each global element
    mesh_data["elem_patch_ids"] = np.repeat(
        np.arange(num_patches),
        [mesh["elem_conn"].shape[0] for mesh in meshes_to_merge]
    )

    print('\n' + '=' * 50)
    print('GLOBAL MESH ASSEMBLY COMPLETE')
    print('=' * 50)
    print(f'Element type          : Q{nodes_per_element}')
    print(f'Number of patches     : {num_patches}')
    print(f'Number of stitches    : {len(stitched_edges)}')
    print(f'Nodes before merging  : {glrz_unmerged.shape[0]}')
    print(f'Nodes after merging   : {glrz.shape[0]}')
    print(f'Nodes eliminated      : {glrz_unmerged.shape[0] - glrz.shape[0]}')
    print(f'Number of elements    : {elem_conn.shape[0]}')

    # Summary of element property assignments

    unique_prop_ids, prop_counts = np.unique(elem_prop_ids, return_counts=True)

    print('\n' + '=' * 50)
    print('ELEMENT PROPERTY DISTRIBUTION')
    print('=' * 50)
    print(f'{"Property ID":<25}{"Number of elements":>25}')
    for prop_id, prop_count in zip(unique_prop_ids, prop_counts):
        print(f'{prop_id:<25}{prop_count:>25}')

    print('.' * 50)
    print(f'{"Total":<25}{elem_conn.shape[0]:>25}')

    return mesh_data


def extract_subdomain_mesh(global_mesh,patch_ids):

    patch_ids = np.asarray(patch_ids,dtype=int)

    # ========================================================
    # 1. IDENTIFY THE ELEMENTS BELONGING TO THE SUBDOMAIN
    # ========================================================

    global_elem_conn = global_mesh["elem_conn"]
    global_glrz = global_mesh["glrz"]
    global_prop_ids = global_mesh["elem_prop_ids"]
    global_patch_ids = global_mesh["elem_patch_ids"]

    if patch_ids.size == 0:
        raise ValueError("No patches specified.")

    if not np.all(np.isin(patch_ids,global_patch_ids)):
        raise ValueError("Invalid patch IDs.")

    # Identify the selected global elements
    element_mask = np.isin(global_patch_ids,patch_ids)
    selected_elements = np.flatnonzero(element_mask)

    # Extract their connectivity
    elem_conn = global_elem_conn[selected_elements]


    # ========================================================
    # 2. ESTABLISH THE SUBDOMAIN NODE NUMBERING
    # ========================================================

    # Identify the global nodes participating in the subdomain
    subdomain_to_global = np.unique(elem_conn)

    # Establish the reverse mapping
    global_to_subdomain = np.full(len(global_glrz),-1,dtype=int)

    for node_id in range(len(subdomain_to_global)):

        global_node_id = subdomain_to_global[node_id]
        global_to_subdomain[global_node_id] = node_id

    # Extract nodal coordinates
    glrz = global_glrz[subdomain_to_global]

    # Convert element connectivity to subdomain node numbering
    elem_conn = global_to_subdomain[elem_conn]

    # Extract element property and patch IDs
    elem_prop_ids = global_prop_ids[selected_elements]
    elem_patch_ids = global_patch_ids[selected_elements]


    # ========================================================
    # 3. ESTABLISH THE CURVE-TO-NODE ASSOCIATIONS
    # ========================================================

    curve_nodes = {}

    for curve_id,patch_nodes in global_mesh["curve_nodes"].items():

        subdomain_patch_nodes = {}

        for patch_id,global_nodes in patch_nodes.items():

            if patch_id in patch_ids:

                subdomain_nodes = global_to_subdomain[global_nodes]

                subdomain_patch_nodes[patch_id] = subdomain_nodes

        if len(subdomain_patch_nodes) > 0:

            curve_nodes[curve_id] = subdomain_patch_nodes


    # ========================================================
    # 4. ESTABLISH THE PATCH-LOCAL-TO-SUBDOMAIN NODE MAPS
    # ========================================================

    local_to_global = []

    for patch_id,node_map in enumerate(global_mesh["local_to_global"]):

        if patch_id in patch_ids:

            local_to_global.append(global_to_subdomain[node_map])

        else:

            local_to_global.append(np.empty(0,dtype=int))


    # ========================================================
    # 5. COLLECT THE SUBDOMAIN MESH DATA
    # ========================================================

    mesh_data = {
        "elem_conn": elem_conn,
        "glrz": glrz,
        "elem_prop_ids": elem_prop_ids,
        "elem_patch_ids": elem_patch_ids,
        "local_to_global": local_to_global,
        "curve_nodes": curve_nodes,
        "subdomain_to_global": subdomain_to_global,
        "global_to_subdomain": global_to_subdomain,
        "subdomain_to_global_elements": selected_elements
    }


    # ========================================================
    # 6. PRINT THE SUBDOMAIN MESH SUMMARY
    # ========================================================

    print("\n" + "="*50)
    print("SUBDOMAIN MESH EXTRACTION COMPLETE")
    print("="*50)
    print(f"Number of patches  : {len(np.unique(elem_patch_ids))}")
    print(f"Number of nodes    : {glrz.shape[0]}")
    print(f"Number of elements : {elem_conn.shape[0]}")
    print("."*50)

    return mesh_data

def extract_pressure_mesh(velocity_mesh):

    elem_conn_v = velocity_mesh['elem_conn']
    glrz_v = velocity_mesh['glrz']
    curve_nodes_v = velocity_mesh['curve_nodes']

    # 1. Verify that the supplied mesh comprises Q9 elements
    # ======================================================

    if elem_conn_v.shape[1] != 9:
        raise ValueError('Pressure mesh extraction requires a Q9 mesh.')

    # 2. Extract the corner nodes of the Q9 elements
    # ==============================================
    corner_conn = elem_conn_v[:, :4]

    # Collect the unique corner node IDs and establish
    # a continuous numbering for the pressure nodes
    pressure_to_velocity, inverse_map = np.unique(corner_conn.flatten(),return_inverse=True)
    elem_conn_p = inverse_map.reshape(corner_conn.shape)

    # 3. Extract the pressure nodal coordinates
    # =========================================
    glrz_p = glrz_v[pressure_to_velocity, :]
    num_velocity_nodes = glrz_v.shape[0]
    num_pressure_nodes = glrz_p.shape[0]

    # 4. Establish the velocity-to-pressure node map
    # ==============================================
    velocity_to_pressure = np.full(num_velocity_nodes, -1, dtype=int)
    for pressure_node_id in range(num_pressure_nodes):
        velocity_node_id = pressure_to_velocity[pressure_node_id]
        velocity_to_pressure[velocity_node_id] = pressure_node_id


    # 5. Establish the curve-to-pressure-node associations
    # ====================================================
    curve_nodes_p = {}
    for curve_id, patch_nodes in curve_nodes_v.items():
        curve_nodes_p[curve_id] = {}
        for patch_id, velocity_nodes in patch_nodes.items():
            pressure_nodes = velocity_to_pressure[velocity_nodes]
            # Remove nodes that do not participate in pressure interpolation
            pressure_nodes = pressure_nodes[pressure_nodes != -1]
            curve_nodes_p[curve_id][patch_id] = pressure_nodes

    # 6. Collect the pressure mesh data
    # =================================
    pressure_mesh = {'elem_conn': elem_conn_p, 'glrz': glrz_p,
                     'pressure_to_velocity': pressure_to_velocity,
                     'velocity_to_pressure': velocity_to_pressure,
                     'curve_nodes': curve_nodes_p}

    # 7. Print the pressure mesh summary
    # ==================================
    print('\n PRESSURE MESH EXTRACTION COMPLETE')
    print('=' * 50)
    print('Velocity element type : Q9')
    print('Pressure element type : Q4')
    print(f'Number of elements    : {elem_conn_p.shape[0]}')
    print(f'Velocity nodes        : {num_velocity_nodes}')
    print(f'Pressure nodes        : {num_pressure_nodes}')
    print('.' * 50)

    return pressure_mesh

def get_curve_nodes(mesh_data,curve_ids):
    node_ids = []
    for curve_id in curve_ids:
        patch_nodes = mesh_data["curve_nodes"][curve_id]
        for patch_id,nodes in patch_nodes.items():
            node_ids.extend(nodes)
    node_ids = np.unique(np.asarray(node_ids,dtype=int))
    return node_ids


def plot_mesh(mesh_data, show_node_labels=False, show_elem_labels=False):

    glrz = np.asarray(mesh_data['glrz'])
    elem_conn = np.asarray(mesh_data['elem_conn'])

    num_nodes = glrz.shape[0]
    num_elements = elem_conn.shape[0]
    nodes_per_element = elem_conn.shape[1]

    fig, ax = plt.subplots(figsize=(10, 8))
    # Establish the plotting order of element boundary nodes
    if nodes_per_element == 4:
        plot_order = [0, 1, 2, 3]

    elif nodes_per_element == 9:
        plot_order = [0, 4, 1, 5, 2, 6, 3, 7]

    else:
        raise ValueError('Only Q4 and Q9 elements are supported.')

    # Plot the elements

    for elem_id in range(num_elements):

        element_nodes = elem_conn[elem_id]
        boundary_nodes = element_nodes[plot_order]
        element_coords = glrz[boundary_nodes, :]

        polygon = Polygon(element_coords,
                          closed=True,
                          facecolor='lightblue',
                          edgecolor='black',
                          linewidth=0.75,
                          alpha=0.5)

        ax.add_patch(polygon)

        # Plot element labels

        if show_elem_labels:

            if nodes_per_element == 9:
                element_center = glrz[element_nodes[8]]
            else:
                element_center = element_coords.mean(axis=0)

            ax.text(element_center[0], element_center[1],
                    str(elem_id),
                    horizontalalignment='center',
                    verticalalignment='center',
                    fontsize=8,
                    color='red')

    # Plot the nodes

    #ax.plot(glrz[:, 0], glrz[:, 1], 'o',
    #        color='blue', markersize=2)

    # Plot node labels
    if show_node_labels:
        for node_id in range(num_nodes):
            r, z = glrz[node_id]
            ax.text(r, z, str(node_id),
                    horizontalalignment='left',
                    verticalalignment='bottom',
                    fontsize=8)

    # Format the plot
    ax.set_xlabel('Radial coordinate, r')
    ax.set_ylabel('Axial coordinate, z')
    ax.set_title('DiAnOpt Mesh')
    ax.autoscale_view()
    ax.set_aspect('equal', adjustable='box')
    ax.margins(0.05)
    ax.grid(False)
    plt.tight_layout()
    plt.show()

    return fig, ax