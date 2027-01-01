"""Generate the reference Q9 and Q2-Q1 meshes for the TWD CHT problem.

Run this script only after changing the geometry, patch subdivisions, bias,
or material/region assignments. The companion run_cht_stress_elastic.py
uses the saved mesh.
"""
from pathlib import Path
import json
import time
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np
from DiAnOpt import geometry as gm
from DiAnOpt import mesh as msh
from DiAnOpt import fengine as fe


PROBLEM_DIR = Path(__file__).resolve().parent
MESH_FILE = PROBLEM_DIR / "TWD_Mesh.npz"
MESH_FORMAT_VERSION = 1


def evaluate_points(design_variables,fixed_parameters):

    L2,L3,L4,L5,L8,L9,L10,L11,L12,L13,L14 = design_variables
    L1,L6,L7,r_shaft,start_weight,end_weight = fixed_parameters

    # Curve construction parameters
    alpha_16 = 0.5
    alpha_24 = 0.5

    # ========================================================
    # PRIMARY GEOMETRIC POINTS
    # ========================================================

    # Inclination of the web centerline
    theta = jnp.arctan2(L11-L9,L2-L3)

    # Hub points
    p31 = jnp.array([L5,L10])
    p32 = jnp.array([L5+L4,L10])
    p39 = jnp.array([L5,L10+L13])
    p40 = jnp.array([L5+L4,L10+L13])

    # Web centerline points
    p20 = jnp.array([L2,L9])
    p37 = jnp.array([L3,L11])

    # Unit normal to the web centerline
    normal = jnp.array([jnp.sin(theta),jnp.cos(theta)])

    # Web corner points
    p15 = p20 - (L8/2.0)*normal
    p23 = p20 + (L8/2.0)*normal

    p33 = p37 - (L12/2.0)*normal
    p41 = p37 + (L12/2.0)*normal

    # Circular arc parameters
    m = (p33[1]-p15[1])/(p33[0]-p15[0])

    R = p15[1]*jnp.sqrt(1.0+m**2)
    x_c = p15[0] + m*p15[1]

    center_point = jnp.array([x_c,0.0])

    # Coordinates of Point 17
    x17 = x_c + jnp.sqrt(R**2-L7**2)
    y17 = L7

    p17 = jnp.array([x17,y17])

    # Rim points
    p19 = jnp.array([L1,L7])
    p25 = jnp.array([L1,L6])


    # ========================================================
    # INTERMEDIATE POINTS IN THE DISK RIM
    # ========================================================

    # Point 16: splitting the parent circular arc
    p16 = gm.evaluate_circular_arc(alpha_16,
                                       p15,p17,center_point)

    # Points 18 and 22: midpoint rule
    p18 = (p17+p19)/2.0
    p22 = (p19+p25)/2.0

    # Point 24: splitting the parent cubic Hermite curve
    # Parent curve extends from Point 25 to Point 23

    start_tangent = jnp.array([-1.0,0.0])

    end_tangent = p41-p23
    end_tangent = end_tangent/jnp.linalg.norm(end_tangent)

    p24 = gm.evaluate_cubic_hermite(alpha_24,p25,p23,
                                        start_tangent,end_tangent,
                                        start_weight,end_weight)

    # Point 21: local Laplacian smoothing
    p21 = (p16+p18+p20+p22+p24)/5.0


    # ========================================================
    # POINTS ON THE SYMMETRY LINE
    # ========================================================

    p1 = jnp.array([r_shaft,0.0])
    p2 = jnp.array([p31[0],0.0])
    p3 = jnp.array([p32[0],0.0])
    p4 = jnp.array([p33[0],0.0])

    p5 = jnp.array([p15[0],0.0])
    p6 = jnp.array([p16[0],0.0])
    p7 = jnp.array([p17[0],0.0])
    p8 = jnp.array([p18[0],0.0])
    p9 = jnp.array([p19[0],0.0])


    # ========================================================
    # INTERMEDIATE POINTS IN THE FLUID DOMAIN
    # ========================================================

    p10 = (p5+p15)/2.0
    p11 = (p6+p16)/2.0
    p12 = (p7+p17)/2.0
    p13 = (p8+p18)/2.0
    p14 = (p9+p19)/2.0

    # Axial dimension of the spacer (Patch 21)
    p27 = jnp.array([p31[0],p31[1]-L14])
    p28 = jnp.array([p32[0],p32[1]-L14])
    p29 = (p4+p33)/2.0


    # ========================================================
    # INTERMEDIATE POINTS IN THE DISK HUB
    # ========================================================

    p35 = (p31+p39)/2.0
    p36 = (p32+p40)/2.0


    # ========================================================
    # POINTS ON THE SHAFT
    # ========================================================

    p26 = jnp.array([r_shaft,p27[1]])
    p30 = jnp.array([r_shaft,p31[1]])
    p34 = jnp.array([r_shaft,p35[1]])
    p38 = jnp.array([r_shaft,p39[1]])


    # ========================================================
    # ASSEMBLE THE POINT ARRAY
    # ========================================================

    points = jnp.stack([
        p1,  p2,  p3,  p4,  p5,
        p6,  p7,  p8,  p9,  p10,
        p11, p12, p13, p14, p15,
        p16, p17, p18, p19, p20,
        p21, p22, p23, p24, p25,
        p26, p27, p28, p29, p30,
        p31, p32, p33, p34, p35,
        p36, p37, p38, p39, p40,
        p41
    ])

    return points

def evaluate_curves(t,curve_id,point_array,curve_conn,
                    design_variables,fixed_parameters):

    L1,L6,L7,r_shaft,start_weight,end_weight = fixed_parameters

    # One-based curve number (consistent with the sketch)
    curve_number = curve_id + 1

    # Endpoints of the current curve
    start_point = point_array[curve_conn[curve_id,0]]
    end_point = point_array[curve_conn[curve_id,1]]

    # Curve construction parameters
    alpha_16 = 0.5
    alpha_24 = 0.5


    # ========================================================
    # CIRCULAR ARCS (CURVES 24 AND 29)
    # ========================================================

    if curve_number in [24,29]:

        p15 = point_array[15-1]
        p17 = point_array[17-1]
        p33 = point_array[33-1]

        # Center of the parent circular arc
        m = (p33[1]-p15[1])/(p33[0]-p15[0])
        x_c = p15[0] + m*p15[1]

        center_point = jnp.array([x_c,0.0])

        # Map local parameter to parent parameter
        if curve_number == 29:
            parent_param = alpha_16*t

        else:
            parent_param = alpha_16 + (1.0-alpha_16)*t

        c = gm.evaluate_circular_arc(parent_param,
                                           p15,p17,center_point)


    # ========================================================
    # CUBIC HERMITE CURVES AT THE RIM (CURVES 31 AND 32)
    # ========================================================

    elif curve_number in [31,32]:

        p23 = point_array[23-1]
        p25 = point_array[25-1]
        p41 = point_array[41-1]

        # Unit tangent vectors of the parent curve
        start_tangent = jnp.array([-1.0,0.0])

        end_tangent = p41-p23
        end_tangent = end_tangent/jnp.linalg.norm(end_tangent)

        # Map local parameter to parent parameter
        if curve_number == 31:
            parent_param = 1.0-(1.0-alpha_24)*t

        else:
            parent_param = alpha_24*(1.0-t)

        c = gm.evaluate_cubic_hermite(parent_param,
                                            p25,p23,
                                            start_tangent,end_tangent,
                                            start_weight,end_weight)


    # ========================================================
    # CUBIC HERMITE CURVE AT THE INNER HUB (CURVE 41)
    # ========================================================

    elif curve_number == 41:

        p15 = point_array[15-1]
        p33 = point_array[33-1]

        # Unit tangent vectors
        start_tangent = jnp.array([1.0,0.0])

        end_tangent = p15-p33
        end_tangent = end_tangent/jnp.linalg.norm(end_tangent)

        c = gm.evaluate_cubic_hermite(t,
                                            start_point,end_point,
                                            start_tangent,end_tangent,
                                            start_weight,end_weight)


    # ========================================================
    # CUBIC HERMITE CURVE AT THE OUTER HUB (CURVE 43)
    # ========================================================

    elif curve_number == 43:

        p23 = point_array[23-1]
        p41 = point_array[41-1]

        # Unit tangent vectors
        start_tangent = jnp.array([1.0,0.0])

        end_tangent = p23-p41
        end_tangent = end_tangent/jnp.linalg.norm(end_tangent)

        c = gm.evaluate_cubic_hermite(t,
                                            start_point,end_point,
                                            start_tangent,end_tangent,
                                            start_weight,end_weight)


    # ========================================================
    # STRAIGHT LINE ENTITIES
    # ========================================================

    else:

        c = gm.evaluate_line(t,start_point,end_point)


    return c

# ============================================================
# GEOMETRIC PARAMETERS
# ============================================================

# Original geometry dimensions and Hermite weights are interpreted as cm.
# Convert all length parameters to SI units before meshing.
length_scale = 0.01

L1  = 17.0
L2  = 15.0
L3  = 5.0
L4  = 1.5
L5  = 1.0
L6  = 2.0
L7  = 0.5
L8  = 1.0
L9  = 1.4
L10 = 2.0
L11 = 4.0
L12 = 2.0
L13 = 4.0
L14 = 1.0  # Axial dimension of the spacer (0 < L14 < L10)

# Design variables and fixed parameters
r_shaft = 0.1

# Global Hermite tangent scaling weights
start_weight = 2.0
end_weight = 2.0

design_variables = jnp.array([L2,L3,L4,L5,L8,L9,
                              L10,L11,L12,L13,L14])*length_scale

fixed_parameters = jnp.array([L1,L6,L7,r_shaft,
                              start_weight,end_weight])*length_scale


curve_conn = np.array([
    [8,9],      # Curve 1
    [13,14],    # Curve 2
    [18,19],    # Curve 3
    [21,22],    # Curve 4
    [21,24],    # Curve 5
    [20,23],    # Curve 6
    [7,8],      # Curve 7
    [12,13],    # Curve 8
    [17,18],    # Curve 9
    [16,21],    # Curve 10
    [15,20],    # Curve 11
    [5,10],     # Curve 12
    [6,11],     # Curve 13
    [7,12],     # Curve 14
    [8,13],     # Curve 15
    [9,14],     # Curve 16
    [10,15],    # Curve 17
    [11,16],    # Curve 18
    [12,17],    # Curve 19
    [13,18],    # Curve 20
    [14,19],    # Curve 21
    [6,7],      # Curve 22
    [11,12],    # Curve 23
    [16,17],    # Curve 24 - Circular arc
    [21,18],    # Curve 25
    [22,19],    # Curve 26
    [5,6],      # Curve 27
    [10,11],    # Curve 28
    [15,16],    # Curve 29 - Circular arc
    [20,21],    # Curve 30
    [23,24],    # Curve 31 - Cubic Hermite
    [24,25],    # Curve 32 - Cubic Hermite
    [22,25],    # Curve 33
    [4,5],      # Curve 34
    [29,10],    # Curve 35
    [33,15],    # Curve 36
    [37,20],    # Curve 37
    [41,23],    # Curve 38
    [3,4],      # Curve 39
    [28,29],    # Curve 40
    [32,33],    # Curve 41 - Cubic Hermite
    [36,37],    # Curve 42
    [40,41],    # Curve 43 - Cubic Hermite
    [2,3],      # Curve 44
    [27,28],    # Curve 45
    [31,32],    # Curve 46
    [35,36],    # Curve 47
    [39,40],    # Curve 48
    [1,2],      # Curve 49
    [26,27],    # Curve 50
    [30,31],    # Curve 51
    [34,35],    # Curve 52
    [38,39],    # Curve 53
    [1,26],     # Curve 54
    [2,27],     # Curve 55
    [3,28],     # Curve 56
    [4,29],     # Curve 57
    [26,30],    # Curve 58
    [27,31],    # Curve 59
    [28,32],    # Curve 60
    [29,33],    # Curve 61
    [30,34],    # Curve 62
    [31,35],    # Curve 63
    [32,36],    # Curve 64
    [33,37],    # Curve 65
    [34,38],    # Curve 66
    [35,39],    # Curve 67
    [36,40],    # Curve 68
    [37,41]     # Curve 69
],dtype=int) - 1


# ============================================================
# PATCH CONNECTIVITY
# ============================================================

# Order: c0(s), c1(s), d0(t), d1(t)
# Figure numbering is converted to zero-based Python IDs.
patch_conn = np.array([
    [24,25,10,9],     # Patch 1
    [25,26,4,3],      # Patch 2 (local axes rotated)
    [29,30,11,10],    # Patch 3
    [4,32,5,33],      # Patch 4
    [30,31,6,5],      # Patch 5
    [36,37,65,11],    # Patch 6
    [37,38,69,6],     # Patch 7
    [41,42,64,65],    # Patch 8
    [42,43,68,69],    # Patch 9
    [46,47,63,64],    # Patch 10
    [47,48,67,68],    # Patch 11
    [49,50,54,55],    # Patch 12
    [44,45,55,56],    # Patch 13
    [39,40,56,57],    # Patch 14
    [34,35,57,12],    # Patch 15
    [27,28,12,13],    # Patch 16
    [22,23,13,14],    # Patch 17
    [7,8,14,15],      # Patch 18
    [1,2,15,16],      # Patch 19
    [50,51,58,59],    # Patch 20
    [45,46,59,60],    # Patch 21 - Spacer
    [40,41,60,61],    # Patch 22
    [35,36,61,17],    # Patch 23
    [28,29,17,18],    # Patch 24
    [23,24,18,19],    # Patch 25
    [8,9,19,20],      # Patch 26
    [2,3,20,21],      # Patch 27
    [51,52,62,63],    # Patch 28
    [52,53,66,67]     # Patch 29
],dtype=int) - 1


# ============================================================
# MESH PARAMETERS
# ============================================================
BASE_SUBDIVISIONS = 15
WEB_SUBDIVISIONS = 48          # s-direction in patches 6,7,15,23
num_patches = len(patch_conn)

# Region IDs: 0 = disk, 1 = spacer, 2 = fluid.
# Material properties themselves are specified in run_cht_stress_elastic.py.
prop_assignment_list = np.full(num_patches,2,dtype=int)
prop_assignment_list[0:11] = 0
prop_assignment_list[21-1] = 1


# ============================================================
# MESH ARCHIVE UTILITIES
# ============================================================

def encode_mesh_data(value,arrays):
    """Represent nested mesh dictionaries by a JSON tree and named arrays.

    Dictionary keys, including integer curve and patch IDs, are preserved.
    Array data are stored directly in the NPZ rather than pickled.
    """
    if isinstance(value,dict):
        items = []
        for key,item in value.items():
            items.append([encode_mesh_data(key,arrays),
                          encode_mesh_data(item,arrays)])
        return {"kind": "dict","items": items}

    if isinstance(value,(list,tuple,set,frozenset)):
        items = []
        for item in value:
            items.append(encode_mesh_data(item,arrays))
        return {"kind": type(value).__name__,"items": items}

    # Keep common NumPy scalar IDs in the JSON manifest instead of making
    # a separate ZIP member for every curve, patch or node ID.
    if isinstance(value,np.generic):
        scalar = value.item()
        if type(scalar) in (str,int,float,bool):
            return {"kind": "numpy_scalar","dtype": value.dtype.str,
                    "value": scalar}

    if isinstance(value,(np.ndarray,np.generic,jax.Array)):
        array_name = "array_" + str(len(arrays))
        array = np.asarray(value)
        if array.dtype.hasobject:
            raise TypeError("Object arrays cannot be stored in the mesh archive.")
        arrays[array_name] = array

        if isinstance(value,jax.Array):
            kind = "jax_array"
        elif isinstance(value,np.generic):
            kind = "numpy_scalar"
        else:
            kind = "numpy_array"

        return {"kind": kind,"name": array_name}

    if value is None or isinstance(value,(str,int,float,bool)):
        return {"kind": "scalar","value": value}

    raise TypeError(f"Unsupported mesh data type: {type(value).__name__}")


def save_mesh_data(mesh_file,mesh_data):
    # Store all arrays in their original dtype, without pickle or compression.
    arrays = {}
    manifest = encode_mesh_data(mesh_data,arrays)

    # Replace the existing archive only after the new archive is fully written.
    mesh_file = Path(mesh_file)
    temporary_file = mesh_file.with_suffix(".tmp.npz")
    np.savez(temporary_file,
             format_version=np.array(MESH_FORMAT_VERSION),
             manifest=np.array(json.dumps(manifest)),
             **arrays)
    temporary_file.replace(mesh_file)


def check_mesh_jacobians(mesh_data,quadrature_data):
    coords = mesh_data["glrz"][mesh_data["elem_conn"]]
    dn = quadrature_data["q9_shape_derivatives"]
    jacobians = np.einsum("eia,gib->egab",coords,dn)
    determinants = np.linalg.det(jacobians)
    print(f"Minimum physical det(J) at Gauss points: {np.min(determinants):.6e} m^2")
    if not np.all(np.isfinite(determinants)) or np.min(determinants) <= 0.0:
        raise ValueError("Invalid physical element Jacobian.")


def generate_mesh():
    start_time = time.perf_counter()

    # ============================================================
    # PATCH MESHING
    # ============================================================

    nodes_per_element = 9
    bias_array = np.array([0.0,0.0,0.0,0.0])

    patch_meshes = []
    evaluate_points_jit = jax.jit(evaluate_points)
    evaluate_curves_jit = jax.jit(evaluate_curves,static_argnums=1)

    # Check that each patch has four consistently oriented corners.
    for patch_id in range(num_patches):
        c0,c1,d0,d1 = curve_conn[patch_conn[patch_id]]
        if (c0[0] != d0[0] or c0[1] != d1[0] or
            c1[0] != d0[1] or c1[1] != d1[1]):
            raise ValueError(f'Inconsistent curve orientation in Patch {patch_id+1}.')

        num_subdivisions_array = np.array([BASE_SUBDIVISIONS,BASE_SUBDIVISIONS],dtype=int)
        if patch_id+1 in [6,7,15,23]:
            num_subdivisions_array[0] = WEB_SUBDIVISIONS

        patch_mesh = msh.mesh_patch(
            patch_id,patch_conn,evaluate_curves_jit,evaluate_points_jit,
            curve_conn,design_variables,fixed_parameters,
            num_subdivisions_array=num_subdivisions_array,
            nodes_per_element=nodes_per_element,
            bias_array=bias_array)

        patch_meshes.append(patch_mesh)


    # ============================================================
    # MERGE THE PATCH MESHES
    # ============================================================

    # Stitch every internal curve (a curve shared by two patches).
    curve_ids,curve_counts = np.unique(patch_conn,return_counts=True)
    if len(curve_ids) != len(curve_conn) or np.any(curve_counts > 2):
        raise ValueError('Invalid patch-to-curve connectivity.')

    stitched_edges = curve_ids[curve_counts == 2]

    # Verify physical coordinate compatibility before stitching.
    for curve_id in stitched_edges:
        patch_a,edge_a = np.argwhere(patch_conn == curve_id)[0]
        patch_b,edge_b = np.argwhere(patch_conn == curve_id)[1]
        mesh_a = patch_meshes[patch_a]
        mesh_b = patch_meshes[patch_b]
        nodes_a = mesh_a['edge_nodes'][edge_a]
        nodes_b = mesh_b['edge_nodes'][edge_b]
        nodes_a = nodes_a[nodes_a != -1]
        nodes_b = nodes_b[nodes_b != -1]
        coords_a = mesh_a['glrz'][nodes_a]
        coords_b = mesh_b['glrz'][nodes_b]
        if (coords_a.shape != coords_b.shape or
            not np.allclose(coords_a,coords_b,rtol=1e-9,atol=1e-12)):
            raise ValueError(f'Nonmatching nodes on Curve {curve_id+1}.')

    global_mesh = msh.merge_meshes(patch_meshes,patch_conn,
                                   stitched_edges,prop_assignment_list)


    # ============================================================
    # FLUID SUBDOMAIN AND PRESSURE MESH
    # ============================================================
    fluid_patch_ids = np.flatnonzero(prop_assignment_list == 2)
    fluid_mesh = msh.extract_subdomain_mesh(global_mesh,fluid_patch_ids)
    pressure_mesh = msh.extract_pressure_mesh(fluid_mesh)
    quadrature_data = fe.precompute_quadrature_data()
    check_mesh_jacobians(global_mesh,quadrature_data)

    # ============================================================
    # SAVE THE MESH AND REFERENCE GEOMETRY
    # ============================================================
    mesh_data = {
        "global_mesh": global_mesh,
        "fluid_mesh": fluid_mesh,
        "pressure_mesh": pressure_mesh,
        "design_variables": design_variables,
        "fixed_parameters": fixed_parameters,
        "disk_radius": float(fixed_parameters[0]),
        "inlet_inner_radius": float(fixed_parameters[3]),
        "inlet_outer_radius": float(design_variables[3]),
        "length_scale": length_scale,
        "curve_conn": curve_conn,
        "patch_conn": patch_conn,
        "prop_assignment_list": prop_assignment_list,
        "fluid_patch_ids": fluid_patch_ids,
        "nodes_per_element": nodes_per_element,
        "bias_array": bias_array,
        "base_subdivisions": BASE_SUBDIVISIONS,
        "web_subdivisions": WEB_SUBDIVISIONS
    }
    save_mesh_data(MESH_FILE,mesh_data)

    print("\nMESH GENERATION SUMMARY")
    print(f"Global nodes       : {len(global_mesh['glrz'])}")
    print(f"Global elements    : {len(global_mesh['elem_conn'])}")
    print(f"Fluid nodes        : {len(fluid_mesh['glrz'])}")
    print(f"Fluid elements     : {len(fluid_mesh['elem_conn'])}")
    print(f"Pressure nodes     : {len(pressure_mesh['glrz'])}")
    print(f"Archive size       : {MESH_FILE.stat().st_size/1.0e6:.3f} MB")
    print(f"Elapsed time       : {time.perf_counter()-start_time:.3f} s")
    print(f"Saved mesh         : {MESH_FILE}")

    return mesh_data


if __name__ == "__main__":
    mesh_data = generate_mesh()
