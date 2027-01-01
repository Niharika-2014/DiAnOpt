import numpy as np
import jax.numpy as jnp
import matplotlib.pyplot as plt

def evaluate_line(norm_param,start_point,end_point):
    c = start_point*(1-norm_param) + end_point*norm_param
    return c

def evaluate_circular_arc(norm_param,start_point,end_point,center_point):

    # Position vectors relative to the center_point
    a = start_point - center_point
    b = end_point - center_point

    # Signed angular sweep from start to end
    cross = a[0] * b[1] - a[1] * b[0]
    dot = jnp.dot(a, b)

    sweep_angle = jnp.arctan2(cross, dot)

    # Angular position corresponding to the normalized parameter
    phi = norm_param * sweep_angle

    # Rotate the initial radius vector about the center_point
    x = center_point[0] + a[0] * jnp.cos(phi) - a[1] * jnp.sin(phi)
    y = center_point[1] + a[0] * jnp.sin(phi) + a[1] * jnp.cos(phi)

    c = jnp.stack([x, y])

    return c

def evaluate_cubic_hermite(norm_param,start_point,end_point,
                           start_tangent,end_tangent,
                           start_weight,end_weight):

    t = norm_param

    # Cubic Hermite interpolation functions
    h1 = 1.0 - 3.0*t**2 + 2.0*t**3
    h2 = 3.0*t**2 - 2.0*t**3
    h3 = t - 2.0*t**2 + t**3
    h4 = -t**2 + t**3

    # Scaled tangent vectors
    a = start_weight*start_tangent
    b = end_weight*end_tangent

    # Evaluate the cubic Hermite curve
    c = h1*start_point + h2*end_point + h3*a + h4*b

    return c


def plot_geometry(evaluate_points, evaluate_curves, curve_conn,
                  design_variables, fixed_parameters,
                  num_plot_points=500, show_point_ids=True, show_curve_ids=True):

    points = evaluate_points(design_variables, fixed_parameters)
    fig, ax = plt.subplots(figsize=(12, 6))

    # Plot the geometrical points
    ax.scatter(points[:, 0],points[:, 1],s=25,color="black",zorder=3)

    # Label the points
    if show_point_ids:
        for pointID, (x, y) in enumerate(points):
            ax.annotate(str(pointID),(x, y),xytext=(4, 5),
                        textcoords="offset points",fontsize=9)

    t_values = jnp.linspace(0.0, 1.0, num_plot_points)

    for curveID in range(len(curve_conn)):
        # Evaluate the curve at all sampling locations
        curve_points = jnp.stack([evaluate_curves(t,curveID,points,curve_conn,
                                                     design_variables,fixed_parameters)
            for t in t_values
        ]) # Son of a gun. What Godzilla syntax is this?!

        curve_points = np.asarray(curve_points)
        ax.plot(curve_points[:, 0],curve_points[:, 1],linewidth=1.25)

        # Label the curve at its midpoint
        if show_curve_ids:
            mid_point = curve_points[num_plot_points // 2]
            ax.annotate(str(curveID),mid_point,xytext=(0, 5),textcoords="offset points",
                fontsize=8,color="blue",ha="center")

    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("Radial coordinate, r")
    ax.set_ylabel("Axial coordinate, z")
    ax.set_title("DiAnOpt Geometry")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

    return fig, ax


def evaluate_transfinite_patch(norm_param_1, norm_param_2,
                               curve_0_id, curve_1_id, curve_3_id, curve_4_id,
                               evaluate_curves, point_array, curve_conn,
                               design_variables, fixed_parameters):

    s = norm_param_1
    t = norm_param_2

    # Evaluate the four boundary curves
    c0_s = evaluate_curves(s, curve_0_id, point_array, curve_conn,
                               design_variables, fixed_parameters)
    c1_s = evaluate_curves(s, curve_1_id, point_array, curve_conn,
                               design_variables, fixed_parameters)
    d0_t = evaluate_curves(t, curve_3_id, point_array, curve_conn,
                               design_variables, fixed_parameters)
    d1_t = evaluate_curves(t, curve_4_id, point_array, curve_conn,
                               design_variables, fixed_parameters)

    # Corner points
    c0_0 = evaluate_curves(0.0, curve_0_id, point_array, curve_conn,
                               design_variables, fixed_parameters)
    c0_1 = evaluate_curves(1.0, curve_0_id, point_array, curve_conn,
                               design_variables, fixed_parameters)

    c1_0 = evaluate_curves(0.0, curve_1_id, point_array, curve_conn,
                               design_variables, fixed_parameters)
    c1_1 = evaluate_curves(1.0, curve_1_id, point_array, curve_conn,
                               design_variables, fixed_parameters)

    # Linear interpolation between c0 and c1
    lc = (1.0 - t)*c0_s + t*c1_s

    # Linear interpolation between d0 and d1
    ld = (1.0 - s)*d0_t + s*d1_t

    # Corner correction
    b = (c0_0*(1.0 - t)*(1.0 - s) + c0_1*s*(1.0 - t)
        + c1_0*(1.0 - s)*t + c1_1*t*s)

    # Bilinearly blended Coons patch
    patch_function_value = lc + ld - b

    return patch_function_value