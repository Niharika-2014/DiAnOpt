
# List of Supported Elements
# ==========================
# 1] 4-node and 9-node plane stress and plane strain elements (with thermal expansion)
# 2] 4-node and 9-node Cartesian advection-diffusion elements
# 3] 4-node and 9-node axisymmetric elasticity elements (with thermal expansion)
# 4] 4-node and 9-node axisymmetric advection-diffusion elements
# 5] Cartesian Q2-Q1 Taylor-Hood elements for incompressible viscous flow
# 6] Axisymmetric Q2-Q1 Taylor-Hood elements for incompressible viscous flow (with rotating frame option)


# Element Codes and Associated Computation Functions
# =================================================
# Element Code   Function     Element Description
# ------------   ---------    ------------------------------------------------
# CPS4           ELCPS        4-node plane stress element
# CPS9           ELCPS        9-node plane stress element
# CPE4           ELCPE        4-node plane strain element
# CPE9           ELCPE        9-node plane strain element
# CAD4           ELCAD        4-node Cartesian advection-diffusion element
# CAD9           ELCAD        9-node Cartesian advection-diffusion element
# AXE4           ELAXE        4-node axisymmetric elasticity element
# AXE9           ELAXE        9-node axisymmetric elasticity element
# AXAD4          ELAXAD       4-node axisymmetric advection-diffusion element
# AXAD9          ELAXAD       9-node axisymmetric advection-diffusion element
# CTH21          ELCTH21      Cartesian Q2-Q1 Taylor-Hood element
# AXTH21         ELAXTH21     Axisymmetric Q2-Q1 Taylor-Hood element (with rotating frame option)
# AXTH21         ELAXTH21_NEWTON  Newton-Raphson tangent of AXTH21 (same element code and inputs)
# Note:
# 1) All elements are quadrilateral elements.
# 2) Elasticity elements support thermal expansion.
# 3) Taylor-Hood elements employ biquadratic velocity interpolation and bilinear pressure interpolation.
# 4) element_library maps each element code to its Picard/linear function.
#    ELAXTH21_NEWTON is selected explicitly for Newton iterations.

import jax.numpy as jnp

# ******************************************************************************************************
# ==========================================================
# Cartesian Advection-Diffusion Element (CAD4 and CAD9)
# ==========================================================

def ELCAD(element_inputs):

    # Extract element-level inputs
    coords = element_inputs["coords"]
    diffusion_coefficient = element_inputs["diffusion_coefficient"]
    nodal_advection = element_inputs["advection"]
    nodal_source = element_inputs["source"]

    # Extract precomputed quadrature data
    quadrature = element_inputs["quadrature"]
    gauss_weights = quadrature["gauss_weights"]

    # Determine the number of nodes per element
    num_element_nodes = coords.shape[0]

    # Select the appropriate shape function data
    if num_element_nodes == 4:

        shape_functions = quadrature["q4_shape_functions"]
        shape_derivatives = quadrature["q4_shape_derivatives"]

    elif num_element_nodes == 9:

        shape_functions = quadrature["q9_shape_functions"]
        shape_derivatives = quadrature["q9_shape_derivatives"]

    else:

        raise ValueError("ELCAD supports only Q4 and Q9 elements.")

    # Initialize element matrix and vector
    ke = jnp.zeros((num_element_nodes, num_element_nodes),
                   dtype=coords.dtype)

    fe = jnp.zeros(num_element_nodes, dtype=coords.dtype)

    num_integration_points = len(gauss_weights)

    # Loop over integration points
    for gp in range(num_integration_points):

        # Extract shape functions and natural derivatives
        n = shape_functions[gp]
        dn = shape_derivatives[gp]

        # Compute Jacobian matrix and its determinant
        jacobian = coords.T @ dn
        det_jacobian = jnp.linalg.det(jacobian)

        # Compute shape function derivatives in physical coordinates
        dn_dx = jnp.linalg.solve(jacobian.T, dn.T).T

        # Interpolate advection coefficient and source term
        advection = n @ nodal_advection
        source = n @ nodal_source

        # Compute diffusion matrix contribution
        k_diffusion = diffusion_coefficient * (dn_dx @ dn_dx.T)

        # Compute advection matrix contribution
        advection_derivatives = dn_dx @ advection
        k_advection = jnp.outer(n, advection_derivatives)

        # Compute source vector contribution
        f_source = n * source

        # Compute numerical integration weight
        integration_weight = gauss_weights[gp] * det_jacobian

        # Accumulate element matrix and vector
        ke = ke + (k_diffusion + k_advection) * integration_weight
        fe = fe + f_source * integration_weight

    return ke, fe

# ******************************************************************************************************
# ==========================================================
# Axisymmetric Q2-Q1 Taylor-Hood Element (AXTH21)
# ==========================================================

def ELAXTH21(element_inputs):

    # Extract element-level inputs
    coords = element_inputs["coords"]

    rho = element_inputs["density"]
    mu = element_inputs["dynamic_viscosity"]
    omega = element_inputs["angular_velocity"]

    velocity = element_inputs["velocity"]

    # Extract nodal velocities from the previous iteration
    u = velocity[:, 0]
    v = velocity[:, 1]
    w = velocity[:, 2]

    # Extract precomputed quadrature data
    quadrature = element_inputs["quadrature"]

    gauss_weights = quadrature["gauss_weights"]

    shape_functions = quadrature["q9_shape_functions"]
    shape_derivatives = quadrature["q9_shape_derivatives"]

    pressure_functions = quadrature["q4_shape_functions"]

    # ------------------------------------------------------
    # Initialize element matrix blocks and source vector
    # ------------------------------------------------------

    zero_vv = jnp.zeros((9, 9), dtype=coords.dtype)
    zero_vp = jnp.zeros((9, 4), dtype=coords.dtype)
    zero_pv = jnp.zeros((4, 9), dtype=coords.dtype)
    zero_pp = jnp.zeros((4, 4), dtype=coords.dtype)

    k_uu = zero_vv
    k_uv = zero_vv
    k_uw = zero_vv

    k_vu = zero_vv
    k_vv = zero_vv

    k_wu = zero_vv
    k_ww = zero_vv

    k_up = zero_vp
    k_wp = zero_vp

    k_pu = zero_pv
    k_pw = zero_pv

    f_rot_u = jnp.zeros(9, dtype=coords.dtype)

    num_integration_points = len(gauss_weights)

    # Loop over integration points
    for gp in range(num_integration_points):

        # --------------------------------------------------
        # Geometry and field interpolation
        # --------------------------------------------------

        psi = shape_functions[gp]
        dpsi = shape_derivatives[gp]

        phi = pressure_functions[gp]

        # Compute Jacobian and its determinant
        jacobian = coords.T @ dpsi
        det_jacobian = jnp.linalg.det(jacobian)

        # Compute physical derivatives of shape functions
        dpsi_dx = jnp.linalg.solve(jacobian.T, dpsi.T).T

        psi_r = dpsi_dx[:, 0]
        psi_z = dpsi_dx[:, 1]

        # Radial coordinate of the integration point
        r = psi @ coords[:, 0]

        # Radius-weighted integration measure (Eq. 6)
        weight = r * det_jacobian * gauss_weights[gp]

        # Interpolate velocities from the previous iteration
        u_hat = psi @ u
        v_hat = psi @ v
        w_hat = psi @ w

        # --------------------------------------------------
        # Shape function products (Eqs. 7 and 8)
        # --------------------------------------------------

        # Products involving only velocity shape functions
        s00 = jnp.outer(psi, psi)

        s01 = jnp.outer(psi, psi_r)
        s02 = jnp.outer(psi, psi_z)

        s10 = jnp.outer(psi_r, psi)

        s11 = jnp.outer(psi_r, psi_r)
        s12 = jnp.outer(psi_r, psi_z)

        s21 = jnp.outer(psi_z, psi_r)
        s22 = jnp.outer(psi_z, psi_z)

        # Products involving velocity test functions
        # and pressure trial functions
        s00_vp = jnp.outer(psi, phi)
        s10_vp = jnp.outer(psi_r, phi)
        s20_vp = jnp.outer(psi_z, phi)

        # Products involving pressure test functions
        # and velocity trial functions
        s00_pv = jnp.outer(phi, psi)
        s01_pv = jnp.outer(phi, psi_r)
        s02_pv = jnp.outer(phi, psi_z)

        # --------------------------------------------------
        # Hydrostatic and viscous terms (Pages 4 and 5)
        # --------------------------------------------------

        # Radial momentum equation
        k_sigma_uu = mu * (
            2.0 * (s11 + s00 / r**2) + s22
        )

        k_sigma_uw = mu * s21

        k_sigma_up = -(s10_vp + s00_vp / r)

        # Circumferential momentum equation (Eq. 9)
        k_sigma_vv = mu * (
            s11 - (s10 + s01) / r + s00 / r**2 + s22
        )

        # Axial momentum equation (Eq. 11)
        k_sigma_wu = mu * s12

        k_sigma_ww = mu * (s11 + 2.0 * s22)

        k_sigma_wp = -s20_vp

        # --------------------------------------------------
        # Rotating-frame inertial terms (Eq. 13)
        # --------------------------------------------------

        # Coriolis contributions
        k_rot_uv = -2.0 * omega * rho * s00
        k_rot_vu =  2.0 * omega * rho * s00

        # Centrifugal contribution
        f_rot = -r * omega**2 * rho * psi

        # --------------------------------------------------
        # Convective terms (Eqs. 15, 17 and 19)
        # --------------------------------------------------

        # Radial momentum equation (Eq. 15)
        k_con_uu = rho * (
            u_hat * s01 + w_hat * s02
        )

        k_con_uv = -rho * v_hat * s00 / r

        # Circumferential momentum equation (Eq. 17)
        k_con_vv = rho * (
            u_hat * (s01 + s00 / r) + w_hat * s02
        )

        # Axial momentum equation (Eq. 19)
        k_con_ww = rho * (
            u_hat * s01 + w_hat * s02
        )

        # --------------------------------------------------
        # Incompressibility equation (Eq. 21)
        # --------------------------------------------------

        k_inc_pu = s01_pv + s00_pv / r
        k_inc_pw = s02_pv

        # --------------------------------------------------
        # Accumulate element matrix and vector contributions
        # --------------------------------------------------

        # Radial momentum equation
        k_uu = k_uu + (k_sigma_uu + k_con_uu) * weight
        k_uv = k_uv + (k_rot_uv + k_con_uv) * weight
        k_uw = k_uw + k_sigma_uw * weight
        k_up = k_up + k_sigma_up * weight

        # Circumferential momentum equation
        k_vu = k_vu + k_rot_vu * weight
        k_vv = k_vv + (k_sigma_vv + k_con_vv) * weight

        # Axial momentum equation
        k_wu = k_wu + k_sigma_wu * weight
        k_ww = k_ww + (k_sigma_ww + k_con_ww) * weight
        k_wp = k_wp + k_sigma_wp * weight

        # Incompressibility equation
        k_pu = k_pu + k_inc_pu * weight
        k_pw = k_pw + k_inc_pw * weight

        # Centrifugal source contribution
        f_rot_u = f_rot_u + f_rot * weight

    # ------------------------------------------------------
    # Construct complete element coefficient matrix (Eq. 22)
    # ------------------------------------------------------

    ke = jnp.block([
        [k_uu, k_uv,    k_uw,    k_up   ],
        [k_vu, k_vv,    zero_vv, zero_vp],
        [k_wu, zero_vv, k_ww,    k_wp   ],
        [k_pu, zero_pv, k_pw,    zero_pp]
    ])

    # ------------------------------------------------------
    # Construct complete element source vector (Eq. 24)
    # ------------------------------------------------------

    zero_v = jnp.zeros(9, dtype=coords.dtype)
    zero_p = jnp.zeros(4, dtype=coords.dtype)

    fe = jnp.concatenate([
        -f_rot_u,
        zero_v,
        zero_v,
        zero_p
    ])

    return ke, fe

# ******************************************************************************************************
# ==========================================================
# Axisymmetric Q2-Q1 Taylor-Hood Element: Newton-Raphson
# Uses the AXTH21 element identifier and the same input data.
# ==========================================================

def ELAXTH21_NEWTON(element_inputs):
    """Consistent Newton linearization of AXTH21 in total-solution form.

    Returns the element tangent and corrected source vector such that
    ke @ new_solution = fe. The velocity input contains the preceding
    iterate. Geometry, properties, quadrature and DOF ordering are the
    same as for ELAXTH21.
    """

    # Extract element-level inputs
    coords = element_inputs["coords"]

    rho = element_inputs["density"]
    mu = element_inputs["dynamic_viscosity"]
    omega = element_inputs["angular_velocity"]

    velocity = element_inputs["velocity"]

    # Extract nodal velocities from the previous iteration
    u = velocity[:, 0]
    v = velocity[:, 1]
    w = velocity[:, 2]

    # Extract precomputed quadrature data
    quadrature = element_inputs["quadrature"]

    gauss_weights = quadrature["gauss_weights"]

    shape_functions = quadrature["q9_shape_functions"]
    shape_derivatives = quadrature["q9_shape_derivatives"]

    pressure_functions = quadrature["q4_shape_functions"]

    # ------------------------------------------------------
    # Initialize element matrix blocks and source vector
    # ------------------------------------------------------

    zero_vv = jnp.zeros((9, 9), dtype=coords.dtype)
    zero_vp = jnp.zeros((9, 4), dtype=coords.dtype)
    zero_pv = jnp.zeros((4, 9), dtype=coords.dtype)
    zero_pp = jnp.zeros((4, 4), dtype=coords.dtype)

    k_uu = zero_vv
    k_uv = zero_vv
    k_uw = zero_vv

    k_vu = zero_vv
    k_vv = zero_vv
    k_vw = zero_vv

    k_wu = zero_vv
    k_ww = zero_vv

    k_up = zero_vp
    k_wp = zero_vp

    k_pu = zero_pv
    k_pw = zero_pv

    f_rot_u = jnp.zeros(9, dtype=coords.dtype)
    f_tl_u = jnp.zeros(9, dtype=coords.dtype)
    f_tl_v = jnp.zeros(9, dtype=coords.dtype)
    f_tl_w = jnp.zeros(9, dtype=coords.dtype)

    num_integration_points = len(gauss_weights)

    # Loop over integration points
    for gp in range(num_integration_points):

        # --------------------------------------------------
        # Geometry and field interpolation
        # --------------------------------------------------

        psi = shape_functions[gp]
        dpsi = shape_derivatives[gp]

        phi = pressure_functions[gp]

        # Compute Jacobian and its determinant
        jacobian = coords.T @ dpsi
        det_jacobian = jnp.linalg.det(jacobian)

        # Compute physical derivatives of shape functions
        dpsi_dx = jnp.linalg.solve(jacobian.T, dpsi.T).T

        psi_r = dpsi_dx[:, 0]
        psi_z = dpsi_dx[:, 1]

        # Radial coordinate of the integration point
        r = psi @ coords[:, 0]

        # Radius-weighted integration measure (Eq. 6)
        weight = r * det_jacobian * gauss_weights[gp]

        # Interpolate velocities from the previous iteration
        u_hat = psi @ u
        v_hat = psi @ v
        w_hat = psi @ w

        # Interpolate physical velocity derivatives at the preceding iterate.
        u_r_hat = psi_r @ u
        u_z_hat = psi_z @ u
        v_r_hat = psi_r @ v
        v_z_hat = psi_z @ v
        w_r_hat = psi_r @ w
        w_z_hat = psi_z @ w

        # --------------------------------------------------
        # Shape function products (Eqs. 7 and 8)
        # --------------------------------------------------

        # Products involving only velocity shape functions
        s00 = jnp.outer(psi, psi)

        s01 = jnp.outer(psi, psi_r)
        s02 = jnp.outer(psi, psi_z)

        s10 = jnp.outer(psi_r, psi)

        s11 = jnp.outer(psi_r, psi_r)
        s12 = jnp.outer(psi_r, psi_z)

        s21 = jnp.outer(psi_z, psi_r)
        s22 = jnp.outer(psi_z, psi_z)

        # Products involving velocity test functions
        # and pressure trial functions
        s00_vp = jnp.outer(psi, phi)
        s10_vp = jnp.outer(psi_r, phi)
        s20_vp = jnp.outer(psi_z, phi)

        # Products involving pressure test functions
        # and velocity trial functions
        s00_pv = jnp.outer(phi, psi)
        s01_pv = jnp.outer(phi, psi_r)
        s02_pv = jnp.outer(phi, psi_z)

        # --------------------------------------------------
        # Hydrostatic and viscous terms (Pages 4 and 5)
        # --------------------------------------------------

        # Radial momentum equation
        k_sigma_uu = mu * (
            2.0 * (s11 + s00 / r**2) + s22
        )

        k_sigma_uw = mu * s21

        k_sigma_up = -(s10_vp + s00_vp / r)

        # Circumferential momentum equation (Eq. 9)
        k_sigma_vv = mu * (
            s11 - (s10 + s01) / r + s00 / r**2 + s22
        )

        # Axial momentum equation (Eq. 11)
        k_sigma_wu = mu * s12

        k_sigma_ww = mu * (s11 + 2.0 * s22)

        k_sigma_wp = -s20_vp

        # --------------------------------------------------
        # Rotating-frame inertial terms (Eq. 13)
        # --------------------------------------------------

        # Coriolis contributions
        k_rot_uv = -2.0 * omega * rho * s00
        k_rot_vu =  2.0 * omega * rho * s00

        # Centrifugal contribution
        f_rot = -r * omega**2 * rho * psi

        # --------------------------------------------------
        # Consistent Taylor linearization (memo, pages 8 and 9)
        # --------------------------------------------------

        # Common convective operator
        k_con = rho * (u_hat * s01 + w_hat * s02)

        # Radial momentum equation
        k_tl_uu = k_con + rho * u_r_hat * s00
        k_tl_uv = -2.0 * rho * v_hat * s00 / r
        k_tl_uw = rho * u_z_hat * s00

        # Circumferential momentum equation
        k_tl_vu = rho * (v_r_hat + v_hat / r) * s00
        k_tl_vv = k_con + rho * u_hat * s00 / r
        k_tl_vw = rho * v_z_hat * s00

        # Axial momentum equation
        k_tl_wu = rho * w_r_hat * s00
        k_tl_ww = k_con + rho * w_z_hat * s00

        # Taylor correction vectors: the nonlinear convective residual
        # evaluated at the preceding iterate enters the right-hand side
        # with a positive sign in the total-solution formulation.
        f_tl_radial = rho * (
            u_hat * u_r_hat + w_hat * u_z_hat - v_hat**2 / r
        ) * psi

        f_tl_swirl = rho * (
            u_hat * v_r_hat + w_hat * v_z_hat + u_hat * v_hat / r
        ) * psi

        f_tl_axial = rho * (
            u_hat * w_r_hat + w_hat * w_z_hat
        ) * psi

        # --------------------------------------------------
        # Incompressibility equation (Eq. 21)
        # --------------------------------------------------

        k_inc_pu = s01_pv + s00_pv / r
        k_inc_pw = s02_pv

        # --------------------------------------------------
        # Accumulate element matrix and vector contributions
        # --------------------------------------------------

        # Radial momentum equation
        k_uu = k_uu + (k_sigma_uu + k_tl_uu) * weight
        k_uv = k_uv + (k_rot_uv + k_tl_uv) * weight
        k_uw = k_uw + (k_sigma_uw + k_tl_uw) * weight
        k_up = k_up + k_sigma_up * weight

        # Circumferential momentum equation
        k_vu = k_vu + (k_rot_vu + k_tl_vu) * weight
        k_vv = k_vv + (k_sigma_vv + k_tl_vv) * weight
        k_vw = k_vw + k_tl_vw * weight

        # Axial momentum equation
        k_wu = k_wu + (k_sigma_wu + k_tl_wu) * weight
        k_ww = k_ww + (k_sigma_ww + k_tl_ww) * weight
        k_wp = k_wp + k_sigma_wp * weight

        # Incompressibility equation
        k_pu = k_pu + k_inc_pu * weight
        k_pw = k_pw + k_inc_pw * weight

        # Centrifugal source contribution
        f_rot_u = f_rot_u + f_rot * weight

        # Taylor correction vectors
        f_tl_u = f_tl_u + f_tl_radial * weight
        f_tl_v = f_tl_v + f_tl_swirl * weight
        f_tl_w = f_tl_w + f_tl_axial * weight

    # ------------------------------------------------------
    # Construct the consistent element tangent matrix
    # ------------------------------------------------------

    ke = jnp.block([
        [k_uu, k_uv,    k_uw,    k_up   ],
        [k_vu, k_vv,    k_vw,    zero_vp],
        [k_wu, zero_vv, k_ww,    k_wp   ],
        [k_pu, zero_pv, k_pw,    zero_pp]
    ])

    # ------------------------------------------------------
    # Construct the corrected total-solution right-hand side
    # ------------------------------------------------------

    zero_p = jnp.zeros(4, dtype=coords.dtype)

    fe = jnp.concatenate([
        -f_rot_u + f_tl_u,
        f_tl_v,
        f_tl_w,
        zero_p
    ])

    return ke, fe
# ******************************************************************************************************
# ==========================================================
# Cartesian Q2-Q1 Taylor-Hood Element (CTH21)
# ==========================================================

def ELCTH21(element_inputs):

    # Extract element-level inputs
    coords = element_inputs["coords"]

    rho = element_inputs["density"]
    mu = element_inputs["dynamic_viscosity"]

    velocity = element_inputs["velocity"]

    # Nodal velocities from the preceding Picard iteration
    u = velocity[:, 0]
    v = velocity[:, 1]

    # Extract precomputed quadrature data
    quadrature = element_inputs["quadrature"]

    gauss_weights = quadrature["gauss_weights"]

    shape_functions = quadrature["q9_shape_functions"]
    shape_derivatives = quadrature["q9_shape_derivatives"]

    pressure_functions = quadrature["q4_shape_functions"]

    # ------------------------------------------------------
    # Initialize element matrix blocks
    # ------------------------------------------------------

    zero_vv = jnp.zeros((9, 9), dtype=coords.dtype)
    zero_vp = jnp.zeros((9, 4), dtype=coords.dtype)
    zero_pv = jnp.zeros((4, 9), dtype=coords.dtype)
    zero_pp = jnp.zeros((4, 4), dtype=coords.dtype)

    k_uu = zero_vv
    k_uv = zero_vv
    k_vu = zero_vv
    k_vv = zero_vv

    k_up = zero_vp
    k_vp = zero_vp

    k_pu = zero_pv
    k_pv = zero_pv

    num_integration_points = len(gauss_weights)

    # Loop over integration points
    for gp in range(num_integration_points):

        # --------------------------------------------------
        # Geometry and field interpolation
        # --------------------------------------------------

        psi = shape_functions[gp]
        dpsi = shape_derivatives[gp]

        phi = pressure_functions[gp]

        # Compute Jacobian and its determinant
        jacobian = coords.T @ dpsi
        det_jacobian = jnp.linalg.det(jacobian)

        # Compute physical derivatives of shape functions
        dpsi_dx = jnp.linalg.solve(jacobian.T, dpsi.T).T

        psi_x = dpsi_dx[:, 0]
        psi_y = dpsi_dx[:, 1]

        # Numerical integration weight
        weight = det_jacobian * gauss_weights[gp]

        # Interpolate velocities from the preceding iteration
        u_hat = psi @ u
        v_hat = psi @ v

        # --------------------------------------------------
        # Shape function products
        # --------------------------------------------------

        # Products involving only velocity shape functions
        s01 = jnp.outer(psi, psi_x)
        s02 = jnp.outer(psi, psi_y)

        s11 = jnp.outer(psi_x, psi_x)
        s12 = jnp.outer(psi_x, psi_y)

        s21 = jnp.outer(psi_y, psi_x)
        s22 = jnp.outer(psi_y, psi_y)

        # Products involving velocity test functions
        # and pressure trial functions
        s10_vp = jnp.outer(psi_x, phi)
        s20_vp = jnp.outer(psi_y, phi)

        # Products involving pressure test functions
        # and velocity trial functions
        s01_pv = jnp.outer(phi, psi_x)
        s02_pv = jnp.outer(phi, psi_y)

        # --------------------------------------------------
        # Convective contribution
        # --------------------------------------------------

        # Common to both momentum equations
        k_con = rho * (
            u_hat * s01 + v_hat * s02
        )

        # --------------------------------------------------
        # Hydrostatic and viscous contributions
        # --------------------------------------------------

        # Equation 1: x-momentum
        k_sigma_uu = mu * (2.0 * s11 + s22)

        k_sigma_uv = mu * s21

        k_sigma_up = -s10_vp

        # Equation 2: y-momentum
        k_sigma_vu = mu * s12

        k_sigma_vv = mu * (2.0 * s22 + s11)

        k_sigma_vp = -s20_vp

        # --------------------------------------------------
        # Incompressibility constraint (Eq. 25)
        # --------------------------------------------------

        k_inc_pu = s01_pv
        k_inc_pv = s02_pv

        # --------------------------------------------------
        # Accumulate element matrix contributions
        # --------------------------------------------------

        # x-momentum equation
        k_uu = k_uu + (k_sigma_uu + k_con) * weight
        k_uv = k_uv + k_sigma_uv * weight
        k_up = k_up + k_sigma_up * weight

        # y-momentum equation
        k_vu = k_vu + k_sigma_vu * weight
        k_vv = k_vv + (k_sigma_vv + k_con) * weight
        k_vp = k_vp + k_sigma_vp * weight

        # Incompressibility equation
        k_pu = k_pu + k_inc_pu * weight
        k_pv = k_pv + k_inc_pv * weight

    # ------------------------------------------------------
    # Construct complete element coefficient matrix
    # ------------------------------------------------------

    ke = jnp.block([
        [k_uu, k_uv, k_up   ],
        [k_vu, k_vv, k_vp   ],
        [k_pu, k_pv, zero_pp]
    ])

    # ------------------------------------------------------
    # Construct complete element source vector
    # ------------------------------------------------------

    # No physical body forces
    # Natural boundary contributions are handled separately

    fe = jnp.zeros(22, dtype=ke.dtype)

    return ke, fe

# ******************************************************************************************************

# ******************************************************************************************************
# ==========================================================
# Axisymmetric Advection-Diffusion Element (AXAD4 and AXAD9)
# ==========================================================

def ELAXAD(element_inputs):

    # Extract element-level inputs
    coords = element_inputs["coords"]
    diffusion_coefficient = element_inputs["diffusion_coefficient"]
    nodal_advection = element_inputs["advection"]
    nodal_source = element_inputs["source"]

    # Extract precomputed quadrature data
    quadrature = element_inputs["quadrature"]
    gauss_weights = quadrature["gauss_weights"]

    # Determine the number of nodes per element
    num_element_nodes = coords.shape[0]

    # Select the appropriate shape function data
    if num_element_nodes == 4:

        shape_functions = quadrature["q4_shape_functions"]
        shape_derivatives = quadrature["q4_shape_derivatives"]

    elif num_element_nodes == 9:

        shape_functions = quadrature["q9_shape_functions"]
        shape_derivatives = quadrature["q9_shape_derivatives"]

    else:

        raise ValueError("ELAXAD supports only Q4 and Q9 elements.")

    # Initialize element matrix and vector
    ke = jnp.zeros((num_element_nodes, num_element_nodes),
                   dtype=coords.dtype)

    fe = jnp.zeros(num_element_nodes, dtype=coords.dtype)

    num_integration_points = len(gauss_weights)

    # Loop over integration points
    for gp in range(num_integration_points):

        # Extract shape functions and natural derivatives
        n = shape_functions[gp]
        dn = shape_derivatives[gp]

        # Compute Jacobian matrix and its determinant
        jacobian = coords.T @ dn
        det_jacobian = jnp.linalg.det(jacobian)

        # Compute shape function derivatives in physical coordinates
        dn_dx = jnp.linalg.solve(jacobian.T, dn.T).T

        # Radial coordinate of the integration point
        r = n @ coords[:, 0]

        # Interpolate advection coefficient and source term
        advection = n @ nodal_advection
        source = n @ nodal_source

        # Compute diffusion matrix contribution
        k_diffusion = diffusion_coefficient * (dn_dx @ dn_dx.T)

        # Compute advection matrix contribution
        advection_derivatives = dn_dx @ advection
        k_advection = jnp.outer(n, advection_derivatives)

        # Compute source vector contribution
        f_source = n * source

        # Radius-weighted numerical integration measure
        integration_weight = r * gauss_weights[gp] * det_jacobian

        # Accumulate element matrix and vector
        ke = ke + (k_diffusion + k_advection) * integration_weight
        fe = fe + f_source * integration_weight

    return ke, fe

# ******************************************************************************************************
# ==========================================================
# Axisymmetric Thermoelastic Element (AXE4 and AXE9)
# ==========================================================

def ELAXE(element_inputs):

    # Extract element-level inputs
    coords = element_inputs["coords"]
    elastic_modulus = element_inputs["elastic_modulus"]
    poisson_ratio = element_inputs["poisson_ratio"]
    thermal_expansion = element_inputs["thermal_expansion"]

    density = element_inputs["density"]
    angular_velocity = element_inputs["angular_velocity"]

    nodal_temperature_change = element_inputs["temperature_change"]
    nodal_body_force = element_inputs["body_force"]

    # Extract precomputed quadrature data
    quadrature = element_inputs["quadrature"]
    gauss_weights = quadrature["gauss_weights"]

    num_element_nodes = coords.shape[0]
    num_element_dofs = 2 * num_element_nodes

    # Select the appropriate shape function data
    if num_element_nodes == 4:

        shape_functions = quadrature["q4_shape_functions"]
        shape_derivatives = quadrature["q4_shape_derivatives"]

    elif num_element_nodes == 9:

        shape_functions = quadrature["q9_shape_functions"]
        shape_derivatives = quadrature["q9_shape_derivatives"]

    else:

        raise ValueError("ELAXE supports only Q4 and Q9 elements.")

    # Construct the isotropic elasticity matrix.
    # Strain ordering: [epsilon_rr, epsilon_zz, epsilon_tt, gamma_rz]
    # Stress ordering: [sigma_rr, sigma_zz, sigma_tt, tau_rz]
    mu = elastic_modulus / (2.0 * (1.0 + poisson_ratio))

    lam = (elastic_modulus * poisson_ratio /
           ((1.0 + poisson_ratio) * (1.0 - 2.0 * poisson_ratio)))

    d = jnp.array([
        [lam + 2.0 * mu, lam,             lam,             0.0],
        [lam,             lam + 2.0 * mu, lam,             0.0],
        [lam,             lam,             lam + 2.0 * mu, 0.0],
        [0.0,             0.0,             0.0,             mu ]
    ], dtype=coords.dtype)

    # Initialize element matrix and vector
    ke = jnp.zeros((num_element_dofs, num_element_dofs),
                   dtype=coords.dtype)

    fe = jnp.zeros(num_element_dofs, dtype=coords.dtype)

    zero = jnp.zeros(num_element_nodes, dtype=coords.dtype)

    num_integration_points = len(gauss_weights)

    # Loop over integration points
    for gp in range(num_integration_points):

        # Extract shape functions and natural derivatives
        n = shape_functions[gp]
        dn = shape_derivatives[gp]

        # Compute Jacobian matrix and its determinant
        jacobian = coords.T @ dn
        det_jacobian = jnp.linalg.det(jacobian)

        # Compute physical derivatives of shape functions
        dn_dx = jnp.linalg.solve(jacobian.T, dn.T).T

        n_r = dn_dx[:, 0]
        n_z = dn_dx[:, 1]

        # Radial coordinate of the integration point
        r = n @ coords[:, 0]

        # Construct strain-displacement matrix.
        # Component-wise DOF ordering: [all u_r, all u_z]
        b = jnp.stack([
            jnp.concatenate([n_r,   zero]),
            jnp.concatenate([zero,  n_z ]),
            jnp.concatenate([n / r, zero]),
            jnp.concatenate([n_z,   n_r ])
        ])

        # Interpolate temperature change and thermal strain
        temperature_change = n @ nodal_temperature_change

        thermal_strain = thermal_expansion * temperature_change * jnp.array(
            [1.0, 1.0, 1.0, 0.0], dtype=coords.dtype
        )

        # Compute thermal load contribution
        f_thermal = b.T @ d @ thermal_strain

        # Interpolate body force (force per unit volume)
        body_force = n @ nodal_body_force

        # Add outward centrifugal force per unit volume
        body_force_r = body_force[0] + density * angular_velocity**2 * r
        body_force_z = body_force[1]

        f_body = jnp.concatenate([
            n * body_force_r,
            n * body_force_z
        ])

        # Radius-weighted integration measure (per radian)
        integration_weight = r * det_jacobian * gauss_weights[gp]

        # Accumulate stiffness matrix and load vector
        ke = ke + (b.T @ d @ b) * integration_weight
        fe = fe + (f_thermal + f_body) * integration_weight

    return ke, fe
# ******************************************************************************************************


# ==========================================================
# Element Library
# ==========================================================

element_library = {
    "CAD4"   : ELCAD,
    "CAD9"   : ELCAD,
    "AXAD4"  : ELAXAD,
    "AXAD9"  : ELAXAD,
    "CTH21"  : ELCTH21,
    "AXTH21" : ELAXTH21,
    "AXE4": ELAXE,
    "AXE9": ELAXE,
}
