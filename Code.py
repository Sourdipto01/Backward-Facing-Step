import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

"""2D incompressible flow over a backward-facing step.

Educational finite-difference solver using a pressure-correction method.
The reported reverse-flow region is restricted to the downstream region
below the step height, where the primary recirculation zone is expected.
"""

# -------------------- 1. Geometry and flow properties --------------------
Ub = 1.0                  # Mean inlet velocity (m/s)
rho = 1.0                 # Density (kg/m^3)
step_height = 1.0         # Step height (m)
Re = 100.0
nu = Ub * step_height / Re

x = np.linspace(-5.0, 25.0, 181)
y = np.linspace(0.0, 2.0, 61)
X, Y = np.meshgrid(x, y)
ny, nx = X.shape
dx = x[1] - x[0]
dy = y[1] - y[0]

# Solid step: upstream region below y = step_height.
solid = (X <= 0.0) & (Y < step_height)
fluid = ~solid

# -------------------- 2. Numerical settings --------------------
dt = 1.0e-4
n_steps = 5000
pressure_iterations = 80
reverse_flow_tolerance = 1.0e-6  # Ignore tiny numerical negative values (m/s)

u_vel = np.zeros((ny, nx))
v_vel = np.zeros((ny, nx))
p = np.zeros((ny, nx))

# Parabolic inlet profile; its mean over the opening is Ub.
eta = (y - step_height) / step_height
inlet_profile = np.zeros(ny)
opening = y >= step_height
inlet_profile[opening] = 6.0 * Ub * eta[opening] * (1.0 - eta[opening])


def central_diff_x(a):
    da = np.zeros_like(a)
    da[:, 1:-1] = (a[:, 2:] - a[:, :-2]) / (2.0 * dx)
    da[:, 0] = (a[:, 1] - a[:, 0]) / dx
    da[:, -1] = (a[:, -1] - a[:, -2]) / dx
    return da


def central_diff_y(a):
    da = np.zeros_like(a)
    da[1:-1, :] = (a[2:, :] - a[:-2, :]) / (2.0 * dy)
    da[0, :] = (a[1, :] - a[0, :]) / dy
    da[-1, :] = (a[-1, :] - a[-2, :]) / dy
    return da


def laplace(a):
    result = np.zeros_like(a)
    result[1:-1, 1:-1] = (
        (a[1:-1, 2:] - 2.0 * a[1:-1, 1:-1] + a[1:-1, :-2]) / dx**2
        + (a[2:, 1:-1] - 2.0 * a[1:-1, 1:-1] + a[:-2, 1:-1]) / dy**2
    )
    return result


def apply_velocity_boundaries(u, v):
    # Inlet
    u[:, 0] = inlet_profile
    v[:, 0] = 0.0

    # No-slip top wall and downstream bottom wall
    u[-1, :] = 0.0
    v[-1, :] = 0.0
    u[0, x >= 0.0] = 0.0
    v[0, x >= 0.0] = 0.0

    # No-slip step and solid region
    u[solid] = 0.0
    v[solid] = 0.0

    # Zero-gradient outlet
    u[:, -1] = u[:, -2]
    v[:, -1] = v[:, -2]
    return u, v


def solve_pressure(rhs, pressure):
    """Solve the pressure Poisson equation with Jacobi iterations."""
    p_iter = pressure.copy()
    update = fluid.copy()
    update[:, 0] = False
    update[:, -1] = False
    update[0, :] = False
    update[-1, :] = False

    for _ in range(pressure_iterations):
        old = p_iter.copy()
        centre = old[1:-1, 1:-1]
        east = np.where(fluid[1:-1, 2:], old[1:-1, 2:], centre)
        west = np.where(fluid[1:-1, :-2], old[1:-1, :-2], centre)
        north = np.where(fluid[2:, 1:-1], old[2:, 1:-1], centre)
        south = np.where(fluid[:-2, 1:-1], old[:-2, 1:-1], centre)

        candidate = (
            (east + west) / dx**2
            + (north + south) / dy**2
            - rhs[1:-1, 1:-1]
        ) / (2.0 / dx**2 + 2.0 / dy**2)

        inner = p_iter[1:-1, 1:-1]
        inner[update[1:-1, 1:-1]] = candidate[update[1:-1, 1:-1]]

        # Zero gauge pressure at outlet; zero-normal-gradient on other outer edges.
        p_iter[:, -1] = 0.0
        p_iter[:, 0] = p_iter[:, 1]
        p_iter[0, :] = p_iter[1, :]
        p_iter[-1, :] = p_iter[-2, :]
        p_iter[solid] = 0.0

    return p_iter


# -------------------- 3. Main flow calculation --------------------
for step in range(n_steps):
    u_vel, v_vel = apply_velocity_boundaries(u_vel, v_vel)

    du_dx = central_diff_x(u_vel)
    du_dy = central_diff_y(u_vel)
    dv_dx = central_diff_x(v_vel)
    dv_dy = central_diff_y(v_vel)

    # Predictor step: momentum equations without pressure gradient.
    u_star = u_vel + dt * (
        -(u_vel * du_dx + v_vel * du_dy) + nu * laplace(u_vel)
    )
    v_star = v_vel + dt * (
        -(u_vel * dv_dx + v_vel * dv_dy) + nu * laplace(v_vel)
    )
    u_star, v_star = apply_velocity_boundaries(u_star, v_star)

    # Pressure Poisson equation.
    rhs = (rho / dt) * (central_diff_x(u_star) + central_diff_y(v_star))
    rhs[solid] = 0.0
    p = solve_pressure(rhs, p)

    # Pressure-correction step.
    u_vel = u_star - (dt / rho) * central_diff_x(p)
    v_vel = v_star - (dt / rho) * central_diff_y(p)
    u_vel, v_vel = apply_velocity_boundaries(u_vel, v_vel)

    if (step + 1) % 1000 == 0:
        print(f"Iteration {step + 1}/{n_steps} completed")

# -------------------- 4. Results --------------------
speed = np.sqrt(u_vel**2 + v_vel**2)
masked_p = np.ma.masked_where(solid, p)
masked_speed = np.ma.masked_where(solid, speed)
masked_u = np.ma.masked_where(solid, u_vel)
masked_v = np.ma.masked_where(solid, v_vel)

print("\nSimulation results")
print(f"Maximum velocity magnitude: {np.max(speed[fluid]):.4f} m/s")
print(f"Minimum streamwise velocity: {np.min(u_vel[fluid]):.4f} m/s")
print(f"Minimum pressure: {np.min(p[fluid]):.4f} Pa")
print(f"Maximum pressure: {np.max(p[fluid]):.4f} Pa")

# Pressure coefficient based on zero gauge pressure at the outlet.
p_outlet = 0.0
q_inlet = 0.5 * rho * Ub**2
cp = (p - p_outlet) / q_inlet
print(f"Maximum pressure coefficient: {np.max(cp[fluid]):.4f}")

# Restrict reverse-flow detection to the downstream lower region (0 <= y < h).
# This avoids counting unrelated negative values near the upper wall/inlet.
recirculation_zone = fluid & (X >= 0.0) & (Y < step_height)
reverse_flow = recirculation_zone & (u_vel < -reverse_flow_tolerance)

if np.any(reverse_flow):
    reverse_y_idx, reverse_x_idx = np.where(reverse_flow)
    print("Reverse-flow cells detected in the downstream region below the step height.")
    print(f"Number of reverse-flow cells: {np.count_nonzero(reverse_flow)}")
    print(
        f"Reverse-flow x-range: {x[reverse_x_idx].min():.3f} to "
        f"{x[reverse_x_idx].max():.3f} m"
    )
    print(
        f"Reverse-flow y-range: {y[reverse_y_idx].min():.3f} to "
        f"{y[reverse_y_idx].max():.3f} m"
    )
    print(f"Minimum streamwise velocity in this region: {u_vel[reverse_flow].min():.4f} m/s")
else:
    print("No reverse-flow cells detected in the downstream region below the step height.")

reverse_overlay = np.where(reverse_flow, 1.0, np.nan)

# -------------------- 5. Plots --------------------
# Plot 1: Pressure contour
plt.figure(figsize=(12, 4.5))
plt.contourf(X, Y, masked_p, levels=40, cmap="coolwarm")
plt.colorbar(label="Gauge pressure (Pa)")
plt.xlabel("x (m)")
plt.ylabel("y (m)")
plt.title("Pressure Contour - Backward-Facing Step")
plt.tight_layout()

# Plot 2: Velocity magnitude and reverse-flow region
plt.figure(figsize=(12, 4.5))
plt.contourf(X, Y, masked_speed, levels=40, cmap="viridis")
if np.any(reverse_flow):
    plt.contourf(X, Y, reverse_overlay, levels=[0.5, 1.5], colors=["red"], alpha=0.55)
    plt.plot([], [], color="red", linewidth=6, alpha=0.55, label="Reverse-flow region")
    plt.legend(loc="upper right")
plt.colorbar(label="Velocity magnitude (m/s)")
plt.xlabel("x (m)")
plt.ylabel("y (m)")
plt.title("Velocity Magnitude and Reverse-Flow Region")
plt.tight_layout()

# Plot 3: Streamlines and reverse-flow region
plt.figure(figsize=(12, 4.5))
plt.streamplot(x, y, masked_u, masked_v, density=1.5, linewidth=0.8, arrowsize=0.8)
if np.any(reverse_flow):
    plt.pcolormesh(
        X, Y, np.ma.masked_invalid(reverse_overlay),
        shading="nearest", cmap=ListedColormap(["red"]), vmin=0.0, vmax=1.0,
        alpha=0.40, zorder=3
    )
plt.xlabel("x (m)")
plt.ylabel("y (m)")
plt.title("Streamlines and Reverse-Flow Region - Backward-Facing Step")
plt.xlim(x[0], x[-1])
plt.ylim(y[0], y[-1])
plt.tight_layout()

# Plot 4: Streamwise velocity profiles downstream of the step
plt.figure(figsize=(7.5, 5.5))
profile_locations = [1.0, 5.0, 10.0, 15.0, 20.0]
for location in profile_locations:
    column = np.argmin(np.abs(x - location))
    plt.plot(u_vel[:, column], y, label=f"x = {x[column]:.1f} m")
plt.axvline(0.0, color="black", linewidth=0.8, linestyle="--")
plt.xlabel("Streamwise velocity, u (m/s)")
plt.ylabel("y (m)")
plt.title("Velocity Profiles at Different Downstream Locations")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()

plt.show()
