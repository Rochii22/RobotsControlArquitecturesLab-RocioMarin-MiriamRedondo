import matplotlib.pyplot as plt
import numpy as np
import roboticstoolbox as rtb


# Part 1: 3D Autonomous DS Formulation and Implementation

def nominal_ds(x, x_target, gain=1.5):
    """Autonomous Linear Dynamical System in R^3: x_dot = -gain * (x - x_target)."""
    return -gain * (x - x_target)


def single_obstacle_modulation(x, obs):
    """Calculates Gamma(x) and the modulation matrix M_i(x) for a sphere in R^3."""
    x_rel = x - obs["center"]
    dist = np.linalg.norm(x_rel)
    radius = obs["radius"]

    gamma = (dist / radius) ** 2
    if gamma <= 1.0:
        gamma = 1.001

    n = x_rel / dist if dist > 1e-6 else np.array([1.0, 0.0, 0.0])

    # Ortonormal base [n(x), e1(x), e2(x)]
    aux = (
        np.array([1.0, 0.0, 0.0])
        if abs(n[0]) < 0.9
        else np.array([0.0, 1.0, 0.0])
    )
    e1 = np.cross(n, aux)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(n, e1)

    E = np.column_stack((n, e1, e2))

    lambda_n = 1.0 - (1.0 / gamma)
    lambda_t = 1.0 + (1.0 / gamma)
    D = np.diag([lambda_n, lambda_t, lambda_t])

    M_i = E @ D @ E.T
    return gamma, M_i


def modulated_ds_multi(x, x_target, obstacles, v_max=0.45):
    """Combines multiple obstacles and saturates the maximum velocity (tasks 4.1 and 4.2 from the extensions)"""
    f_x = nominal_ds(x, x_target)

    if not obstacles:
        x_dot_mod = f_x
    else:
        gammas, M_list = [], []
        for obs in obstacles:
            g, M_i = single_obstacle_modulation(x, obs)
            gammas.append(g)
            M_list.append(M_i)

        raw_weights = [1.0 / max(g - 1.0, 1e-4) for g in gammas]
        sum_w = sum(raw_weights)
        weights = [w / sum_w for w in raw_weights]

        M_total = sum(w * M_i for w, M_i in zip(weights, M_list))
        x_dot_mod = M_total @ f_x

    # Velocity saturation to ensure the robot does not exceed v_max
    speed = np.linalg.norm(x_dot_mod)
    if speed > v_max:
        x_dot_mod = (x_dot_mod / speed) * v_max

    return x_dot_mod



# Part 2: Geometric simulation of 3D trajectories with multiple obstacles 

def run_geometric_simulation():
    print("\n--- SIMULATION 1: GEOMETRIC TRAJECTORIES IN 3D ---")
    x_target = np.array([0.5, 0.0, 0.35])
    obstacles = [
        {"center": np.array([0.22, -0.06, 0.35]), "radius": 0.09},
        {"center": np.array([0.32, 0.08, 0.32]), "radius": 0.08},
    ]

    start_points = [
        np.array([0.0, 0.0, 0.35]),
        np.array([0.0, 0.0, 0.55]),
        np.array([0.0, 0.0, 0.15]),
        np.array([0.0, 0.22, 0.35]),
        np.array([0.0, -0.22, 0.35]),
    ]

    dt = 0.01
    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection="3d")

    u, v = np.mgrid[0 : 2 * np.pi : 16j, 0 : np.pi : 10j]
    for obs in obstacles:
        c, r = obs["center"], obs["radius"]
        ax.plot_surface(
            c[0] + r * np.cos(u) * np.sin(v),
            c[1] + r * np.sin(u) * np.sin(v),
            c[2] + r * np.cos(v),
            color="r",
            alpha=0.35,
        )

    ax.scatter(*x_target, color="g", s=120, label="Objetivo ($x^*$)")

    for idx, x0 in enumerate(start_points):
        traj = [x0.copy()]
        x = x0.copy()
        min_clearance = float("inf")

        for _ in range(1000):
            vel = modulated_ds_multi(x, x_target, obstacles, v_max=0.45)
            x = x + vel * dt
            traj.append(x.copy())
            for obs in obstacles:
                min_clearance = min(
                    min_clearance,
                    np.linalg.norm(x - obs["center"]) - obs["radius"],
                )
            if np.linalg.norm(x - x_target) < 0.005:
                break

        traj = np.array(traj)
        ax.plot(traj[:, 0], traj[:, 1], traj[:, 2], label=f"Trajectory {idx+1}")
        ax.scatter(*x0, color="b", s=25)
        print(
            f"Trajectory {idx+1}: Minimum clearance to obstacles = {min_clearance:.4f}"
            " m"
        )

    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_zlabel("Z (m)")
    ax.set_title("3D Simulation: 5 Trajectories with Multiple Obstacles")
    ax.legend()
    print("Close this window to open the UR5 robot simulator...")
    plt.show()


# Part 3: Interactive Control of UR5 Robotic Arm

def run_interactive_robot_simulation():
    print("\n--- SIMULATION 2: INTERACTIVE UR5 ROBOTIC ARM CONTROL ---")
    robot = rtb.models.DH.UR5()

    # Initial joint configuration (radians)
    q = np.array([0.2, -np.pi / 2.2, np.pi / 2.2, -np.pi / 2, -np.pi / 2, 0.0])
    robot.q = q
    x_curr = robot.fkine(q).t

    # Obstacles positions
    obstacles = [
        {"center": np.array([0.35, 0.15, 0.35]), "radius": 0.09},
        {"center": np.array([0.35, -0.15, 0.40]), "radius": 0.08},
    ]

    x_target = np.array([0.45, -0.30, 0.35])

    plt.ion()
    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection="3d")

    u, v = np.mgrid[0 : 2 * np.pi : 16j, 0 : np.pi : 10j]
    for obs in obstacles:
        c, r = obs["center"], obs["radius"]
        ax.plot_surface(
            c[0] + r * np.cos(u) * np.sin(v),
            c[1] + r * np.sin(u) * np.sin(v),
            c[2] + r * np.cos(v),
            color="r",
            alpha=0.35,
        )

    ax.set_xlim([-0.6, 0.7])
    ax.set_ylim([-0.6, 0.6])
    ax.set_zlim([0.0, 0.8])
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_zlabel("Z (m)")
    ax.set_title("Reactive 3D Control - UR5 Arm")

    target_scatter = ax.scatter(
        [x_target[0]],
        [x_target[1]],
        [x_target[2]],
        color="g",
        s=120,
        label="Objective",
    )
    (traj_line,) = ax.plot(
        [], [], [], "b-", linewidth=2, label="Trajectory of End-Effector"
    )
    pts_init = np.array([T.t for T in robot.fkine_all(q)])
    (robot_line,) = ax.plot(
        pts_init[:, 0],
        pts_init[:, 1],
        pts_init[:, 2],
        "ko-",
        linewidth=4,
        markersize=6,
        label="UR5",
    )
    ax.legend()

    dt = 0.025
    ee_trajectory = [x_curr.copy()]
    min_clearance_global = float("inf")
    max_joint_angle = 0.0

    while True:
        print(f"\nCurrent position: {np.round(x_curr, 3)} -> Target: {x_target}")
        target_scatter._offsets3d = ([x_target[0]], [x_target[1]], [x_target[2]])

        for step in range(350):
            x_curr = robot.fkine(q).t

            if np.linalg.norm(x_curr - x_target) < 0.015:
                print(f"Target reached in {step} steps!")
                break

            x_dot_mod = modulated_ds_multi(x_curr, x_target, obstacles, v_max=0.45)
            J_pos = robot.jacob0(q)[:3, :]
            q_dot = np.linalg.pinv(J_pos) @ x_dot_mod

            q = q + q_dot * dt
            robot.q = q
            ee_trajectory.append(x_curr.copy())

            max_joint_angle = max(max_joint_angle, np.max(np.abs(q)))
            for obs in obstacles:
                min_clearance_global = min(
                    min_clearance_global,
                    np.linalg.norm(x_curr - obs["center"]) - obs["radius"],
                )

            if step % 4 == 0:
                traj_arr = np.array(ee_trajectory)
                traj_line.set_data_3d(traj_arr[:, 0], traj_arr[:, 1], traj_arr[:, 2])

                pts = np.array([T.t for T in robot.fkine_all(q)])
                robot_line.set_data_3d(pts[:, 0], pts[:, 1], pts[:, 2])

                plt.pause(0.005)

        print(
            f"Metrics -> Minimum Clearance: {min_clearance_global:.4f} m | Maximum"
            f" Joint Angle: {max_joint_angle:.2f} rad"
        )

        entrada = input(
            "\nIntroduce a new target position 'X Y Z': "
        )

        try:
            coords = [float(val) for val in entrada.strip().split()]
            if len(coords) != 3:
                print("Incorrect arguments. Please enter exactly three numbers separated by spaces (Example: 0.40 0.25 0.40).")
                continue
            x_target = np.array(coords)
        except ValueError:
            print("Invalid format, try again (Example: 0.40 0.25 0.40)")


if __name__ == "__main__":
    run_geometric_simulation()
    run_interactive_robot_simulation()