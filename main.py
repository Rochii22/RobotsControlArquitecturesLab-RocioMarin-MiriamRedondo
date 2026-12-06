import sys
import matplotlib.pyplot as plt
import numpy as np
import roboticstoolbox as rtb
from spatialmath import SE3

# =======================================
# Part 1: Mathematical formulation in 3D 
# =======================================

def nominal_ds(x, x_target, gain=1.5):
  """Dynamical Lineal Autonomous System in R^3"""
  # Compute attractive linear velocity vector pointing toward the target
  return -gain * (x - x_target)


def single_obstacle_modulation(x, obs):
  """Calculates Gamma(x) and the modulation matrix M_i(x) for a sphere in R^3"""
  # Compute relative position vector and Euclidean distance to the obstacle center
  x_rel = x - obs["center"]
  dist = np.linalg.norm(x_rel)
  radius = obs["radius"]

  # Evaluate boundary function Gamma(x): equals 1 on the surface, >1 in free space
  gamma = (dist / radius) ** 2
  # Clamp gamma slightly above 1 to prevent division by zero if inside the boundary
  if gamma <= 1.0:
    gamma = 1.001

  # Compute unit normal vector pointing away from the obstacle surface
  n = x_rel / dist if dist > 1e-6 else np.array([1.0, 0.0, 0.0])

  # Ortonormal base [n(x), e1(x), e2(x)]
  # Select a non-parallel auxiliary vector to build the tangent plane via cross product
  aux = (
      np.array([1.0, 0.0, 0.0])
      if abs(n[0]) < 0.9
      else np.array([0.0, 1.0, 0.0])
  )
  e1 = np.cross(n, aux)
  e1 /= np.linalg.norm(e1)  # Normalize first tangent unit vector
  e2 = np.cross(n, e1)      # Compute second orthogonal tangent unit vector

  # Assemble the 3x3 orthonormal basis matrix E(x)
  E = np.column_stack((n, e1, e2))

  # Compute modulation eigenvalues:
  # lambda_n -> 0 near the surface (blocks motion into the obstacle)
  # lambda_t -> 2 near the surface (accelerates tangential sliding around it)
  lambda_n = 1.0 - (1.0 / gamma)
  lambda_t = 1.0 + (1.0 / gamma)
  D = np.diag([lambda_n, lambda_t, lambda_t])

  # Reconstruct the 3x3 modulation matrix M_i(x) = E * D * E^T
  M_i = E @ D @ E.T # Matrix multiplication
  return gamma, M_i


def modulated_ds_multi(x, x_target, obstacles, v_max=0.45):
  """Combines multiple obstacles and saturates the maximum velocity (Extra tasks Level 1 and Level 2)"""
  # Obtain nominal attractive velocity in absence of obstacles
  f_x = nominal_ds(x, x_target)

  if not obstacles:
    x_dot_mod = f_x
  else:
    # Evaluate distance functions and modulation matrices for all obstacles
    gammas, M_list = [], []
    for obs in obstacles:
      g, M_i = single_obstacle_modulation(x, obs)
      gammas.append(g)
      M_list.append(M_i)

    # Compute inverse-distance weights so closer obstacles dominate the deflection
    raw_weights = [1.0 / max(g - 1.0, 1e-4) for g in gammas]
    sum_w = sum(raw_weights)
    weights = [w / sum_w for w in raw_weights]

    # Blend individual modulation matrices into a single weighted matrix
    M_total = sum(w * M_i for w, M_i in zip(weights, M_list))
    # Apply modulation to the nominal velocity vector
    x_dot_mod = M_total @ f_x

  # Velocity saturation
  # Scale down velocity magnitude if it exceeds v_max while preserving direction
  speed = np.linalg.norm(x_dot_mod)
  if speed > v_max:
    x_dot_mod = (x_dot_mod / speed) * v_max

  return x_dot_mod


def damped_inverse_kinematics(jacobian, cartesian_velocity, damping=0.05):
  """Compute joint velocity with damped least squares near kinematic singularities."""
  # Construct regularized matrix (J * J^T + lambda^2 * I) to ensure invertibility
  regularized_matrix = (
      jacobian @ jacobian.T
      + damping**2 * np.eye(jacobian.shape[0])
  )
  # Solve linear system and project back to joint space via J^T
  return jacobian.T @ np.linalg.solve(regularized_matrix, cartesian_velocity)


def prompt_for_target(robot_name, default_target=None):
  """Prompt the user via terminal for a valid 3D Cartesian target coordinate."""
  # Format prompt message depending on whether a fallback default target is provided
  if default_target is None:
    prompt = f"{robot_name} target X Y Z (press ENTER to exit): "
  else:
    prompt = (
        f"{robot_name} target X Y Z "
        f"[default {np.round(default_target, 3)}]: "
    )

  while True:
    entered = input(prompt).strip()
    # Handle empty input: exit if no default exists, otherwise return a copy of the default
    if not entered:
      return None if default_target is None else default_target.copy()

    # Attempt to parse space-separated input strings into a float array
    try:
      coordinates = np.array([float(value) for value in entered.split()])
    except ValueError:
      print("Enter three finite numbers separated by spaces.")
      continue

    # Validate that input consists of exactly 3 finite numbers
    if coordinates.shape != (3,) or not np.all(np.isfinite(coordinates)):
      print("Enter three finite numbers separated by spaces.")
      continue
    return coordinates


# ====================================================
# Part 2: Geometric simulation in 3D (5 trajectories)
# ====================================================

def run_geometric_simulation():
  print("\n--- Simulation 1: Dynamical Trajectories in 3D ---")
  # Define target coordinates and two spherical obstacles in 3D workspace
  x_target = np.array([0.5, 0.0, 0.35])
  obstacles = [
      {"center": np.array([0.22, -0.06, 0.35]), "radius": 0.09},
      {"center": np.array([0.32, 0.08, 0.32]), "radius": 0.08},
  ]

  # Define 5 distinct initial positions (center, top, bottom, left, right)
  start_points = [
      np.array([0.0, 0.0, 0.35]),
      np.array([0.0, 0.0, 0.55]),
      np.array([0.0, 0.0, 0.15]),
      np.array([0.0, 0.22, 0.35]),
      np.array([0.0, -0.22, 0.35]),
  ]

  # Integration time step and 3D figure initialization
  dt = 0.01
  fig = plt.figure(figsize=(8, 6))
  ax = fig.add_subplot(111, projection="3d")

  # Generate parametric spherical meshes and plot the obstacles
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

  # Plot target attractor point
  ax.scatter(*x_target, color="g", s=120, label="Target ($x^*$)")

  # Integrate and plot each of the 5 trajectories
  for idx, x0 in enumerate(start_points):
    traj = [x0.copy()]
    x = x0.copy()
    min_clearance = float("inf")

    for _ in range(1000):
      # Compute modulated velocity and update position via Euler integration
      vel = modulated_ds_multi(x, x_target, obstacles, v_max=0.45)
      x = x + vel * dt
      traj.append(x.copy())
      # Track minimum distance to any obstacle surface
      for obs in obstacles:
        min_clearance = min(
            min_clearance, np.linalg.norm(x - obs["center"]) - obs["radius"]
        )
      # Stop integration once within 5 mm of the target
      if np.linalg.norm(x - x_target) < 0.005:
        break

    # Plot trajectory path, starting point, and print safety metrics
    traj = np.array(traj)
    ax.plot(traj[:, 0], traj[:, 1], traj[:, 2], label=f"Trajectory {idx+1}")
    ax.scatter(*x0, color="b", s=25)
    print(
        f"Trajectory {idx+1}: Minimum clearance to obstacles = {min_clearance:.4f}"
        " m"
    )

  # Configure axes labels, title, and display blocking plot
  ax.set_xlabel("X (m)")
  ax.set_ylabel("Y (m)")
  ax.set_zlabel("Z (m)")
  ax.set_title("3D Simulation: 5 Dynamical Trajectories with Multiple Obstacles")
  ax.legend()
  print("Close this window to open the UR5 robot simulator...")
  plt.show()


# ===============================================
# Part 3: Interactive Control of UR5 Robotic Arm
# ===============================================

def run_interactive_robot_simulation():
  print("\n--- Simulation 2: Interactive UR5 Robotic Arm ---")
  # Load kinematic model of the 6-DOF UR5 manipulator
  robot = rtb.models.DH.UR5()

  # Set initial joint configuration (in radians) and compute initial end-effector pose
  q = np.array([0.2, -np.pi / 2.2, np.pi / 2.2, -np.pi / 2, -np.pi / 2, 0.0])
  robot.q = q
  x_curr = robot.fkine(q).t

  # Define frontal obstacles and initial target inside the reachable workspace
  obstacles = [
      {"center": np.array([0.35, 0.15, 0.35]), "radius": 0.09},
      {"center": np.array([0.35, -0.15, 0.40]), "radius": 0.08},
  ]

  x_target = np.array([0.45, -0.30, 0.35])

  # Enable interactive plotting mode for real-time animation
  plt.ion()
  fig = plt.figure(figsize=(8, 6))
  ax = fig.add_subplot(111, projection="3d")

  # Draw static obstacles once outside the control loop to optimize rendering speed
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

  # Configure workspace boundaries and plot labels
  ax.set_xlim([-0.6, 0.7])
  ax.set_ylim([-0.6, 0.6])
  ax.set_zlim([0.0, 0.8])
  ax.set_xlabel("X (m)")
  ax.set_ylabel("Y (m)")
  ax.set_zlabel("Z (m)")
  ax.set_title("Interactive 3D Control - UR5 Arm")

  # Initialize dynamic graphical handles (target marker, path trace, and robot links)
  target_scatter = ax.scatter(
      [x_target[0]],
      [x_target[1]],
      [x_target[2]],
      color="g",
      s=120,
      label="Target",
  )
  (traj_line,) = ax.plot(
      [], [], [], "b-", linewidth=2, label="End-effector trajectory"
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

  # Initialize control time step and performance tracking variables
  dt = 0.025
  ee_trajectory = [x_curr.copy()]
  min_clearance_global = float("inf")
  max_joint_angle = 0.0

  try:
    # Main interactive loop: runs as long as the 3D plot window remains open
    while plt.fignum_exists(fig.number):
      print(f"\nCurrent Position: {np.round(x_curr, 3)} -> Target: {x_target}")
      # Update 3D coordinates of the green target marker
      target_scatter._offsets3d = ([x_target[0]], [x_target[1]], [x_target[2]])

      # Closed-loop kinematic control steps toward current target
      for step in range(350):
        # If the 3D window is closed with the X during movement, we exit immediately
        if not plt.fignum_exists(fig.number):
          return

        # Query current end-effector Cartesian position via forward kinematics
        x_curr = robot.fkine(q).t

        # Check convergence criterion (within 1.5 cm of target)
        if np.linalg.norm(x_curr - x_target) < 0.015:
          print(f"Target reached in {step} steps!")
          break

        # Compute modulated Cartesian velocity
        x_dot_mod = modulated_ds_multi(x_curr, x_target, obstacles, v_max=0.45)
        # Extract 3x6 translational Jacobian and solve differential inverse kinematics
        J_pos = robot.jacob0(q)[:3, :]
        q_dot = np.linalg.pinv(J_pos) @ x_dot_mod

        # Integrate joint velocities and update robot configuration
        q = q + q_dot * dt
        robot.q = q
        ee_trajectory.append(x_curr.copy())

        # Record maximum joint angle and minimum obstacle clearance
        max_joint_angle = max(max_joint_angle, np.max(np.abs(q)))
        for obs in obstacles:
          min_clearance_global = min(
              min_clearance_global,
              np.linalg.norm(x_curr - obs["center"]) - obs["radius"],
          )

        # Refresh 3D plot lines every 4 control steps for smooth real-time animation
        if step % 4 == 0:
          traj_arr = np.array(ee_trajectory)
          traj_line.set_data_3d(traj_arr[:, 0], traj_arr[:, 1], traj_arr[:, 2])

          pts = np.array([T.t for T in robot.fkine_all(q)])
          robot_line.set_data_3d(pts[:, 0], pts[:, 1], pts[:, 2])

          plt.pause(0.005)

      # Print accumulated safety and joint limit metrics
      print(
          f" Metrics -> Minimum Clearance: {min_clearance_global:.4f} m |"
          f" Maximum Angle: {max_joint_angle:.2f} rad"
      )

      # Prompt user via terminal for the next 3D target coordinates
      input_str = input(
          "\nNew target 'X Y Z' (e.g., 0.45 0.30 0.35) or press ENTER to finish: "
      ).strip()

      # If enter is pressed without any input (or you type exit/q), close everything cleanly
      if input_str == "" or input_str.lower() in ["exit", "q"]:
        break

      # Parse and validate user-provided X Y Z coordinates
      try:
        coords = [float(val) for val in input_str.split()]
        if len(coords) != 3:
          print("Introduce 3 numbers separated by a space")
          continue
        x_target = np.array(coords)
      except ValueError:
        print("Invalid format, try again (Example: 0.40 0.25 0.40)")

  except (KeyboardInterrupt, EOFError):
    print("\nSimulation interrupted by the user")
  finally:
    # Ensure interactive mode is disabled and all figure windows are closed
    plt.ioff()
    plt.close("all")
    print("Simulation finished correctly")


# =========================================================
# Part 4: Mutual Avoidance Simulation (Dual UR5 Arms)
# =========================================================

def run_multi_agent_simulation():
  print("\n--- Simulation 3: Mutual Avoidance (Two UR5 End Effectors) ---")
  # Initialize two 6-DOF UR5 manipulators facing each other in a shared workspace
  q_initial = np.array(
      [0.2, -np.pi / 2.2, np.pi / 2.2, -np.pi / 2, -np.pi / 2, 0.0]
  )
  robot_1 = rtb.models.DH.UR5()
  robot_2 = rtb.models.DH.UR5()
  # Place robot bases symmetrically along the X-axis, rotating robot 2 by 180 degrees
  robot_1.base = SE3(0.65, 0.0, 0.0)
  robot_2.base = SE3(-0.65, 0.0, 0.0) * SE3.Rz(np.pi)
  q_1 = q_initial.copy()
  q_2 = q_initial.copy()
  robot_1.q = q_1
  robot_2.q = q_2

  # Compute initial end-effector positions and assign swapped initial targets
  x_1 = robot_1.fkine(q_1).t
  x_2 = robot_2.fkine(q_2).t
  target_1 = x_2.copy()
  target_2 = x_1.copy()

  # Define reciprocal avoidance parameters, time step, and static workspace obstacles
  safety_radius = 0.14
  passing_distance = 0.50
  passing_height = 0.10
  fade_distance = 0.20
  dt = 0.025
  max_steps = 1200
  colors = ("tab:blue", "tab:orange")
  static_obstacles = [
      {"center": np.array([0.35, 0.15, 0.35]), "radius": 0.09},
      {"center": np.array([0.35, -0.15, 0.40]), "radius": 0.08},
  ]

  # Enable interactive plotting and configure 3D workspace axes
  plt.ion()
  fig = plt.figure(figsize=(10, 7))
  ax = fig.add_subplot(111, projection="3d")
  ax.set_xlim([-1.0, 1.0])
  ax.set_ylim([-0.8, 0.8])
  ax.set_zlim([0.0, 1.0])
  ax.set_xlabel("X (m)")
  ax.set_ylabel("Y (m)")
  ax.set_zlabel("Z (m)")
  ax.set_title("Two UR5 Arms: Reciprocal End-Effector Avoidance")

  # Render static spherical obstacles once outside the control loop
  sphere_u, sphere_v = np.mgrid[0 : 2 * np.pi : 16j, 0 : np.pi : 10j]
  for obstacle in static_obstacles:
    center, radius = obstacle["center"], obstacle["radius"]
    ax.plot_surface(
        center[0] + radius * np.cos(sphere_u) * np.sin(sphere_v),
        center[1] + radius * np.sin(sphere_u) * np.sin(sphere_v),
        center[2] + radius * np.cos(sphere_v),
        color="r",
        alpha=0.3,
    )

  # Plot static base markers and dynamic target stars for both manipulators
  ax.scatter(*robot_1.base.t, color=colors[0], marker="s", s=55, label="UR5 1 base")
  ax.scatter(*robot_2.base.t, color=colors[1], marker="s", s=55, label="UR5 2 base")
  target_marker_1 = ax.scatter(
      *target_1, color=colors[0], marker="*", s=150, label="UR5 1 target"
  )
  target_marker_2 = ax.scatter(
      *target_2, color=colors[1], marker="*", s=150, label="UR5 2 target"
  )

  # Initialize dynamic graphical handles for arm links, trajectories, and end-effectors
  points_1 = np.array([frame.t for frame in robot_1.fkine_all(q_1)])
  points_2 = np.array([frame.t for frame in robot_2.fkine_all(q_2)])
  (arm_line_1,) = ax.plot(
      points_1[:, 0],
      points_1[:, 1],
      points_1[:, 2],
      "o-",
      color=colors[0],
      linewidth=4,
      markersize=5,
      label="UR5 1",
  )
  (arm_line_2,) = ax.plot(
      points_2[:, 0],
      points_2[:, 1],
      points_2[:, 2],
      "o-",
      color=colors[1],
      linewidth=4,
      markersize=5,
      label="UR5 2",
  )
  (path_line_1,) = ax.plot([], [], [], color=colors[0], alpha=0.55)
  (path_line_2,) = ax.plot([], [], [], color=colors[1], alpha=0.55)
  (end_effector_1,) = ax.plot(
      [x_1[0]], [x_1[1]], [x_1[2]], "o", color=colors[0], markersize=9
  )
  (end_effector_2,) = ax.plot(
      [x_2[0]], [x_2[1]], [x_2[2]], "o", color=colors[1], markersize=9
  )
  separation_text = ax.text2D(
      0.02, 0.96, "", transform=ax.transAxes
  )
  ax.legend(loc="upper left")

  # Initialize trajectory histories and previous joint velocities for acceleration clamping
  path_1 = [x_1.copy()]
  path_2 = [x_2.copy()]
  previous_velocity_1 = np.zeros_like(q_1)
  previous_velocity_2 = np.zeros_like(q_2)
  plt.pause(0.001)

  try:
    # Main interactive loop: executes until the figure window is closed or user exits
    while plt.fignum_exists(fig.number):
      min_separation = float("inf")
      reached_targets = False

      # Closed-loop simulation steps toward the assigned targets
      for step in range(max_steps):
        if not plt.fignum_exists(fig.number):
          break

        # Query current Cartesian positions and calculate inter-agent separation
        x_1 = robot_1.fkine(q_1).t
        x_2 = robot_2.fkine(q_2).t
        separation = np.linalg.norm(x_1 - x_2)
        min_separation = min(min_separation, separation)
        error_1 = np.linalg.norm(x_1 - target_1)
        error_2 = np.linalg.norm(x_2 - target_2)

        # Terminate control loop if both end-effectors are within 2 cm of their goals
        if error_1 < 0.02 and error_2 < 0.02:
          reached_targets = True
          break

        # Compute symmetric Z-axis passing offset to prevent deadlocks when crossing paths
        passing_activation = np.clip(
            (passing_distance - separation)
            / (passing_distance - safety_radius),
            0.0,
            1.0,
        )
        command_target_1 = target_1.copy()
        command_target_2 = target_2.copy()
        # Fade out the vertical offset as each end-effector approaches its final goal
        command_target_1[2] += (
            passing_height
            * passing_activation
            * min(1.0, error_1 / fade_distance)
        )
        command_target_2[2] -= (
            passing_height
            * passing_activation
            * min(1.0, error_2 / fade_distance)
        )

        # Model the opposing end-effector as a dynamic spherical obstacle
        dynamic_obstacle_for_1 = {
            "center": x_2,
            "radius": safety_radius,
        }
        dynamic_obstacle_for_2 = {
            "center": x_1,
            "radius": safety_radius,
        }

        # Evaluate modulated Cartesian velocities combining static and dynamic obstacles
        velocity_1 = modulated_ds_multi(
            x_1,
            command_target_1,
            static_obstacles + [dynamic_obstacle_for_1],
            v_max=0.3,
        )
        velocity_2 = modulated_ds_multi(
            x_2,
            command_target_2,
            static_obstacles + [dynamic_obstacle_for_2],
            v_max=0.3,
        )

        # Compute joint velocities via damped least-squares inverse kinematics
        q_dot_1 = damped_inverse_kinematics(
            robot_1.jacob0(q_1)[:3, :], velocity_1
        )
        q_dot_2 = damped_inverse_kinematics(
            robot_2.jacob0(q_2)[:3, :], velocity_2
        )

        # Apply joint acceleration limits and cap maximum joint velocity norm
        max_joint_speed = 1.0
        max_velocity_change = 8.0 * dt
        q_dot_1 = np.clip(
            q_dot_1,
            previous_velocity_1 - max_velocity_change,
            previous_velocity_1 + max_velocity_change,
        )
        q_dot_2 = np.clip(
            q_dot_2,
            previous_velocity_2 - max_velocity_change,
            previous_velocity_2 + max_velocity_change,
        )
        for q_dot in (q_dot_1, q_dot_2):
          speed = np.linalg.norm(q_dot)
          if speed > max_joint_speed:
            q_dot *= max_joint_speed / speed

        # Integrate joint states, update robot models, and record trajectory history
        q_1 += q_dot_1 * dt
        q_2 += q_dot_2 * dt
        robot_1.q = q_1
        robot_2.q = q_2
        previous_velocity_1 = q_dot_1
        previous_velocity_2 = q_dot_2
        path_1.append(x_1.copy())
        path_2.append(x_2.copy())

        # Refresh 3D graphical elements every 4 control steps for smooth rendering
        if step % 4 == 0:
          points_1 = np.array([frame.t for frame in robot_1.fkine_all(q_1)])
          points_2 = np.array([frame.t for frame in robot_2.fkine_all(q_2)])
          arm_line_1.set_data_3d(
              points_1[:, 0], points_1[:, 1], points_1[:, 2]
          )
          arm_line_2.set_data_3d(
              points_2[:, 0], points_2[:, 1], points_2[:, 2]
          )
          path_array_1 = np.array(path_1)
          path_array_2 = np.array(path_2)
          path_line_1.set_data_3d(
              path_array_1[:, 0], path_array_1[:, 1], path_array_1[:, 2]
          )
          path_line_2.set_data_3d(
              path_array_2[:, 0], path_array_2[:, 1], path_array_2[:, 2]
          )
          current_1 = robot_1.fkine(q_1).t
          current_2 = robot_2.fkine(q_2).t
          end_effector_1.set_data_3d(
              [current_1[0]], [current_1[1]], [current_1[2]]
          )
          end_effector_2.set_data_3d(
              [current_2[0]], [current_2[1]], [current_2[2]]
          )
          separation_text.set_text(
              f"End-effector separation: "
              f"{np.linalg.norm(current_1 - current_2):.3f} m"
          )
          plt.pause(0.001)

      if not plt.fignum_exists(fig.number):
        break

      # Report convergence status and minimum separation distance achieved
      if reached_targets:
        print(f"Both targets reached after {step} steps.")
      else:
        print("Both targets were not reached before the step limit.")
      print(
          f"Minimum end-effector separation: {min_separation:.4f} m "
          f"(desired minimum: {safety_radius:.2f} m)"
      )

      # Prompt user for new target coordinates and validate mutual and obstacle clearances
      next_target_1 = next_target_2 = None
      while True:
        try:
          next_target_1 = prompt_for_target("New UR5 1", None)
          if next_target_1 is None:
            break
          next_target_2 = prompt_for_target("New UR5 2", None)
        except (KeyboardInterrupt, EOFError):
          next_target_2 = None
        if next_target_2 is None:
          break

        # Ensure new goals are separated by at least the safety radius
        if np.linalg.norm(next_target_1 - next_target_2) <= safety_radius:
          print(f"Goals must be more than {safety_radius:.2f} m apart.")
          continue
        # Ensure neither goal lies inside a static obstacle
        if any(
            np.linalg.norm(goal - obstacle["center"]) <= obstacle["radius"]
            for goal in (next_target_1, next_target_2)
            for obstacle in static_obstacles
        ):
          print("Goals must be outside the obstacles.")
          continue
        break
      if next_target_1 is None or next_target_2 is None:
        break

      # Update active target coordinates and refresh plot markers for the next iteration
      target_1 = next_target_1
      target_2 = next_target_2
      target_marker_1._offsets3d = (
          [target_1[0]], [target_1[1]], [target_1[2]]
      )
      target_marker_2._offsets3d = (
          [target_2[0]], [target_2[1]], [target_2[2]]
      )
  finally:
    # Disable interactive plotting mode and close figure on exit
    plt.ioff()
    plt.close(fig)


# =======================================
# Main Execution Entry Point
# =======================================

if __name__ == "__main__":
  try:
    # Run the three simulations sequentially: 3D trajectories, single UR5, and dual UR5
    run_geometric_simulation()
    run_interactive_robot_simulation()
    run_multi_agent_simulation()
  except KeyboardInterrupt:
    # Cleanly close all open plot windows upon user interrupt (Ctrl+C)
    plt.close("all")
    sys.exit(0)