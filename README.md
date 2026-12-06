# 3D Dynamical System-Based Obstacle Avoidance for Robotic Manipulators

Implementation of a 3D reactive motion planner using Dynamical Systems (DS) and modulation matrices $M(x)$ for real-time obstacle avoidance, integrated with a 6-DOF Universal Robots UR5 manipulator via differential inverse kinematics.

## Features
* **3D Linear Autonomous DS:** Globally asymptotically stable attractor field $\dot{x} = -k(x - x^*)$.
* **3D Analytical Modulation:** Real-time deflection around spherical obstacles using local orthonormal bases $E(x) = [n(x), e_1(x), e_2(x)]$.
* **Multi-Obstacle Blending (Level 1 Extension):** Inverse-distance weighting to navigate around multiple simultaneous obstacles.
* **Velocity Saturation (Level 2 Extension):** Hardware-safe Cartesian speed capping ($\|\dot{x}_{mod}\| \le v_{max}$) while preserving trajectory direction.
* **Interactive UR5 Control:** Closed-loop differential inverse kinematics ($\dot{q} = J^{\dagger}(q)\dot{x}_{mod}$) allowing sequential target inputs in real time.
* **Multi-Agent Interaction (Level 3 Extension):** Two UR5 arms move toward separate end-effector goals. Each end effector treats the other as a moving spherical obstacle.
* **Scope of Mutual Avoidance:** Collision avoidance is between end effectors only. The UR5 DH model contains no link collision geometry, so the animated arm links are not checked against one another.

## Requirements & Dependencies
This project requires **Python 3.8+** and the following libraries:
* `numpy` (linear algebra and matrix operations)
* `matplotlib` (3D visualization and real-time animation)
* `roboticstoolbox-python` (UR5 kinematic model and analytical Jacobian)
* `spatialmath-python` (3D spatial transformations)

## Usage
Run the main script from your terminal:
```bash
python main.py
```

### Execution Flow
1. **Simulation 1 (Geometric 3D Trajectories):** A 3D plot window opens showing 5 trajectories starting from different regions of the workspace and navigating around two spherical obstacles toward the target. Terminal output prints the minimum clearance for each path. **Close this plot window** to proceed.
2. **Simulation 2 (Interactive UR5 Manipulator):** A real-time 3D animation of the UR5 arm launches, moving the end-effector toward an initial target while avoiding frontal obstacles.
   * Once the target is reached, enter new target coordinates in the terminal using the format `X Y Z` (e.g., `0.45 0.30 0.35`) to command another motion.
   * To exit cleanly at any time, press `ENTER` on an empty prompt, type `exit`, or close the 3D plot window.
3. **Simulation 3 (Mutual End-Effector Avoidance):** Two UR5 arms start moving toward each other's initial end-effector positions. They use the same fixed workspace obstacles as Simulation 2, and each end effector also treats the other's current position as a dynamic spherical obstacle. Minimum separation is measured between end effectors, not arm links.
   * Once the initial targets are reached, enter new targets for both robots in the terminal the same way as in Simulation 2.
   * Press ENTER at the UR5 1 prompt to exit cleanly.

## Repository Structure
* `main.py` — 3D geometric trajectory test, interactive UR5 simulation, and a two-UR5 mutual end-effector avoidance simulation.
* `README.md` — Project documentation and setup instructions.

## Authors
* Rocío Marín     100522982
* Miriam Redondo  100523134
* Iris Valverde   100496714
