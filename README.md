# 3D Dynamical System-Based Obstacle Avoidance for Robotic Manipulators

Implementation of a 3D reactive motion planner using Dynamical Systems (DS) and modulation matrices $M(x)$ for real-time obstacle avoidance, integrated with a 6-DOF Universal Robots UR5 manipulator via differential inverse kinematics.

## Features
* **3D Linear Autonomous DS:** Globally asymptotically stable attractor field $\dot{x} = -k(x - x^*)$.
* **3D Analytical Modulation:** Real-time deflection around spherical obstacles using local orthonormal bases $E(x) = [n(x), e_1(x), e_2(x)]$.
* **Multi-Obstacle Blending (Level 1 Extension):** Inverse-distance weighting to navigate around multiple simultaneous obstacles.
* **Velocity Saturation (Level 2 Extension):** Hardware-safe Cartesian speed capping ($\|\dot{x}_{mod}\| \le v_{max}$) while preserving trajectory direction.
* **Interactive UR5 Control:** Closed-loop differential inverse kinematics ($\dot{q} = J^{\dagger}(q)\dot{x}_{mod}$) allowing sequential target inputs in real time.

## Requirements & Dependencies
This project requires **Python 3.8+** and the following libraries:
* `numpy` (linear algebra and matrix operations)
* `matplotlib` (3D visualization and real-time animation)
* `roboticstoolbox-python` (UR5 kinematic model and analytical Jacobian)
* `spatialmath-python` (3D spatial transformations)

### Installation
Install all required dependencies via `pip`:
```bash
pip install numpy matplotlib roboticstoolbox-python spatialmath-python
```

## Usage
Run the main script from your terminal:
```bash
python main.py
```

### Execution Flow
1. **Simulation 1 (Geometric 3D Trajectories):** A 3D plot window opens showing 5 trajectories starting from different regions of the workspace and navigating around two spherical obstacles toward the target. Terminal output prints the minimum safety clearance for each path. **Close this plot window** to proceed to the robot simulation.
2. **Simulation 2 (Interactive UR5 Manipulator):** A real-time 3D animation of the UR5 arm launches, moving the end-effector toward an initial target while avoiding frontal obstacles.
   * Once the target is reached, enter new target coordinates in the terminal using the format `X Y Z` (e.g., `0.45 0.30 0.35`) to command sequential motions.
   * To exit cleanly at any time, press `ENTER` on an empty prompt, type `exit`, or close the 3D plot window.

## Repository Structure
* `main.py` — Unified script containing the 3D mathematical formulation, geometric multi-trajectory test, and interactive UR5 kinematic simulation.
* `README.md` — Project documentation and setup instructions.

## Authors
* [Tu Nombre]
* [Nombre de tu compañera]