# Autonomous Navigation and SLAM with TurtleBot3 (Webots)

This project implements a full autonomous navigation stack for a TurtleBot3 Burger robot within the Webots simulator. The system moves beyond simple dead-reckoning by integrating probabilistic localization (Particle Filter) and reactive obstacle avoidance to navigate complex environments reliably.

## Project Modules

The codebase is modularized into four main components:

### 1. `my_controller.py` (Main Controller)
The central brain of the robot. It handles:
* **Sensor Interface:** Reads LiDAR (LDS-01) and Wheel Encoders.
* **Motion Control:** PID logic for path following (`run_path_execution`).
* **Integration:** Combines data from the RRT planner, Particle Filter, and Mapper.
* **Smart Recovery:** Implements a hysteresis-based maneuver to handle collision risks without freezing.

### 2. `particle_filter.py` (Localization)
Implements **Monte Carlo Localization (MCL)**.
* **Particles:** Maintains 200 hypotheses of the robot's pose $(x, y, \theta)$.
* **Motion Model:** Predicts movement based on noisy encoder data.
* **Sensor Model:** Uses a Likelihood Field approach to weigh particles by comparing LiDAR scans against the known vector map.
* **Output:** Provides a corrected pose estimate that eliminates odometry drift.

### 3. `rrt_controller.py` (Global Planning)
Implements the **Rapidly-exploring Random Tree (RRT)** algorithm.
* **Function:** Generates a collision-free path from the start $(0,0)$ to the goal $(1,1)$.
* **Geometry:** Performs collision checks against the defined obstacle map boundaries.

### 4. `grid_mapper.py` (Mapping)
Implements **Occupancy Grid Mapping**.
* **Technique:** Uses Bresenham's Raycasting algorithm.
* **Function:** Takes the corrected pose from the Particle Filter and the raw LiDAR scan to construct a 2D binary map of the environment in real-time.

## Dependencies

* **Python 3.x**
* **Webots R2023b** (or compatible version)
* `matplotlib` (for plotting results and snapshots)
* `numpy` (for grid map calculations)

## How to Run

1.  Open the provided world file in Webots.
2.  Ensure the robot controller is set to `<extern>` or points to `my_controller.py`.
3.  If running externally, execute:
    ```bash
    python my_controller.py
    ```
4.  The robot will:
    * Plan a path using RRT (Blue line).
    * Navigate using Particle Filter localization (Green cross).
    * Avoid obstacles dynamically using LiDAR.
    * Generate a map (`Occupancy Grid Map` window).
    * Save snapshots (`PF_Start.png`, `PF_Middle.png`, `PF_End.png`) at key milestones.

## Configuration

In `my_controller.py`, you can toggle the system behavior inside the `if __name__ == "__main__":` block:

* **Task 1 (Odometry Test):** Uncomment `controller.run_square_path()`
* **Task 2 (Blind Navigation):** Set `controller.run_path_execution(enable_avoidance=False)`
* **Task 3 (Full Autonomy):** Set `controller.run_path_execution(enable_avoidance=True)` **(Default)**

## Results

* **Localization Accuracy:** The system typically achieves <5cm error at the goal.
* **Mapping:** Produces a sharp, accurate occupancy grid, validating the stability of the localization.

## Project Report
For a detailed technical analysis, mathematical derivations, and drift comparisons, please refer to the full **[Project Report](autonomous_navigation_report.pdf)** included in this repository.

## Academic Integrity Warning
This repository contains coursework for **RAI-818 Intelligent Mobile Robotics**.
* **Current Students:** Please do not view, fork, or copy this code. Doing so may violate university academic integrity policies.
* **Purpose:** This code is published for archiving and portfolio purposes only.

## License
This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
