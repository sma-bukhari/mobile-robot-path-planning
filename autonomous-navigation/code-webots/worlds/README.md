# Autonomous Navigation and SLAM with TurtleBot3 (Webots)

This project implements a full autonomous navigation stack for a TurtleBot3 Burger robot within the Webots simulator. The system moves beyond simple dead-reckoning by integrating probabilistic localization (Particle Filter) and reactive obstacle avoidance to navigate complex environments reliably.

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

In `my_controller.py`, you can toggle the system behavior inside `run_path_execution`:

* **`ENABLE_OBSTACLE_AVOIDANCE = True`**: Runs the full Task 3 solution (PF Localization + Smart Avoidance + Mapping).
* **`ENABLE_OBSTACLE_AVOIDANCE = False`**: Runs the Task 2 solution (Blind Odometry, likely to crash).

## Results

* **Localization Accuracy:** The system typically achieves <5cm error at the goal.
* **Mapping:** Produces a sharp, accurate occupancy grid, validating the stability of the localization.
