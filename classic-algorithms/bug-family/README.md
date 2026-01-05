# 🤖 Intelligent Mobile Robot Navigation

**Comparative Analysis of Bug2, Tangent Bug, and a Novel "Biased-Scan" Custom Bug Algorithm**

## 📖 Overview

This repository implements and compares three sensor-based motion planning algorithms for mobile robots in unknown environments. It features standard implementations of **Bug 2** and **Tangent Bug**, alongside a custom algorithm (**"MyBug"**) that introduces a **Direction-Biased Ray Casting** mechanism to optimize obstacle departure.

All algorithms are implemented in **Python** using `numpy` and `shapely` for geometric computations, with `matplotlib` for real-time visualization.

## 🚀 Algorithms Implemented

### 1. Bug 2 Algorithm (`Bug2.ipynb`)

A classic complete algorithm that uses an "M-Line" (straight line from Start to Goal).

* **Logic:** The robot moves along the M-Line. When it hits an obstacle, it follows the boundary until it crosses the M-Line again at a point closer to the goal.
* **Key Feature:** Guarantees convergence but can be inefficient in spiral or complex maze-like obstacles.

### 2. Tangent Bug Algorithm (`TangentBug.ipynb`)

An advanced algorithm that utilizes a range sensor (Lidar-like) to construct a **Local Tangent Graph (LTG)**.

* **Logic:** Instead of tactile interaction, it uses range data to find "discontinuities" (edges of obstacles) and moves toward the locally optimal point that minimizes a heuristic distance to the goal.
* **Key Feature:** Produces significantly shorter paths by "cutting corners" and not hugging boundaries unnecessarily.

### 3. "MyBug" - Custom Algorithm (`My Custom Bug.ipynb`)

**Innovation: Direction-Biased M-Line Scanning**
MyBug introduces a novel `find_clear_direction_along_mline` method in the perception layer. Unlike standard Bug algorithms that blindly check for the M-Line, MyBug proactively scans for clear paths **biased by its current boundary-following direction**.

**How it works:**
* If the robot is following a wall on its **Left**, the algorithm strictly scans for clear paths in the **Left** semi-circle relative to the goal vector.
* It casts rays from `step` to `max_angle` (e.g., 5° to 90°) to find the first available "shortcut" that aligns with the robot's current rotational momentum.


* **The Advantage:** This prevents the "jitter" often seen in Bug algorithms where the robot might try to turn against its wall-following direction to re-acquire the path. It results in smoother trajectories and faster departure from convex obstacles.

## 📂 Project Structure

| File | Description |
| --- | --- |
| `Bug2.ipynb` | Standard implementation of Bug 2 with M-Line crossing logic. |
| `TangentBug.ipynb` | Implementation of Tangent Bug using range sensor simulation and LTG. |
| `My Custom Bug.ipynb` | **Custom Algorithm** featuring the "Biased-Scan" innovation. |
| `data/` | Contains obstacle vertex files for Test Cases 1-8. |

## 📊 Visual Demos

### Bug 2 vs. MyBug

| Bug 2 (Standard) | MyBug (Custom) |
| --- | --- |
|  |  |
| *Sticks strictly to M-Line crossings* | *Finds earlier departure points using biased scanning* |

### Tangent Bug

*Demonstrating the range-sensor based "Shortcut" behavior:*

## 🛠️ dependencies

* `numpy`: Vector math and distance calculations.
* `matplotlib`: Visualization and animation.
* `shapely`: Robust geometric predicates (point-in-polygon, intersection).

## 🏃‍♂️ How to Run

1. **Clone the repo:**
```bash
git clone https://github.com/sma-bukhari/mobile-robot-path-planning.git

```


2. **Launch Jupyter Notebook:**
```bash
jupyter notebook

```


3. **Open** `My Custom Bug.ipynb` and run all cells to see the custom algorithm in action against the test cases.


