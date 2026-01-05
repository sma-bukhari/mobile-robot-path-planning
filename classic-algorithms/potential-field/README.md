# 🧲 Artificial Potential Fields & Navigation Functions

## 📖 Project Overview
This repository contains the implementation of **Potential Field-based Motion Planning** algorithms for mobile robots. It explores the transition from classical reactive methods to global planners, culminating in a novel hybrid algorithm **(APF-RRT*)** designed to combine the speed of gradient descent with the completeness of randomized planning.

The project covers:
1.  **Classical APF:** 2D & 3D navigation using attractive/repulsive forces.
2.  **Failure Analysis:** Demonstrating Local Minima traps (U-shaped obstacles).
3.  **Navigation Functions:** Rimon-Koditschek formulation for guaranteed convergence.
4.  **Custom Hybrid Planner:** A robust **APF-RRT*** algorithm that escapes traps automatically.

---

## ⚡ Task Breakdown

### 1. 2D Navigation (Classic APF)
Implemented a gradient descent planner for a point robot.
* **Forces:** Quadratic attractive potential + Inverse-distance repulsive potential.
* **Outcome:** Successfully navigates simple polygonal environments (Test Cases 1.1 - 1.3).

### 2. 3D Navigation (Drone/UAV)
Extended the APF formulation to $\mathbb{R}^3$ space.
* **Environment:** Floating spherical obstacles.
* **Math:** Gradients computed over $(x, y, z)$ using Euclidean distance to sphere centers.
* **Result:** Smooth 3D trajectory generation for aerial vehicles.

### 3. Local Minima Analysis
Investigated scenarios where standard APF fails.
* **The Trap:** A U-shaped obstacle creates a point where $\nabla U_{att} + \sum \nabla U_{rep} = 0$.
* **Observation:** The robot gets stuck in a "stagnation point" or oscillates indefinitely.

### 4. Navigation Functions (The Mathematical Fix)
Implemented the **Rimon-Koditschek Navigation Function**:
$$\varphi(q) = \frac{\gamma(q)}{[\gamma(q)^{K} + \beta(q)]^{1/K}}$$
* **Why it works:** Guarantees a single global minimum at the goal by warping the potential field.
* **Tuning:** Higher $K$ values push the potential "walls" closer to obstacles, opening narrow passages.

---

## 🚀 Task 5: MyPF (APF-RRT* Hybrid)
**Algorithm:** `APF-RRT*` (Artificial Potential Field + Rapidly-exploring Random Tree Star)

Standard APF is fast but incomplete (gets trapped). RRT* is complete but slow to converge. This hybrid approach gets the best of both worlds.

### 🧠 Logic
1.  **Primary Mode (APF):** The robot moves using fast gradient descent.
2.  **Stuck Detection:** A heuristic monitors the robot's progress. If velocity drops below a threshold $\epsilon$ while distance to goal is large, it triggers the **"Stuck State"**.
3.  **Rescue Mode (RRT*):** The planner switches to RRT* to find a global path *out* of the local minimum trap.
4.  **Resume:** Once escaped, the robot can switch back or follow the RRT* path to the goal.

### ⚖️ Pros & Cons
| Feature | Description |
| :--- | :--- |
| **Robustness** | Escapes *any* local minimum (probabilistically complete). |
| **Efficiency** | Retains APF speed for 90% of the path; only pays the RRT* computation cost when necessary. |
| **Tuning** | Requires tuning parameter `C` for stuck detection. If `C` is too low, the robot wastes time in the trap; if too high, RRT* triggers prematurely. |

---

## 📂 Repository Structure
```text
/classic-algorithm
│
└── /potential-field
    ├── Task 1 - 2D Navigation with Potential Fields           # Task 1: Basic Planner
    ├── Task 2 - 3D Navigation with Potential Fields           # Task 2: 3D Implementation
    ├── Task 3 - Local Minima and Failure Scenarios in 2D      # Task 3: Failure Cases
    ├── Task 4 - 2D 3D Navigation using Navigation Fields      # Task 4: Navigation Functions
    ├── Task 5 - Design My Own Potential Field Variant         # Task 5: Hybrid Algorithm
    └── README.md                                              # Documentation
```
👥 Credits

Group Members: 

* Syed Muhammad Ali Bukhari 
* Urwah bin Aamer
* Dua Fatima 
