import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.patches import Polygon
from scipy.spatial.distance import euclidean


class APFPlanner2D:
    def __init__(self, kappa=0.5, eta=2.0, alpha=0.05, d_goal_star=2.0, Q_star=0.8):
        """
        Initialize APF Planner
        
        Args:
            kappa: Gain for attractive potential
            eta: Gain for repulsive potential
            alpha: Step size for gradient descent
            d_goal_star: Threshold distance for goal potential switching
            Q_star: Influence distance of obstacles
        """
        self.kappa = kappa
        self.eta = eta
        self.alpha = alpha
        self.d_goal_star = d_goal_star
        self.Q_star = Q_star
        self.max_rep_force = float('inf')  # No limit on repulsive force magnitude  
        
    def point_to_segment_distance(self, point, seg_start, seg_end):
        """Compute distance from point to line segment and closest point on segment"""
        p = np.array(point)
        a = np.array(seg_start)
        b = np.array(seg_end)
        
        ab = b - a
        ap = p - a
        ab_sq = np.dot(ab, ab)
        
        if ab_sq < 1e-10:
            return euclidean(p, a), a
        
        t = np.dot(ap, ab) / ab_sq
        t = np.clip(t, 0, 1)
        closest = a + t * ab
        dist = euclidean(p, closest)
        
        return dist, closest
    
    def distance_to_polygon(self, point, polygon):
        """Compute distance from point to nearest edge of polygon"""
        min_dist = float('inf')
        closest_point = None
        
        n = len(polygon)
        for i in range(n):
            seg_start = polygon[i]
            seg_end = polygon[(i + 1) % n]
            dist, cp = self.point_to_segment_distance(point, seg_start, seg_end)
            
            if dist < min_dist:
                min_dist = dist
                closest_point = cp
        
        return min_dist, closest_point
    
    def attractive_gradient(self, q, q_goal):
        """Calculate gradient of attractive potential - follows formula from assignment
        
        U_att(q) = 1/2 ζ ||q - q_goal||² if ||q - q_goal|| ≤ d_goal*
                 = d_goal* ζ ||q - q_goal||² - 1/2 ζ (d_goal*)² otherwise
        
        ∇U_att(q) = ζ ||q - q_goal|| * direction if dist ≤ d_goal*
                  = ζ d_goal* * direction otherwise * ||q - q_goal||
        """
        dist = euclidean(q, q_goal)
        
        if dist < 1e-6:
            return np.zeros(2)
        
        direction = (q - q_goal) / dist
        
        if dist <= self.d_goal_star:
            grad_magnitude = self.kappa * dist
        else:
            grad_magnitude = self.kappa * self.d_goal_star
        
        grad = grad_magnitude * direction
        return grad
    
    def repulsive_gradient(self, q, obstacles):
        """Calculate gradient of repulsive potential - follows formula from assignment
        
        U_rep(q) = 1/2 η (1/D(q) - 1/Q*)² if D(q) ≤ Q*
                 = 0 otherwise
        
        ∇U_rep(q) = η (1/D(q) - 1/Q*) * (1/D(q)²) * (q - closest_pt)/D(q)
                  = η (1/D(q) - 1/Q*) / D(q)² * direction
        """
        grad = np.zeros(2)
        
        for obstacle in obstacles:
            dist, closest_pt = self.distance_to_polygon(q, obstacle)
            
            # Only compute repulsive gradient if within influence distance Q_star
            if dist <= self.Q_star:
                if dist < 1e-6:
                    dist = 1e-6
            


                # Direction away from obstacle
                direction = (q - closest_pt) / dist
                
                # Gradient magnitude: η (1/D - 1/Q*) / D²
                grad_magnitude = self.eta * (1/self.Q_star - 1/dist)*(1 / (dist**2))
                grad_magnitude = np.clip(grad_magnitude, -self.max_rep_force, 0)
                
                grad += grad_magnitude * direction
        
        return grad
    
    def plan(self, start, goal, obstacles, max_iter=5000, goal_tol=0.15):
        """
        Plan path from start to goal using APF
        
        Args:
            start: Starting position [x, y]
            goal: Goal position [x, y]
            obstacles: List of polygons, each polygon is list of [x, y] vertices
            max_iter: Maximum iterations
            goal_tol: Distance tolerance to goal
        
        Returns:
            path: List of positions
            success: Boolean indicating if goal was reached
        """
        q = np.array(start, dtype=float)
        path = [q.copy()]
        
        for iteration in range(max_iter):
            dist_to_goal = euclidean(q, goal)
            if dist_to_goal < goal_tol:
                path.append(np.array(goal))
                return path, True
            
            grad_att = self.attractive_gradient(q, goal)
            grad_rep = self.repulsive_gradient(q, obstacles)
            
            total_grad = grad_att + grad_rep
            # Force is negative gradient
            total_force = -total_grad
            force_magnitude = np.linalg.norm(total_force)
            
            if force_magnitude > 1e-6:
                direction = total_force / force_magnitude
                q = q + self.alpha * direction
            else:
                break
            
            path.append(q.copy())
            
            if len(path) > 100 and np.linalg.norm(path[-1] - path[-50]) < 0.001:
                print(f"  Warning: Possible oscillation detected at iteration {iteration}")
                return path, False
        
        return path, False
   
    def visualize_path(self, path, start, goal, obstacles, title="APF Path Planning", animate=False):
        """Visualize the planned path with total force field on entire map

        Args:
            path: Robot path
            start: Start position
            goal: Goal position
            obstacles: List of obstacle polygons
            title: Plot title
            animate: If True, create animated plot of robot motion
        """
        path = np.array(path)

        if animate:
            return self._animate_path(path, start, goal, obstacles, title)

        fig, ax = plt.subplots(figsize=(8, 6))

        # Create a grid for force field visualization
        x_range = np.linspace(-1, 13, 18)
        y_range = np.linspace(-1, 11, 14)
        X, Y = np.meshgrid(x_range, y_range)

        # Compute total forces at each grid point
        Fx = np.zeros_like(X, dtype=float)
        Fy = np.zeros_like(X, dtype=float)

        for i in range(X.shape[0]):
            for j in range(X.shape[1]):
                q = np.array([X[i, j], Y[i, j]])

                # Compute attractive gradient
                grad_att = self.attractive_gradient(q, goal)

                # Compute repulsive gradient
                grad_rep = self.repulsive_gradient(q, obstacles)

                # Total gradient
                total_grad = grad_att + grad_rep

                # Total force is negative gradient
                total_force = -total_grad
                Fx[i, j] = total_force[0]
                Fy[i, j] = total_force[1]

        # Calculate magnitude for coloring
        magnitude = np.sqrt(Fx**2 + Fy**2)
        magnitude[magnitude == 0] = 1e-6

        # Normalize forces for arrow visualization (keep direction, scale for visibility)
        Fx_norm = np.zeros_like(Fx)
        Fy_norm = np.zeros_like(Fy)

        for i in range(Fx.shape[0]):
            for j in range(Fx.shape[1]):
                mag = np.sqrt(Fx[i, j]**2 + Fy[i, j]**2)
                if mag > 1e-6:
                    Fx_norm[i, j] = Fx[i, j] / mag
                    Fy_norm[i, j] = Fy[i, j] / mag

        # --- NEW: mask out grid points that lie INSIDE any obstacle polygon ---
        # Use matplotlib.path.Path to test point-in-polygon for all grid points
        from matplotlib.path import Path
        pts = np.vstack((X.ravel(), Y.ravel())).T
        inside_mask = np.zeros(pts.shape[0], dtype=bool)

        for obstacle in obstacles:
            try:
                poly_path = Path(np.array(obstacle))
                inside_mask |= poly_path.contains_points(pts)
            except Exception:
                # If polygon is degenerate for some reason, skip it
                continue

        inside_mask = inside_mask.reshape(X.shape)

        # Zero-out arrows and magnitudes inside obstacles so they won't be displayed
        Fx_norm[inside_mask] = 0.0
        Fy_norm[inside_mask] = 0.0
        magnitude[inside_mask] = 0.0
        # ---------------------------------------------------------------------

        # Plot total force field as arrows with magnitude coloring
        quiv = ax.quiver(X, Y, Fx_norm, Fy_norm, magnitude, cmap='hot', alpha=0.7,
                        scale=22, width=0.006, scale_units='width')
        # cbar = plt.colorbar(quiv, ax=ax, label='Total Force Magnitude')

        # Plot obstacles
        for idx, obstacle in enumerate(obstacles):
            poly = Polygon(obstacle, fill=True, alpha=0.3, facecolor='red', edgecolor='darkred', linewidth=2.5)
            ax.add_patch(poly)

        # Plot robot path
        ax.plot(path[:, 0], path[:, 1], 'b-', linewidth=3, label='Robot Path', alpha=0.95, zorder=10)
        ax.plot(path[:, 0], path[:, 1], 'b.', markersize=4, alpha=0.6, zorder=10)

        # Plot start and goal
        ax.plot(start[0], start[1], 'go', markersize=16, label='Start', zorder=12,
            markeredgecolor='darkgreen', markeredgewidth=2.5)
        ax.plot(goal[0], goal[1], 'r*', markersize=25, label='Goal', zorder=12,
            markeredgecolor='darkred', markeredgewidth=2)

        ax.set_xlabel('X (m)', fontsize=13, fontweight='bold')
        ax.set_ylabel('Y (m)', fontsize=13, fontweight='bold')
        ax.set_title(title + ' - Total Force Field', fontsize=15, fontweight='bold')
        ax.legend(fontsize=12, loc='upper left')
        ax.grid(True, alpha=0.3, linestyle='--')
        ax.set_aspect('equal')
        ax.set_xlim(-1, 13)
        ax.set_ylim(-1, 11)

        plt.tight_layout()

        return fig, ax
        
    def _animate_path(self, path, start, goal, obstacles, title):
            """Animate robot following `path`. Mask out quiver arrows whose grid points lie inside obstacles.
            Replace the existing _animate_path with this function (no other code changes).
            """
            from matplotlib.path import Path

            fig, ax = plt.subplots(figsize=(8, 6))

            # Plot obstacles (static)
            for obstacle in obstacles:
                poly = Polygon(obstacle, fill=True, alpha=0.3, facecolor='red',
                            edgecolor='darkred', linewidth=2.5)
                ax.add_patch(poly)

            # Plot full path (background)
            ax.plot(path[:, 0], path[:, 1], 'cyan', linewidth=1.5,
                    label='Full Path', alpha=0.4, zorder=4)

            # Start and goal
            ax.plot(start[0], start[1], 'go', markersize=12, label='Start', zorder=12,
                    markeredgecolor='darkgreen', markeredgewidth=2.5)
            ax.plot(goal[0], goal[1], 'r*', markersize=25, label='Goal', zorder=12,
                    markeredgecolor='darkred', markeredgewidth=2)

            # Robot marker & visited path line
            robot_marker, = ax.plot([], [], 'mo', markersize=12, label='Robot', zorder=12,
                                    markeredgecolor='purple', markeredgewidth=2.5)
            visited_line, = ax.plot([], [], 'b-', linewidth=3, label='Visited Path',
                                    alpha=0.9, zorder=11)

            quiv_holder = [None]            # will hold the quiver artist for removal/recreation
            robot_force_quiv = [None]       # single arrow at robot position

            ax.set_xlabel('X (m)', fontsize=13, fontweight='bold')
            ax.set_ylabel('Y (m)', fontsize=13, fontweight='bold')
            ax.set_title(title + ' - Animation', fontsize=15, fontweight='bold')
            ax.legend(fontsize=12, loc='upper left')
            ax.grid(True, alpha=0.3, linestyle='--')
            ax.set_aspect('equal')

            # SET STATIC AXIS LIMITS ONCE (before animation) - THIS IS THE FIX
            # Calculate limits from entire path once
            path_x_min, path_x_max = min(path[:, 0]), max(path[:, 0])
            path_y_min, path_y_max = min(path[:, 1]), max(path[:, 1])
            
            x_margin = (path_x_max - path_x_min) * 0.1 if path_x_max > path_x_min else 1.0
            y_margin = (path_y_max - path_y_min) * 0.1 if path_y_max > path_y_min else 1.0
            
            # Dynamic Axis Limits (commented out)
            # ax.set_xlim(path_x_min - x_margin, path_x_max + x_margin)
            # ax.set_ylim(path_y_min - y_margin, path_y_max + y_margin)

            # Fixed Axis Limits (new)
            ax.set_xlim(-1, 13)
            ax.set_ylim(-1, 11)

            # Animation sampling and trail precompute
            skip_frames = max(1, len(path) // 80) 
            frames = list(range(0, len(path), skip_frames))
            frames_data = []
            trail_x, trail_y = [], []
            for idx in frames:
                trail_x.append(path[idx, 0])
                trail_y.append(path[idx, 1])
                frames_data.append((path[idx, 0], path[idx, 1], list(trail_x), list(trail_y)))

            # Robot-centered grid parameters (visual window size & resolution)
            half_width = 6.0
            half_height = 5.0
            nx, ny = 18, 14

            def animate_frame(frame_idx):
                # Update robot position & visited trail
                robot_x, robot_y, trail_xs, trail_ys = frames_data[frame_idx]
                robot_marker.set_data([robot_x], [robot_y])
                visited_line.set_data(trail_xs, trail_ys)

                # Build grid centered on robot (so local arrows change visually). If you used
                # a world-fixed grid previously, you can change this to fixed extents.
                x_range = np.linspace(robot_x - half_width, robot_x + half_width, nx)
                y_range = np.linspace(robot_y - half_height, robot_y + half_height, ny)
                X, Y = np.meshgrid(x_range, y_range)

                # Compute total force at each grid point
                Fx = np.zeros_like(X, dtype=float)
                Fy = np.zeros_like(X, dtype=float)
                for i in range(X.shape[0]):
                    for j in range(X.shape[1]):
                        q = np.array([X[i, j], Y[i, j]])
                        grad_att = self.attractive_gradient(q, goal)
                        grad_rep = self.repulsive_gradient(q, obstacles)
                        total_grad = grad_att + grad_rep
                        total_force = -total_grad
                        Fx[i, j] = total_force[0]
                        Fy[i, j] = total_force[1]

                # Magnitude and normalized direction
                magnitude = np.sqrt(Fx**2 + Fy**2)
                magnitude[magnitude == 0] = 1e-12
                Fx_norm = np.zeros_like(Fx)
                Fy_norm = np.zeros_like(Fy)
                for i in range(Fx.shape[0]):
                    for j in range(Fx.shape[1]):
                        mag = magnitude[i, j]
                        if mag > 1e-12:
                            Fx_norm[i, j] = Fx[i, j] / mag
                            Fy_norm[i, j] = Fy[i, j] / mag
                        else:
                            Fx_norm[i, j] = 0.0
                            Fy_norm[i, j] = 0.0

                # --- MASK OUT GRID POINTS THAT LIE INSIDE ANY OBSTACLE (prevents arrows inside obstacles) ---
                pts = np.vstack((X.ravel(), Y.ravel())).T
                inside_mask = np.zeros(pts.shape[0], dtype=bool)
                for obstacle in obstacles:
                    try:
                        poly_path = Path(np.array(obstacle))
                        inside_mask |= poly_path.contains_points(pts)
                    except Exception:
                        continue
                inside_mask = inside_mask.reshape(X.shape)
                Fx_norm[inside_mask] = 0.0
                Fy_norm[inside_mask] = 0.0
                magnitude[inside_mask] = 0.0
                # ---------------------------------------------------------------------------------------

                # Remove previous quiver and draw new one
                if quiv_holder[0] is not None:
                    try:
                        quiv_holder[0].remove()
                    except Exception:
                        pass

                quiv_holder[0] = ax.quiver(X, Y, Fx_norm, Fy_norm, magnitude.ravel(),
                                        cmap='hot', alpha=0.8, scale=22, width=0.006,
                                        scale_units='width', zorder=2)

                # Draw instantaneous force at robot
                grad_att_r = self.attractive_gradient(np.array([robot_x, robot_y]), goal)
                grad_rep_r = self.repulsive_gradient(np.array([robot_x, robot_y]), obstacles)
                total_grad_r = grad_att_r + grad_rep_r
                total_force_r = -total_grad_r
                mag_r = np.linalg.norm(total_force_r)
                if mag_r > 1e-12:
                    fxr_norm = total_force_r[0] / mag_r
                    fyr_norm = total_force_r[1] / mag_r
                else:
                    fxr_norm, fyr_norm = 0.0, 0.0

                if robot_force_quiv[0] is not None:
                    try:
                        robot_force_quiv[0].remove()
                    except Exception:
                        pass

                robot_force_quiv[0] = ax.quiver([robot_x], [robot_y], [fxr_norm], [fyr_norm],
                                                angles='xy', scale_units='xy', scale=3.5,
                                                width=0.015, color='cyan', alpha=0.95, zorder=13)

                # NO axis limit updates in the animation loop - limits are now fixed above
                return robot_marker, visited_line, quiv_holder[0], robot_force_quiv[0]

            anim = animation.FuncAnimation(fig, animate_frame, frames=len(frames_data),
                                        interval=100, blit=False, repeat=True)

            plt.tight_layout()
            try:
                gif_filename = title.replace(' ', '_').lower() + '.gif'
                anim.save(gif_filename, writer='pillow', fps=20, dpi=100)
                print(f"✓ Animation saved as '{gif_filename}'")
            except Exception as e:
                print(f"Warning: Could not save animation as GIF: {e}")
                print("  (Make sure 'pillow' is installed: pip install pillow)")

            return fig, ax

class CSVDataLoader:
    """Load and parse two separate tables from a CSV file"""
    
    @staticmethod
    def load_two_tables(csv_file):
        """
        Load two tables separated by blank rows from CSV file
        Table 1: Obstacle data with Environment_ID, Obstacle_ID, X, Y, Vertex_Index
        Table 2: Start/Goal data with Environment_ID, StartX, StartY, GoalX, GoalY
        """
        try:
            # Read entire file
            with open(csv_file, 'r', encoding='utf-8') as f:
                lines = f.readlines()
            
            # Find blank row separators (rows with only commas or whitespace)
            blank_rows = []
            for idx, line in enumerate(lines):
                stripped = line.strip()
                # Check if line is empty or contains only commas and whitespace
                if stripped == '' or all(c in ',' for c in stripped.replace(' ', '')):
                    blank_rows.append(idx)
            
            print(f"Found {len(blank_rows)} blank row(s) at line(s): {blank_rows}")
            
            # Find the main separator (first significant blank row)
            if len(blank_rows) == 0:
                print("Warning: No blank rows found to separate tables")
                return None, None
            
            separator_idx = blank_rows[0]
            
            # Split into two parts
            table1_lines = lines[:separator_idx]
            table2_start = separator_idx + 1
            while table2_start < len(lines) and lines[table2_start].strip() == '':
                table2_start += 1
            table2_lines = lines[table2_start:]
            
            # Read tables using pandas
            from io import StringIO
            table1_str = ''.join(table1_lines)
            table2_str = ''.join(table2_lines)
            
            obstacle_df = pd.read_csv(StringIO(table1_str), skipinitialspace=True)
            startgoal_df = pd.read_csv(StringIO(table2_str), skipinitialspace=True, header=0)
            
            # Clean column names (remove leading/trailing spaces)
            obstacle_df.columns = obstacle_df.columns.str.strip()
            startgoal_df.columns = startgoal_df.columns.str.strip()
            
            # Remove completely empty columns
            obstacle_df = obstacle_df.dropna(axis=1, how='all')
            startgoal_df = startgoal_df.dropna(axis=1, how='all')
            
            # For startgoal_df, rename columns properly if they're unnamed
            if 'Unnamed: 0' in startgoal_df.columns:
                # The first row should contain the header names
                new_header = startgoal_df.iloc[0]
                startgoal_df = startgoal_df[1:]
                startgoal_df.columns = new_header
                startgoal_df.columns = startgoal_df.columns.str.strip()
                startgoal_df = startgoal_df.reset_index(drop=True)
            
            print(f"Obstacle table columns: {list(obstacle_df.columns)}")
            print(f"Start/Goal table columns: {list(startgoal_df.columns)}")
            
            return obstacle_df, startgoal_df
            
        except Exception as e:
            print(f"Error loading CSV: {e}")
            import traceback
            traceback.print_exc()
            return None, None
    
    @staticmethod
    def extract_obstacles(env_id, obstacle_df):
        """
        Extract polygonal obstacles for a specific environment
        Groups vertices by Obstacle_ID and sorts by Vertex_Index
        """
        obstacles = {}
        
        # Filter for specific environment - convert to string for comparison
        env_data = obstacle_df[obstacle_df['Environment_ID'].astype(str) == str(env_id)]
        
        if env_data.empty:
            print(f"  No data found for environment {env_id}")
            print(f"  Available environments: {obstacle_df['Environment_ID'].unique()}")
            return []
        
        # Group by Obstacle_ID
        for obs_id in env_data['Obstacle_ID'].unique():
            obs_data = env_data[env_data['Obstacle_ID'] == obs_id]
            
            # Sort by Vertex_Index to get correct order
            obs_data = obs_data.sort_values('Vertex_Index')
            
            # Extract coordinates
            vertices = []
            for _, row in obs_data.iterrows():
                x = float(row['X'])
                y = float(row['Y'])
                vertices.append([x, y])
            
            obstacles[obs_id] = vertices
        
        obstacle_list = list(obstacles.values())
        return obstacle_list
    
    @staticmethod
    def extract_start_goal(env_id, startgoal_df):
        """Extract start and goal positions for a specific environment"""
        
        # Filter for specific environment - convert to string for comparison
        row = startgoal_df[startgoal_df['Environment_ID'].astype(str) == str(env_id)]
        
        if row.empty:
            print(f"  No start/goal data found for environment {env_id}")
            print(f"  Available environments in start/goal: {startgoal_df['Environment_ID'].unique()}")
            return None
        
        row = row.iloc[0]
        
        try:
            start = [float(row['StartX']), float(row['StartY'])]
            goal = [float(row['GoalX']), float(row['GoalY'])]
            return {'start': start, 'goal': goal}
        except Exception as e:
            print(f"Error extracting start/goal: {e}")
            import traceback
            traceback.print_exc()
            return None


def print_summary(env_id, obstacles, start_goal, path, success):
    """Print planning summary"""
    print("\n" + "="*70)
    print(f"ENVIRONMENT {env_id} - PLANNING SUMMARY")
    print("="*70)
    print(f"Start Position: ({start_goal['start'][0]:.2f}, {start_goal['start'][1]:.2f})")
    print(f"Goal Position:  ({start_goal['goal'][0]:.2f}, {start_goal['goal'][1]:.2f})")
    print(f"Number of Obstacles: {len(obstacles)}")
    print(f"Planning Status: {'✓ SUCCESS' if success else '✗ FAILED'}")
    print(f"Path Steps: {len(path)}")
    
    final_pos = path[-1]
    final_dist = euclidean(final_pos, start_goal['goal'])
    print(f"Final Position: ({final_pos[0]:.2f}, {final_pos[1]:.2f})")
    print(f"Distance to Goal: {final_dist:.4f}")
    
    if success:
        path_length = sum(euclidean(path[i], path[i+1]) for i in range(len(path)-1))
        print(f"Total Path Length: {path_length:.4f}")
    
    print("="*70)


def main():
    """Main execution function"""
    print("\n" + "#"*70)
    print("# 2D ARTIFICIAL POTENTIAL FIELD PLANNER - TWO-TABLE CSV LOADER")
    print("#"*70)
    
    # Hardcoded CSV file path
    csv_file = "Task 1 Test Cases.csv"
    
    loader = CSVDataLoader()
    
    print(f"\nLoading CSV file: {csv_file}")
    obstacle_df, startgoal_df = loader.load_two_tables(csv_file)
    
    if obstacle_df is None or startgoal_df is None:
        print("Failed to load CSV file")
        return
    
    print(f"✓ Obstacle table loaded: {len(obstacle_df)} rows")
    print(f"✓ Start/Goal table loaded: {len(startgoal_df)} rows")
    
    # Extract unique environment IDs
    environment_ids = sorted(obstacle_df['Environment_ID'].dropna().unique())
    print(f"✓ Found environments: {[int(x) for x in environment_ids]}")
    
    # Parameter tuning for each environment
    planner_params = {
        101: {'kappa': 1.5, 'eta': 6, 'alpha': 0.02, 'd_goal_star': 4.5, 'Q_star': 2},
        102: {'kappa': 0.5, 'eta': 3, 'alpha': 0.01, 'd_goal_star': 2, 'Q_star': 2},
        103: {'kappa': 1, 'eta': 3, 'alpha': 0.03, 'd_goal_star': 1.5, 'Q_star': 2},
    }
    
    results_summary = {}
    
    for env_id in environment_ids:
        env_id_int = int(env_id)
        print(f"\n{'='*70}")
        print(f"Processing Environment {env_id_int}...")
        print(f"{'='*70}")
        
        # Extract obstacles
        obstacles = loader.extract_obstacles(env_id, obstacle_df)
        
        if not obstacles:
            print(f"No obstacles found for environment {env_id_int}")
            continue
        
        # Extract start and goal
        start_goal = loader.extract_start_goal(env_id, startgoal_df)
        
        if start_goal is None:
            print(f"Could not find start/goal for environment {env_id_int}")
            continue
        
        print(f"Extracted {len(obstacles)} obstacles")
        
        for idx, obs in enumerate(obstacles):
            print(f"  Obstacle {idx + 1}: {len(obs)} vertices")
        
        print(f"Start: {start_goal['start']}")
        print(f"Goal: {start_goal['goal']}")


        # --- HYPERPARAMETER TUNING (basic nested loops) ---
        # Try the preset params first (if exists), then a simple grid search.
        default_grid = {
            # Attraction strength (try both gentle and strong pulls)
            'kappa': [0.8, 1.5],

            # Repulsion strength (typically 3–10× kappa)
            'eta': [8.0, 12.0],

            # Step size (α): stability vs exploration
            'alpha': [0.003, 0.07],

            # Attractive transition threshold — affects how the goal field changes shape
            'd_goal_star': [3.0, 7.0],

            # Obstacle influence radius (too low → collisions; too high → long detours)
            'Q_star': [2.0, 4.0]
        }


        # Start with any provided params for this environment
        tried_params = []
        found_params = None
        found_path = None
        found_success = False
        
        # Helper to test a parameter set
        def try_params(p):
            planner = APFPlanner2D(
                kappa=p['kappa'],
                eta=p['eta'],
                alpha=p['alpha'],
                d_goal_star=p['d_goal_star'],
                Q_star=p['Q_star']
            )
            path, success = planner.plan(
                start_goal['start'],
                start_goal['goal'],
                obstacles,
                max_iter=5000,
                goal_tol=0.15
            )
            return planner, path, success
        
        # 1) If we have a preset try it first
        initial_params = planner_params.get(env_id_int, None)
        if initial_params is not None:
            print("\nTrying preset parameters for this environment...")
            tried_params.append(initial_params)
            planner_try, path_try, success_try = try_params(initial_params)
            if success_try:
                found_params = initial_params.copy()
                found_path = path_try
                found_success = True
                print("  Preset parameters succeeded!")
            else:
                print("  Preset parameters failed; will run grid search.")
        
        # 2) Grid search only if preset didn't succeed
        if not found_success:
            # Basic nested loops (brute-force). Order chosen arbitrarily.
            stop_search = False
            for kappa in default_grid['kappa']:
                if stop_search:
                    break
                for eta in default_grid['eta']:
                    if stop_search:
                        break
                    for alpha in default_grid['alpha']:
                        if stop_search:
                            break
                        for d_goal_star in default_grid['d_goal_star']:
                            if stop_search:
                                break
                            for Q_star in default_grid['Q_star']:
                                # construct param dict
                                p = {
                                    'kappa': kappa,
                                    'eta': eta,
                                    'alpha': alpha,
                                    'd_goal_star': d_goal_star,
                                    'Q_star': Q_star
                                }
                                # avoid retesting identical presets
                                if p in tried_params:
                                    continue
                                tried_params.append(p)
                                
                                # test
                                planner_try, path_try, success_try = try_params(p)
                                
                                if success_try:
                                    found_params = p.copy()
                                    found_path = path_try
                                    found_success = True
                                    stop_search = True
                                    print(f"\n  Found working params: {found_params}")
                                    break
            if not found_success:
                print("\n  Grid search finished: no parameter set produced success=True.")
        
        # Update planner_params if we found better params
        if found_success and (env_id_int not in planner_params or planner_params.get(env_id_int) != found_params):
            planner_params[env_id_int] = found_params.copy()
            print(f"  Updated planner_params for env {env_id_int} -> {planner_params[env_id_int]}")
        
        # Use found_params if any, else fall back to existing/default
        if found_success:
            params = found_params
            path = found_path
            success = found_success
            # create planner with the found params for visualization later
            planner = APFPlanner2D(
                kappa=params['kappa'],
                eta=params['eta'],
                alpha=params['alpha'],
                d_goal_star=params['d_goal_star'],
                Q_star=params['Q_star']
            )
        else:
            # fallback to the original behavior (use preset or default)
            params = planner_params.get(env_id_int, {'kappa': 0.5, 'eta': 2.0, 'alpha': 0.05, 'd_goal_star': 2.0, 'Q_star': 0.8})
            print(f"\nUsing fallback parameters for environment {env_id_int}.")
            planner = APFPlanner2D(
                kappa=params['kappa'],
                eta=params['eta'],
                alpha=params['alpha'],
                d_goal_star=params['d_goal_star'],
                Q_star=params['Q_star']
            )
            # run planning once (same as original flow)
            path, success = planner.plan(
                start_goal['start'],
                start_goal['goal'],
                obstacles,
                max_iter=5000,
                goal_tol=0.15
            )
        
        # Now print the parameters we are using (keeps same output format)
        print(f"\nPlanner Parameters:")
        print(f"  kappa (attractive gain): {params['kappa']}")
        print(f"  eta (repulsive gain): {params['eta']}")
        print(f"  alpha (step size): {params['alpha']}")
        print(f"  d_goal_star: {params['d_goal_star']}")
        print(f"  Q_star (influence distance): {params['Q_star']}")
        
        # If we found a path during tuning we already have it; otherwise path was produced above.
        print(f"\nRunning path planning...")
        # (If tuning already produced the path and success, we keep it; this print is for consistency)
        if found_success:
            print("  (Using the path found during tuning)")
        
        print_summary(env_id_int, obstacles, start_goal, path, success)
        
        results_summary[env_id_int] = {
            'success': success,
            'steps': len(path),
            'final_distance': euclidean(path[-1], start_goal['goal']),
            'path_length': sum(euclidean(path[i], path[i+1]) for i in range(len(path)-1)) if success else 0
        }
        
        # Visualize
        try:
            fig, ax = planner.visualize_path(
                path,
                start_goal['start'],
                start_goal['goal'],
                obstacles,
                title=f"APF Path Planning - Environment {env_id_int}", 
                animate=True
            )
            plt.savefig(f'path_planning_env_{env_id_int}.png', dpi=300, bbox_inches='tight')
            print(f"✓ Plot saved as 'path_planning_env_{env_id_int}.png'")
            plt.show()
        except Exception as e:
            print(f"Error during visualization: {e}")
            import traceback
            traceback.print_exc()
    
    # Print overall summary
    print("\n" + "#"*70)
    print("# OVERALL SUMMARY")
    print("#"*70)
    
    for env_id in sorted(results_summary.keys()):
        result = results_summary[env_id]
        status = "✓ PASSED" if result['success'] else "✗ FAILED"
        print(f"\nEnvironment {env_id}:")
        print(f"  Status: {status}")
        print(f"  Path Steps: {result['steps']}")
        print(f"  Final Distance to Goal: {result['final_distance']:.4f}")
        if result['success']:
            print(f"  Total Path Length: {result['path_length']:.4f}")
    
    print("\n✓ Planning Complete!\n")


if __name__ == "__main__":
    main()


    '''y
    print("\n" + "#"*70)
    print("# PARAMETER TUNING GUIDE")
    print("#"*70)
    print("""
Key Parameters and Their Effects:

1. kappa (Attractive Gain) [0.3 - 1.0]:
   - Small kappa: Weak attraction, slower convergence to goal
   - Large kappa: Strong attraction, may cause collisions

2. eta (Repulsive Gain) [1.0 - 3.0]:
   - Small eta: Weak obstacle avoidance, potential collisions
   - Large eta: Strong repulsion, oscillations or erratic paths
   - Balance: eta should be ~2-5x larger than kappa

3. alpha (Step Size) [0.01 - 0.1]:
   - Small alpha: Smooth path, slower computation
   - Large alpha: Faster but may skip obstacles

4. d_goal_star (Goal Threshold) [1.5 - 3.0]:
   - Switches between quadratic and conic potentials
   - Should be ~2-3x typical obstacle distance

5. Q_star (Obstacle Influence Distance) [0.5 - 1.5]:
   - Small Q_star: Late detection, possible collisions
   - Large Q_star: Early detection, longer detours
    """)
    '''