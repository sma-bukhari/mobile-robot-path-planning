import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import ndimage 
from matplotlib.patches import Circle
import re
from io import StringIO
import warnings
warnings.filterwarnings('ignore')

class NavigationFieldPlanner:
    """Implements Rimon-Koditschek navigation function for path planning."""
    
    def __init__(self, obstacles, boundary, K=2, lamda = 1):
        """
        Args:
            obstacles: list of dicts with 'center' (array), 'radius' (float)
            boundary: dict with 'center' (array), 'radius' (float)
            K: tuning parameter for navigation function (K > 0)
        """
        self.obstacles = obstacles
        self.boundary = boundary
        self.K = K
        self.dim = len(boundary['center'])
        self.goal = None
        self.epsilon = 1e-5
        self.lamda = lamda

    def find_sqrt_distance(self, pt1, pt2):
        """Calculate Euclidean distance between two points."""
        pt1 = np.array(pt1)
        pt2 = np.array(pt2)
        return np.linalg.norm(pt1 - pt2)
   
    def nav_grad(self, q):
        """
        Calculate the navigation gradient (negative gradient direction).
        """

        eps_gamma=1e-6
        eps_beta=1e-12
        gamma_val = float(self.gamma(q))          # d^2(q, goal)
        beta_raw =  float(self.beta(q))
        beta_val = max(self.lamda * beta_raw, eps_beta)
        
        
        
        if gamma_val < eps_gamma:
            return np.zeros_like(q)
        
        grad_gamma = self.grad_d_sq(q)     # 2*(q - goal)
        grad_beta_raw = self.grad_beta(q)  # ∇β(q)
        grad_beta_val = self.lamda * grad_beta_raw
        
        denom_base = gamma_val**self.K + beta_val  # gamma^K + beta
        
        # Term1: 2*(q - goal)*(gamma^K + beta)^(1/K)
        term1 = grad_gamma * (denom_base ** (1.0 / self.K))
        
        # Term2: gamma * (1/K) * (gamma^K + beta)^(1/K - 1) * [2K * gamma^(K-1)*(q - goal) + grad_beta]
        term2 = (gamma_val / self.K) * (denom_base ** ((1.0/self.K) - 1)) * \
                (2 * self.K * (gamma_val ** (self.K - 1)) * (grad_gamma/2) + grad_beta_val)
        
        # Gradient: (term1 - term2) / (gamma^K + beta)^(2/K)
        grad_phi = (term1 - term2) / (denom_base ** (2.0 / self.K))
        
        return -grad_phi

    


    def gamma(self, q):
        """Attractive term: gamma(q) = ||q - q_goal||^2"""
        if self.goal is None:
            raise AttributeError("Planner goal not set. Set `planner.goal` before calling.")
        diff = q - self.goal
        return np.sum(diff ** 2)
    
    def beta_single(self, q, obstacle):
        """Compute beta_i(q) for a single obstacle."""
        diff = q - obstacle['center']
        dist_sq = np.sum(diff ** 2)
        r_sq = obstacle['radius'] ** 2
        return dist_sq - r_sq
    
    def beta_boundary(self, q):
        """Compute beta_0(q) for the boundary (R^2 - ||q - c||^2)."""
        diff = q - self.boundary['center']
        dist_sq = np.sum(diff ** 2)
        R_sq = self.boundary['radius'] ** 2
        return R_sq - dist_sq
    
    def beta(self, q):
        """Product of all obstacle and boundary terms."""
        result = self.beta_boundary(q)
        for obs in self.obstacles:
            result *= self.beta_single(q, obs)
        return result
    
    def phi(self, q):
        """Navigation function: phi(q) = gamma(q) / [gamma(q)^K + beta(q)]^(1/K)"""
        # gamma_val = self.gamma(q)
        dgoal = self.find_sqrt_distance(q, self.goal)
        beta_val = self.beta(q)

        # RK theory: beta must be positive
        eps = 1e-12
        beta_raw = float(beta_val)
        beta_val = max(self.lamda * beta_raw, eps)
        
        phi_val = dgoal**2 / (dgoal**(2*self.K) + beta_val)**(1/self.K)

        return phi_val
    
    def grad_d_sq(self, q):
        """Gradient of d^2(q, goal) = 2(q - goal)"""
        return 2 * (q - self.goal)
    
    def grad_beta_boundary(self, q):
        """Gradient of beta_0(q) = -2(q - c_boundary)"""
        return -2 * (q - self.boundary['center'])
    
    def grad_beta_single(self, q, obstacle):
        """Gradient of beta_i(q) = 2(q - c_i)"""
        return 2 * (q - obstacle['center'])
    
    def grad_beta(self, q):
        """
        Gradient of product beta(q) = beta_0 * beta_1 * ... * beta_n
        Using product rule: ∇β(q) = Σ_i ∇β_i(q) * ∏_{j≠i} β_j(q)
        """
        beta_0 = self.beta_boundary(q)
        betas = [beta_0] + [self.beta_single(q, obs) for obs in self.obstacles]
        
        grad_beta_result = np.zeros_like(q)
        
        # Gradient contribution from beta_0
        grad_beta_0 = self.grad_beta_boundary(q)    
        prod_rest = np.prod(betas[1:])  # all obstacle terms
        grad_beta_result += grad_beta_0 * prod_rest

        # Contributions from obstacles
        for i, obs in enumerate(self.obstacles):
            grad_beta_i = self.grad_beta_single(q, obs)
            # product of all beta terms except the i-th obstacle
            prod_rest = np.prod([betas[j] for j in range(len(betas)) if j != (i + 1)])
            grad_beta_result += grad_beta_i * prod_rest
        
        return grad_beta_result
    

    def grad_phi_numerical(self, q, h=1e-5):
        """Compute gradient of phi numerically using central difference."""
        grad = np.zeros_like(q)
        for i in range(len(q)):
            q_plus = q.copy()
            q_minus = q.copy()
            q_plus[i] += h
            q_minus[i] -= h
            grad[i] = (self.phi(q_plus) - self.phi(q_minus)) / (2 * h)
        return grad
    

    def plan(self, start, goal, step_size=0.1, max_iterations=50000, goal_threshold=0.1, debug=False):
        """
        Plan a path from start to goal.
        
        """
        start = np.array(start)

        self.goal = np.array(goal, dtype=float)
        q = np.array(start, dtype=float)
        path = [q.copy()]
        
        for iteration in range(max_iterations):
            dist_to_goal = self.find_sqrt_distance(q, self.goal)
            if dist_to_goal < goal_threshold:
                if debug:
                    print(f"    [DEBUG] ✓ GOAL REACHED at iteration {iteration}")
                path.append(self.goal.copy())
                return path, True, iteration

            alpha = step_size

            grad = self.nav_grad(q)  # or grad_phi_numerical(q)
            grad_norm = np.linalg.norm(grad)

            grad_normalized = grad / grad_norm
            step =  alpha * grad_normalized

            q_new = q + step

            path.append(q_new.copy())
            q = q_new
    
        return path, False, max_iterations
        
    def compute_phi_field_2d(self, x_range, y_range, resolution=0.2):
        """Compute phi values over a 2D grid."""
        if self.dim != 2:
            raise ValueError(f"Expected 2D space, got {self.dim}D")
        x = np.arange(x_range[0], x_range[1], resolution)
        y = np.arange(y_range[0], y_range[1], resolution)
        X, Y = np.meshgrid(x, y)
        Z = np.zeros_like(X)
        
        for i in range(X.shape[0]):
            for j in range(X.shape[1]):
                q = np.array([X[i, j], Y[i, j]])
                Z[i, j] = self.phi(q)
        
        return X, Y, Z




def _read_lines(file_or_path):
    """Return list of lines for file path or file-like object."""
    if hasattr(file_or_path, 'read'):
        content = file_or_path.read()
        if isinstance(content, bytes):
            content = content.decode('utf-8', errors='replace')
        lines = content.splitlines(True)
    else:
        with open(file_or_path, 'r', encoding='utf-8', errors='replace') as f:
            lines = f.readlines()
    return lines


def _find_table_headers(lines):
    """
    Find indices of lines that look like 'Environment_ID,...Start' (config header)
    and 'Environment_ID,...Obstacle' (obstacle header). Returns (obs_idx, cfg_idx).
    """
    obs_idx = None
    cfg_idx = None
    for i, line in enumerate(lines):
        if re.search(r'Environment_ID', line, flags=re.I):
            if re.search(r'StartX|Start', line, flags=re.I):
                if obs_idx is not None and cfg_idx is None:
                    cfg_idx = i
                    break
            else:
                if obs_idx is None:
                    obs_idx = i
    
    if obs_idx is not None and cfg_idx is None:
        for j in range(obs_idx + 1, len(lines)):
            if re.search(r'Environment_ID', lines[j], flags=re.I) and re.search(r'StartX|Start', lines[j], flags=re.I):
                cfg_idx = j
                break
    return obs_idx, cfg_idx


def _to_dataframe(lines_slice):
    """Convert a sequence of lines to a pandas DataFrame using read_csv."""
    s = ''.join(lines_slice)
    if not s.strip():
        return pd.DataFrame()
    df = pd.read_csv(StringIO(s), engine='python', skipinitialspace=True)
    df = df.dropna(how='all')
    df.columns = [c.strip() for c in df.columns]
    return df


def _get_col(df, candidates, required=True, default=None):
    """Return first matching column name from candidates (case-insensitive)."""
    cols = df.columns.tolist()
    for c in candidates:
        for col in cols:
            if col.strip().lower() == c.strip().lower():
                return col
    if required:
        raise KeyError(f"Required column not found. Tried: {candidates}. Available: {cols}")
    return default


def load_environments(csv_file):
    """Load environments from CSV file. Works for 2D and 3D cases."""
    lines = _read_lines(csv_file)
    obs_idx, cfg_idx = _find_table_headers(lines)
    
    if obs_idx is None:
        raise ValueError("Could not find obstacle table header in file.")
    if cfg_idx is None:
        sep = None
        for k in range(obs_idx + 1, len(lines)):
            if lines[k].strip() == '':
                sep = k
                break
        if sep is not None:
            for k in range(sep + 1, len(lines)):
                if 'Environment_ID' in lines[k]:
                    cfg_idx = k
                    break
    
    if cfg_idx is None:
        raise ValueError("Could not find config (start/goal) table header in file.")
    
    obs_lines = lines[obs_idx:cfg_idx]
    cfg_lines = lines[cfg_idx:]
    
    obs_df = _to_dataframe(obs_lines)
    cfg_df = _to_dataframe(cfg_lines)
    
    if obs_df.empty:
        raise ValueError("Obstacle table is empty after parsing.")
    if cfg_df.empty:
        raise ValueError("Config table is empty after parsing.")
    
    env_col = _get_col(obs_df, ['Environment_ID', 'Environment Id', 'Environment'], required=True)
    centerx_col = _get_col(obs_df, ['CenterX', 'Center X', 'Centerx', 'centerx'], required=False)
    centery_col = _get_col(obs_df, ['CenterY', 'Center Y', 'Centery', 'centery'], required=False)
    centerz_col = None
    try:
        centerz_col = _get_col(obs_df, ['CenterZ', 'Center Z', 'centerz'], required=False)
    except KeyError:
        pass
    
    radius_col = _get_col(obs_df, ['Radius', 'radius'], required=False)
    isboundary_col = _get_col(obs_df, ['IsBoundary', 'Is Boundary', 'Is_Boundary', 'isboundary'], required=False, default=None)
    
    cfg_env_col = _get_col(cfg_df, ['Environment_ID', 'Environment Id', 'Environment'], required=True)
    startx_col = _get_col(cfg_df, ['StartX', 'Start X', 'Startx', 'startx'], required=False)
    starty_col = _get_col(cfg_df, ['StartY', 'Start Y', 'Starty', 'starty'], required=False)
    startz_col = None
    try:
        startz_col = _get_col(cfg_df, ['StartZ', 'Start Z', 'startz'], required=False)
    except KeyError:
        pass
    
    goalx_col = _get_col(cfg_df, ['GoalX', 'Goal X', 'Goalx', 'goalx'], required=False)
    goaly_col = _get_col(cfg_df, ['GoalY', 'Goal Y', 'Goaly', 'goaly'], required=False)
    goalz_col = None
    try:
        goalz_col = _get_col(cfg_df, ['GoalZ', 'Goal Z', 'goalz'], required=False)
    except KeyError:
        pass
    
    obs_df = obs_df.dropna(how='all')
    cfg_df = cfg_df.dropna(how='all')
    
    def _safe_env_vals(s):
        try:
            return int(s)
        except Exception:
            try:
                return float(s)
            except Exception:
                return s
    
    obs_df[env_col] = obs_df[env_col].apply(_safe_env_vals)
    cfg_df[cfg_env_col] = cfg_df[cfg_env_col].apply(_safe_env_vals)
    
    env_ids = sorted(set(obs_df[env_col].dropna().unique()))
    environments = {}
    
    for env_id in env_ids:
        env_obs = obs_df[obs_df[env_col] == env_id]
        boundary = None
        obstacles = []
        
        for _, row in env_obs.iterrows():
            try:
                if centerx_col is None or centery_col is None or pd.isna(row[centerx_col]) or pd.isna(row[centery_col]):
                    continue
                if radius_col is None or pd.isna(row[radius_col]):
                    continue
                
                if centerz_col is not None and centerz_col in row.index and not pd.isna(row[centerz_col]):
                    center = np.array([float(row[centerx_col]), float(row[centery_col]), float(row[centerz_col])], dtype=float)
                else:
                    center = np.array([float(row[centerx_col]), float(row[centery_col])], dtype=float)
                
                radius = float(row[radius_col])
                is_boundary = False
                
                if isboundary_col is not None and isboundary_col in row.index and not pd.isna(row[isboundary_col]):
                    is_boundary = str(row[isboundary_col]).strip().upper() in ('TRUE', '1', 'YES', 'Y', 'T')
                
                if is_boundary:
                    boundary = {'center': center, 'radius': radius}
                else:
                    obstacles.append({'center': center, 'radius': radius})
            except Exception as ex:
                warnings.warn(f"Skipping a row in env {env_id} due to error: {ex}")
                continue
        
        cfg_rows = cfg_df[cfg_env_col] == env_id
        if cfg_rows.sum() == 0:
            warnings.warn(f"No start/goal entry found for environment {env_id}.")
            continue
        
        cfg_row = cfg_df[cfg_rows].iloc[0]
        
        try:
            if startz_col and (startz_col in cfg_row.index and not pd.isna(cfg_row[startz_col])):
                start = [float(cfg_row[startx_col]), float(cfg_row[starty_col]), float(cfg_row[startz_col])]
                goal = [float(cfg_row[goalx_col]), float(cfg_row[goaly_col]), float(cfg_row[goalz_col])]
            else:
                start = [float(cfg_row[startx_col]), float(cfg_row[starty_col])]
                goal = [float(cfg_row[goalx_col]), float(cfg_row[goaly_col])]
        except Exception as ex:
            warnings.warn(f"Failed to parse start/goal for environment {env_id}: {ex}")
            continue
        
        if boundary is None:
            warnings.warn(f"Environment {env_id} has no detected boundary.")
            continue
        
        environments[env_id] = {
            'obstacles': obstacles,
            'boundary': boundary,
            'start': start,
            'goal': goal
        }
    
    return environments




def plot_2d_environment(env, path, K, env_id, title=""):
    """Plot 2D environment with obstacles, start, goal, and path."""
    fig, ax = plt.subplots(figsize=(10, 10))
    
    boundary_circle = Circle(env['boundary']['center'], env['boundary']['radius'],
                            fill=False, edgecolor='black', linewidth=2, label='Boundary')
    ax.add_patch(boundary_circle)
    
    for obs in env['obstacles']:
        obs_circle = Circle(obs['center'], obs['radius'], fill=True, 
                           facecolor='red', alpha=0.3, edgecolor='red', linewidth=1)
        ax.add_patch(obs_circle)
    
    start = env['start']
    goal = env['goal']
    ax.plot(start[0], start[1], 'go', markersize=12, label='Start', zorder=5)
    ax.plot(goal[0], goal[1], 'b*', markersize=20, label='Goal', zorder=5)
    
    if len(path)>0:
        path_arr = np.array(path)
        ax.plot(path_arr[:, 0], path_arr[:, 1], 'b-', linewidth=1.5, label='Path', alpha=0.7, zorder=3)
        ax.plot(path_arr[:, 0], path_arr[:, 1], 'b.', markersize=3, alpha=0.5)
    
    ax.set_xlim(env['boundary']['center'][0] - env['boundary']['radius'] - 1,
               env['boundary']['center'][0] + env['boundary']['radius'] + 1)
    ax.set_ylim(env['boundary']['center'][1] - env['boundary']['radius'] - 1,
               env['boundary']['center'][1] + env['boundary']['radius'] + 1)
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.3)
    ax.legend()
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_title(f"Case 4.{int(env_id)} - {title} (K={K})")
    
    return fig


def plot_2d_phi_field(env, path, K, env_id, title=""):
    """Plot phi field as heatmap with trajectory overlay."""
    planner = NavigationFieldPlanner(env['obstacles'], env['boundary'], K=K)
    planner.goal = np.array(env['goal'])
    
    x_range = [env['boundary']['center'][0] - env['boundary']['radius'],
               env['boundary']['center'][0] + env['boundary']['radius']]
    y_range = [env['boundary']['center'][1] - env['boundary']['radius'],
               env['boundary']['center'][1] + env['boundary']['radius']]
    
    X, Y, Z = planner.compute_phi_field_2d(x_range, y_range, resolution=0.15)
    
    fig, ax = plt.subplots(figsize=(10, 10))
    
    Z_plot = Z
    im = ax.contourf(X, Y, Z_plot, levels=30, cmap='viridis')
    contours = ax.contour(X, Y, Z_plot, levels=10, colors='white', alpha=0.3, linewidths=0.5)
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label('φ')
    
    for obs in env['obstacles']:
        circle = Circle(obs['center'], obs['radius'], fill=True, 
                       facecolor='red', alpha=0.5, edgecolor='darkred', linewidth=1)
        ax.add_patch(circle)
    
    boundary_circle = Circle(env['boundary']['center'], env['boundary']['radius'],
                            fill=False, edgecolor='black', linewidth=2, linestyle='--')
    ax.add_patch(boundary_circle)
    
    if len(path)>0:
        path_arr = np.array(path)
        ax.plot(path_arr[:, 0], path_arr[:, 1], 'cyan', linewidth=2, label='Path')
        ax.plot(env['start'][0], env['start'][1], 'go', markersize=10, label='Start')
        ax.plot(env['goal'][0], env['goal'][1], 'b*', markersize=15, label='Goal')
    
    ax.set_xlim(x_range)
    ax.set_ylim(y_range)
    ax.set_aspect('equal')
    ax.legend()
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_title(f"Navigation Field φ - Case 4.{int(env_id)} (K={K})")
    
    return fig


def plot_3d_environment(env, path, K, env_id, title=""):
    """Plot 3D environment with obstacles, start, goal, and path."""
    fig = plt.figure(figsize=(12, 10))
    ax = fig.add_subplot(111, projection='3d')
    
    u = np.linspace(0, 2 * np.pi, 15)
    v = np.linspace(0, np.pi, 8)
    
    for obs in env['obstacles']:
        x = obs['center'][0] + obs['radius'] * np.outer(np.cos(u), np.sin(v))
        y = obs['center'][1] + obs['radius'] * np.outer(np.sin(u), np.sin(v))
        z = obs['center'][2] + obs['radius'] * np.outer(np.ones(np.size(u)), np.cos(v))
        ax.plot_surface(x, y, z, alpha=0.2, color='red')
    
    x_bound = env['boundary']['center'][0] + env['boundary']['radius'] * np.outer(np.cos(u), np.sin(v))
    y_bound = env['boundary']['center'][1] + env['boundary']['radius'] * np.outer(np.sin(u), np.sin(v))
    z_bound = env['boundary']['center'][2] + env['boundary']['radius'] * np.outer(np.ones(np.size(u)), np.cos(v))
    ax.plot_surface(x_bound, y_bound, z_bound, alpha=0.05, color='gray')
    
    ax.scatter(*env['start'], color='green', s=100, label='Start', marker='o')
    ax.scatter(*env['goal'], color='blue', s=200, label='Goal', marker='*')
    
    if len(path)>0:
        path_arr = np.array(path)
        ax.plot(path_arr[:, 0], path_arr[:, 1], path_arr[:, 2], 'b-', linewidth=1.5, label='Path', alpha=0.7)
    
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    ax.set_title(f"Case 4.{int(env_id)} - {title} (K={K})")
    ax.legend()
    
    return fig

def plot_3d_phi_field(env, path, K, env_id, title="", z_slice_offset=0):
    """
    Plot 3D phi field using coordinate slices with trajectory overlay.
    Visualizes phi using a z-slice colored by phi values.
    
    Parameters:
    -----------
    env : dict
        Environment with obstacles, boundary, start, goal
    path : list
        Trajectory points
    K : float
        Navigation function parameter
    env_id : int or str
        Environment ID
    title : str
        Title suffix
    z_slice_offset : float
        Offset from boundary center z for slice location (default: 0)
    """
    planner = NavigationFieldPlanner(env['obstacles'], env['boundary'], K=K)
    planner.goal = np.array(env['goal'])
    
    # Define 3D grid bounds
    x_range = [env['boundary']['center'][0] - env['boundary']['radius'],
               env['boundary']['center'][0] + env['boundary']['radius']]
    y_range = [env['boundary']['center'][1] - env['boundary']['radius'],
               env['boundary']['center'][1] + env['boundary']['radius']]
    z_range = [env['boundary']['center'][2] - env['boundary']['radius'],
               env['boundary']['center'][2] + env['boundary']['radius']]
    
    resolution = 0.2
    x = np.arange(x_range[0], x_range[1], resolution)
    y = np.arange(y_range[0], y_range[1], resolution)
    z = np.arange(z_range[0], z_range[1], resolution)
    
    X, Y, Z = np.meshgrid(x, y, z, indexing='ij')
    Phi = np.zeros_like(X)
    
    # Compute phi over 3D grid
    for i in range(X.shape[0]):
        for j in range(X.shape[1]):
            for k in range(X.shape[2]):
                q = np.array([X[i, j, k], Y[i, j, k], Z[i, j, k]])
                try:
                    Phi[i, j, k] = planner.phi(q)
                except:
                    Phi[i, j, k] = np.nan
    
    fig = plt.figure(figsize=(14, 10))
    ax = fig.add_subplot(111, projection='3d')
    
    # Determine z-slice location
    z_slice_z = env['boundary']['center'][2] + z_slice_offset
    z_slice_idx = np.argmin(np.abs(z - z_slice_z))
    Z_slice = Phi[:, :, z_slice_idx]
    X_slice = X[:, :, z_slice_idx]
    Y_slice = Y[:, :, z_slice_idx]
    
    # Normalize phi values for colormap
    phi_min = np.nanmin(Z_slice)
    phi_max = np.nanmax(Z_slice)
    Z_norm = (Z_slice - phi_min) / (phi_max - phi_min + 1e-10)
    
    # Plot the z-slice as a colored surface
    surf = ax.plot_surface(X_slice, Y_slice, np.ones_like(Z_slice) * z[z_slice_idx],
                          facecolors=plt.cm.viridis(Z_norm),
                          shade=False, alpha=0.75, rstride=2, cstride=2, 
                          linewidth=0, antialiased=True)
    
    # Add colorbar for phi values
    sm = plt.cm.ScalarMappable(cmap=plt.cm.viridis, 
                               norm=plt.Normalize(vmin=phi_min, vmax=phi_max))
    sm.set_array([])
    cbar = plt.colorbar(sm, ax=ax, pad=0.1, shrink=0.8)
    cbar.set_label('φ (Potential)', rotation=270, labelpad=20, fontsize=10)
    
    # Plot obstacles as spheres
    u = np.linspace(0, 2 * np.pi, 12)
    v = np.linspace(0, np.pi, 8)
    
    for obs in env['obstacles']:
        x_obs = obs['center'][0] + obs['radius'] * np.outer(np.cos(u), np.sin(v))
        y_obs = obs['center'][1] + obs['radius'] * np.outer(np.sin(u), np.sin(v))
        z_obs = obs['center'][2] + obs['radius'] * np.outer(np.ones(np.size(u)), np.cos(v))
        ax.plot_surface(x_obs, y_obs, z_obs, alpha=0.2, color='red', edgecolor='none')
    
    # Plot boundary sphere
    x_bound = env['boundary']['center'][0] + env['boundary']['radius'] * np.outer(np.cos(u), np.sin(v))
    y_bound = env['boundary']['center'][1] + env['boundary']['radius'] * np.outer(np.sin(u), np.sin(v))
    z_bound = env['boundary']['center'][2] + env['boundary']['radius'] * np.outer(np.ones(np.size(u)), np.cos(v))
    ax.plot_surface(x_bound, y_bound, z_bound, alpha=0.05, color='gray', edgecolor='none')
    
    # Plot trajectory
    if len(path) > 0:
        path_arr = np.array(path)
        ax.plot(path_arr[:, 0], path_arr[:, 1], path_arr[:, 2], 'cyan', linewidth=2.5, 
               label='Path', zorder=10)
        ax.scatter(*env['start'], color='green', s=120, label='Start', marker='o', zorder=11)
        ax.scatter(*env['goal'], color='blue', s=200, label='Goal', marker='*', zorder=11)
    
    ax.set_xlabel('X', fontsize=10)
    ax.set_ylabel('Y', fontsize=10)
    ax.set_zlabel('Z', fontsize=10)
    ax.set_title(f"Navigation Field φ - Case 4.{int(env_id)} (K={K})\nz-slice at z={z[z_slice_idx]:.2f}", 
                fontsize=11)
    ax.legend(loc='upper left', fontsize=9)
    ax.set_xlim(x_range)
    ax.set_ylim(y_range)
    ax.set_zlim(z_range)
    
    return fig

if __name__ == "__main__":
    # Key Parameters for Analyzing
    lamda = 1               # lamda (like Scaling factor for beta)
    K_2d = [2, 10]          # K_2d : Number of K values to try for 2d cases
    K_3d = [3, 10]          # K_3d Number of K values to try for 3d cases

    print("=" * 70)
    print("NAVIGATION FIELD PATH PLANNING - TASK 4")
    print("=" * 70)
    
    # DEBUG FLAG - Set to True to see detailed debug output for failures
    DEBUG_FLAG = False  # Change to True to enable debugging
    
    print("\n[LOADING 2D ENVIRONMENTS]")
    try:
        envs_2d = load_environments('Task 4a Test Cases.csv')
        print(f"✓ Successfully loaded {len(envs_2d)} 2D environments")
    except Exception as e:
        print(f"✗ Error loading 2D environments: {e}")
        import traceback
        traceback.print_exc()
        envs_2d = {}
    
    print("\n[LOADING 3D ENVIRONMENTS]")
    try:
        envs_3d = load_environments('Task 4b Test Cases.csv')
        print(f"✓ Successfully loaded {len(envs_3d)} 3D environments")
    except Exception as e:
        print(f"✗ Error loading 3D environments: {e}")
        import traceback
        traceback.print_exc()
        envs_3d = {}
    
    print("\n" + "=" * 70)
    print("2D ENVIRONMENTS RESULTS")
    print("=" * 70)



    for K_val in K_2d:
        print(f"\n--- Testing with K = {K_val} ---")
        for env_id in sorted(envs_2d.keys()):
            
            env = envs_2d[env_id]

            planner = NavigationFieldPlanner(env['obstacles'], env['boundary'], K=K_val, lamda=lamda)
            
            beta_val_start = planner.beta(q=env['start'])
            beta_val_goal = planner.beta(q=env['goal'])
  

            if beta_val_start < 0:
                print(f"  Case 4.{int(env_id)} | Start Value Not Valid (Inside Obstacle or Outside Boundary)")
                continue
            if beta_val_goal < 0:
                print(f"  Case 4.{int(env_id)} | Goal Value Not Valid (Inside Obstacle or Outside Boundary)")
                continue

            path, converged, iterations = planner.plan(
                env['start'], env['goal'], 
                step_size=0.01, max_iterations=50000, goal_threshold=0.1, debug=DEBUG_FLAG
            )

           
            if path:
                path_length = sum(np.linalg.norm(path[i+1] - path[i]) for i in range(len(path)-1))
            else:
                path_length = 0

            
            status = "✓ CONVERGED" if converged else "✗ FAILED"
            print(f"  Case 4.{int(env_id)}: {status} | Steps: {iterations:5d} | Path length: {path_length:7.2f} | End Point: {path[-1]} | lamda: {lamda}")
            
            fig1 = plot_2d_environment(env, path, K_val, env_id, "Trajectory")
            plt.tight_layout()
            plt.savefig(f'nav_field_2d_case_4_{int(env_id)}_K{K_val}_path.png', dpi=150, bbox_inches='tight')
            plt.close(fig1)
            
            fig2 = plot_2d_phi_field(env, path, K_val, env_id, "Potential Field")
            plt.tight_layout()
            plt.savefig(f'nav_field_2d_case_4_{int(env_id)}_K{K_val}_field.png', dpi=150, bbox_inches='tight')
            plt.close(fig2)

            
        
    print("\n" + "=" * 70)
    print("3D ENVIRONMENTS RESULTS")
    print("=" * 70)
    
    for K_val in K_3d:
        print(f"\n--- Testing with K = {K_val} ---")
        for env_id in sorted(envs_3d.keys()):
            
            env = envs_3d[env_id]
            planner = NavigationFieldPlanner(env['obstacles'], env['boundary'], K=K_val, lamda=lamda)
            

            beta_val_start = planner.beta(q=env['start'])
            beta_val_goal = planner.beta(q=env['goal'])

            if beta_val_start < 0:
                print(f"  Case 4.{int(env_id)} | Start Value Not Valid (Inside Obstacle or Outside Boundary)")
                continue
            if beta_val_goal < 0:
                print(f"  Case 4.{int(env_id)} | Goal Value Not Valid (Inside Obstacle or Outside Boundary)")
                continue

            path, converged, iterations= planner.plan(
                env['start'], env['goal'], 
                step_size=0.01, max_iterations=100000, goal_threshold=0.1, debug=DEBUG_FLAG
            )

                            
            if path:
                path_length = sum(np.linalg.norm(path[i+1] - path[i]) for i in range(len(path)-1))
            else:
                path_length = 0

            
            status = "✓ CONVERGED" if converged else "✗ FAILED"
            print(f"  Case 4.{int(env_id)}: {status} | Steps: {iterations:5d} | Path length: {path_length:7.2f} | End Point: {path[-1]} | lamda: {lamda}")
            
            
            fig = plot_3d_environment(env, path, K_val, env_id, "Trajectory")
            plt.tight_layout()
            plt.savefig(f'nav_field_3d_case_4_{int(env_id)}_K{K_val}_path.png', dpi=150, bbox_inches='tight')
            plt.close(fig)


            fig = plot_3d_phi_field(env, path, K_val, env_id, "Potential Field", z_slice_offset=0)
            plt.tight_layout()
            plt.savefig(f'nav_field_3d_case_4_{int(env_id)}_K{K_val}_field.png', dpi=150, bbox_inches='tight')
            plt.close(fig)

    
    print("\n" + "=" * 70)
    print("ANALYSIS COMPLETE - Plots saved as PNG files")
    print("=" * 70)

