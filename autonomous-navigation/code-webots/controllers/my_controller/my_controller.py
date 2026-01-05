import math
import matplotlib.pyplot as plt
from controller import Supervisor

# Import Custom Modules
from rrt_controller import RRTPlanner
from particle_filter import ParticleFilter
from grid_mapper import OccupancyGridMapper

class TurtleBotController:
    """
    Main Controller for TurtleBot3 Burger in Webots.
    Integrates RRT Path Planning, Particle Filter Localization, and Occupancy Grid Mapping.
    """
    def __init__(self):
        # Initialize Supervisor Node
        self.robot = Supervisor()
        self.timestep = int(self.robot.getBasicTimeStep())
        self.supervisor_node = self.robot.getFromDef("TurtleBot3Burger")

        if self.supervisor_node is None:
            print("ERROR: Could not find node with DEF 'TurtleBot3Burger'!")
            print("Please set the DEF name in the Webots Scene Tree.")

        # --- SENSORS & ACTUATORS ---
        self._init_motors()
        self._init_sensors()

        # --- NAVIGATION STATE ---
        self.path = None
        self.pose_x = 0.0
        self.pose_y = 0.0
        self.pose_theta = 0.0
        self.prev_left_enc = 0.0
        self.prev_right_enc = 0.0
        self.last_min_dist = 10.0  # For Safety Logic
        self.is_recovering = False # For Smart Recovery Hysteresis

        # --- ROBOT CONSTANTS ---
        self.WHEEL_RADIUS = 0.033   # r (meters)
        self.AXLE_LENGTH = 0.160    # L (meters)
        self.MAX_SPEED = 6.67       # rad/s

        # --- MAP DEFINITIONS ---
        self.obstacle_map = self._define_obstacle_map()

        # --- MODULES ---
        # Initialize Pose (from Ground Truth for clean start)
        initial_pos = self.supervisor_node.getPosition()
        self.pose_x, self.pose_y = initial_pos[0], initial_pos[1]
        self.pose_theta = self.get_simulation_yaw()

        # 1. Particle Filter (Localization)
        self.pf = ParticleFilter(200, self.obstacle_map, self.pose_x, self.pose_y, self.pose_theta)
        
        # 2. Occupancy Grid Mapper (Mapping)
        self.mapper = OccupancyGridMapper(x_lim=(-1.0, 2.0), y_lim=(-1.0, 2.0), resolution=0.03)

    def _init_motors(self):
        self.left_motor = self.robot.getDevice('left wheel motor')
        self.right_motor = self.robot.getDevice('right wheel motor')
        self.left_motor.setPosition(float('inf'))
        self.right_motor.setPosition(float('inf'))
        self.left_motor.setVelocity(0.0)
        self.right_motor.setVelocity(0.0)

    def _init_sensors(self):
        # LiDAR
        self.lidar = self.robot.getDevice('LDS-01')
        if self.lidar:
            self.lidar.enable(self.timestep)
            self.lidar.enablePointCloud()
        else:
            print("WARNING: LiDAR not found!")

        # Encoders
        self.left_ps = self.robot.getDevice('left wheel sensor')
        self.right_ps = self.robot.getDevice('right wheel sensor')
        self.left_ps.enable(self.timestep)
        self.right_ps.enable(self.timestep)

    def _define_obstacle_map(self):
        """ Hardcoded Vector Map for Collision Checking & Localization """
        return [
            [(1.510, 1.510), (1.510, 1.500), (-0.510, 1.500), (-0.510, 1.510), (1.510, 1.510)], # Top Border
            [(1.510, -0.500), (1.510, -0.510), (-0.510, -0.510), (-0.510, -0.500), (1.510, -0.500)], # Bottom
            [(-0.500, 1.500), (-0.500, -0.500), (-0.510, -0.500), (-0.510, 1.500), (-0.500, 1.500)], # Left
            [(1.510, 1.500), (1.510, -0.500), (1.500, -0.500), (1.500, 1.500), (1.510, 1.500)], # Right
            [(0.175, 0.500), (0.205, 0.500), (0.205, -0.500), (0.175, -0.500), (0.175, 0.500)],
            [(-0.250, 0.965), (-0.250, 0.995), (0.750, 0.995), (0.750, 0.965), (-0.250, 0.965)],
            [(0.485, 1.480), (0.515, 1.480), (0.515, 0.480), (0.485, 0.480), (0.485, 1.480)],
            [(1.085, 1.480), (1.115, 1.480), (1.115, 0.480), (1.085, 0.480), (1.085, 1.480)],
            [(0.735, 0.515), (0.765, 0.515), (0.765, -0.235), (0.735, -0.235), (0.735, 0.515)],
            [(1.500, 0.015), (1.500, -0.015), (0.500, -0.015), (0.500, 0.015), (1.500, 0.015)],
        ]
       

    # --- UTILITIES ---
    def get_simulation_yaw(self):
        """ Returns current yaw from Supervisor (Ground Truth) """
        R = self.supervisor_node.getOrientation()
        yaw = math.atan2(R[1], R[0])
        return -yaw

    def set_speed(self, v, omega):
        """ Differential Drive Inverse Kinematics """
        v_left = (v - (omega * self.AXLE_LENGTH / 2.0)) / self.WHEEL_RADIUS
        v_right = (v + (omega * self.AXLE_LENGTH / 2.0)) / self.WHEEL_RADIUS
        
        # Clamp Speeds
        v_left = max(min(v_left, self.MAX_SPEED), -self.MAX_SPEED)
        v_right = max(min(v_right, self.MAX_SPEED), -self.MAX_SPEED)
        
        self.left_motor.setVelocity(v_left)
        self.right_motor.setVelocity(v_right)

    def update_odometry(self, use_particle_filter=True):
        """ Updates Robot Pose using Encoders + Particle Filter Integration """
        # 1. Read Encoders
        curr_left_enc = self.left_ps.getValue()
        curr_right_enc = self.right_ps.getValue()

        # 2. Calculate Delta
        delta_left = (curr_left_enc - self.prev_left_enc) * self.WHEEL_RADIUS
        delta_right = (curr_right_enc - self.prev_right_enc) * self.WHEEL_RADIUS
        
        self.prev_left_enc = curr_left_enc
        self.prev_right_enc = curr_right_enc

        # 3. Compute Displacement
        ds = (delta_right + delta_left) / 2.0
        d_theta = (delta_right - delta_left) / self.AXLE_LENGTH

        if use_particle_filter:
            # --- PARTICLE FILTER UPDATE ---
            # Predict movement
            self.pf.motion_update(ds, d_theta)
            
            # Use Mean Estimate as Robot Belief
            est_x, est_y, est_theta = self.pf.get_estimated_pose()
            self.pose_x, self.pose_y, self.pose_theta = est_x, est_y, est_theta
            
        else:
            # --- STANDARD ODOMETRY ---
            self.pose_x += ds * math.cos(self.pose_theta + (d_theta / 2.0))
            self.pose_y += ds * math.sin(self.pose_theta + (d_theta / 2.0))
            self.pose_theta += d_theta
            # Normalize Theta
            self.pose_theta = math.atan2(math.sin(self.pose_theta), math.cos(self.pose_theta))

    # --- MAIN TASKS ---
    
    def run_square_path(self):
        """ Task 1: Open-loop square path execution for odometry testing """
        linear_speed = 0.2
        segment_dist = 1
        turn_speed = 0.5
        turn_angle = 1.5708 # 90 degrees
        
        time_forward = segment_dist / linear_speed
        time_turn = turn_angle / turn_speed
        
        state = "forward"
        side_count = 0
        start_time = self.robot.getTime()
        
        print("Starting Square Path with Odometry...")

        while self.robot.step(self.timestep) != -1:
            self.update_odometry(use_particle_filter=False)
            
            # --- VALIDATION ---
            actual_pos = self.supervisor_node.getPosition()
            actual_yaw = self.get_simulation_yaw()
            
            print(f"Odom: [{self.pose_x:.2f}, {self.pose_y:.2f}, {self.pose_theta:.2f}] | "
                  f"Gt: [{actual_pos[0]:.2f}, {actual_pos[1]:.2f}, {actual_yaw:.2f}]")
                  
            # --- MOTION LOGIC ---
            current_time = self.robot.getTime()
            elapsed = current_time - start_time
            
            if side_count >= 4:
                self.set_speed(0, 0)
                print(f"Final Pose: x={self.pose_x:.3f}, y={self.pose_y:.3f}, th={self.pose_theta:.3f}")
                break

            if state == "forward":
                self.set_speed(linear_speed, 0)
                if elapsed >= time_forward:
                    start_time = self.robot.getTime()
                    state = "turn"
            
            elif state == "turn":
                self.set_speed(0, turn_speed) 
                if elapsed >= time_turn:
                    start_time = self.robot.getTime()
                    state = "forward"
                    side_count += 1

    def get_feature_map(self):
        """
        Generates a Vector Map of all obstacles.
        Self-contained: No external helper functions required.
        """
        obstacles = []
        
        root_node = self.robot.getRoot()
        children = root_node.getField('children')
        
        for i in range(children.getCount()):
            node = children.getMFNode(i)
            def_name = node.getDef().lower()
            type_name = node.getTypeName()
            
            # --- CASE 1: Standard Internal Walls ---
            if "wall" in def_name:
                pos = node.getPosition()
                rot = node.getField("rotation").getSFRotation()
                size = node.getField("size").getSFVec3f()
                
                yaw = rot[3] if rot[2] > 0 else -rot[3]
                if abs(rot[2]) < 0.1: yaw = 0 
                
                half_l = size[0] / 2.0
                half_w = size[1] / 2.0
                
                # Local corners (Clockwise)
                local_corners = [
                    (half_l, half_w), (half_l, -half_w), 
                    (-half_l, -half_w), (-half_l, half_w), (half_l, half_w)
                ]
                
                # Transform to Global (Math inlined here)
                global_corners = []
                cos_t = math.cos(yaw)
                sin_t = math.sin(yaw)
                
                for cx, cy in local_corners:
                    # Rotate
                    rx = cx * cos_t - cy * sin_t
                    ry = cx * sin_t + cy * cos_t
                    # Translate
                    global_corners.append((rx + pos[0], ry + pos[1]))
                
                obstacles.append(global_corners)

            # --- CASE 2: RectangleArena Boundary ---
            elif type_name == "RectangleArena":
                floor_size = node.getField("floorSize").getSFVec2f()
                pos = node.getPosition()
                rot = node.getField("rotation").getSFRotation()
                yaw = rot[3] if rot[2] > 0 else -rot[3]
                
                # Get actual wall thickness
                thickness_field = node.getField("wallThickness")
                thickness = thickness_field.getSFFloat() if thickness_field else 0.1
                
                w, h = floor_size[0], floor_size[1]
                
                # Offsets for 4 border walls
                walls_defs = [
                    (0, h/2.0 + thickness/2.0,  w + thickness*2, thickness), # Top
                    (0, -h/2.0 - thickness/2.0, w + thickness*2, thickness), # Bottom
                    (-w/2.0 - thickness/2.0, 0, thickness, h),               # Left
                    (w/2.0 + thickness/2.0, 0,  thickness, h)                # Right
                ]
                
                for wx, wy, wl, ww in walls_defs:
                    hl, hw = wl / 2.0, ww / 2.0
                    local_corners = [
                        (hl, hw), (hl, -hw), (-hl, -hw), (-hl, hw), (hl, hw)
                    ]
                    
                    final_corners = []
                    cos_t = math.cos(yaw)
                    sin_t = math.sin(yaw)
                    
                    for cx, cy in local_corners:
                        # 1. Position relative to Arena Center
                        arena_rel_x = wx + cx
                        arena_rel_y = wy + cy
                        
                        # 2. Rotate by Arena Yaw
                        rot_x = arena_rel_x * cos_t - arena_rel_y * sin_t
                        rot_y = arena_rel_x * sin_t + arena_rel_y * cos_t
                        
                        # 3. Translate by Arena Position
                        final_corners.append((rot_x + pos[0], rot_y + pos[1]))
                        
                    obstacles.append(final_corners)

        # Print for verification
        print("self.obstacle_map = [")
        for obs in obstacles:
            formatted = ", ".join([f"({x:.3f}, {y:.3f})" for x, y in obs])
            print(f"    [{formatted}],")
        print("]")
        
        return obstacles


    def run_path_planning(self):
        """ Executes RRT to find a path from Current Pose to Goal """
        start_pos = (self.pose_x, self.pose_y)
        goal_pos = (1.0, 1.0) 
        
        print(f"Planning Path: {start_pos} -> {goal_pos}")
        planner = RRTPlanner(self.obstacle_map, boundary_x=(-0.5, 1.5), boundary_y=(-0.5, 1.5))
        self.path = planner.plan(start_pos, goal_pos)
        
        if self.path:
            print(f"Path Found: {len(self.path)} waypoints")
        else:
            print("Failed to find path.")

    def run_path_execution(self, enable_avoidance=True):
        """ 
        Main Execution Loop.
        Follows the planned path while performing Localization (PF) and Mapping (Grid).
        Includes 'Smart Recovery' obstacle avoidance.
        """
        if not hasattr(self, 'path') or not self.path:
            print("Error: No path to execute!")
            return

        print(f"--- EXECUTING PATH (Avoidance: {enable_avoidance}) ---")
        
        drift_history = [] 
        Kp_ang = 1.0       
        MAX_LINEAR_V = 0.2  

        # Skip start point (Index 0)
        for i in range(1, len(self.path)):
            target = self.path[i]
            # Stricter threshold for final goal
            DIST_THRESHOLD = 0.01 if i == len(self.path)-1 else 0.05
            
            print(f"\n>> Waypoint {i}: ({target[0]:.3f}, {target[1]:.3f})")

            while self.robot.step(self.timestep) != -1:
                # ------------------------------------------------------
                # 1. UPDATE STATE (PF + Odom)
                # ------------------------------------------------------
                self.update_odometry(use_particle_filter=enable_avoidance)
                
                # Perform PF Correction & Mapping if enabled
                if enable_avoidance:
                    scan = self.lidar.getRangeImage()
                    if scan:
                        # Localization Update
                        self.pf.measurement_update(scan)
                        self.pf.resample()
                        
                        # Sync Belief
                        est_x, est_y, est_theta = self.pf.get_estimated_pose()
                        self.pose_x, self.pose_y, self.pose_theta = est_x, est_y, est_theta
                        
                        # Mapping Update (Rotate scan by 180 deg if needed)
                        map_theta = est_theta + math.pi 
                        self.mapper.update(est_x, est_y, map_theta, scan)

                # ------------------------------------------------------
                # 2. NAVIGATION CONTROL
                # ------------------------------------------------------
                curr_x, curr_y, curr_theta = self.pose_x, self.pose_y, self.pose_theta
                
                # Ground Truth for Analysis
                gt_pos = self.supervisor_node.getPosition()
                
                dx = target[0] - curr_x
                dy = target[1] - curr_y
                dist_error = math.hypot(dx, dy)
                
                # Snapshot Logic (Optional for Visuals)
                if i == 1 and dist_error < 0.1: self.visualize_snapshot("PF_Start.png")
                if i == 20 and dist_error < 0.1: self.visualize_snapshot("PF_Middle.png")
                if i == 28 and dist_error < 0.05: self.visualize_snapshot("PF_End.png")
                
                # Check Arrival
                if dist_error < DIST_THRESHOLD:
                    break 
                
                # Compute Heading Control
                desired_heading = math.atan2(dy, dx)
                heading_error = desired_heading - curr_theta
                # Normalize [-pi, pi]
                heading_error = math.atan2(math.sin(heading_error), math.cos(heading_error))
                
                # Default Pure Pursuit
                if abs(heading_error) > 0.2:
                    v = 0.0
                    omega = 1.0 if heading_error > 0 else -1.0
                else:
                    v = MAX_LINEAR_V
                    omega = Kp_ang * heading_error

                # ------------------------------------------------------
                # 3. REACTIVE OBSTACLE AVOIDANCE (Smart Recovery)
                # ------------------------------------------------------
                if enable_avoidance and dist_error >= 0.15:
                    scan = self.lidar.getRangeImage()
                    
                    # Helper: Get min distance in a sector
                    def get_min(start, end):
                        if start > end: indices = list(range(start, 360)) + list(range(0, end))
                        else: indices = range(start, end)
                        valid = [scan[k] for k in indices if not math.isinf(scan[k])]
                        return min(valid) if valid else 10.0

                    closest_front = get_min(170, 190) # Front is ~180 deg in Webots LDS
                    closest_rear  = get_min(350, 10) 
                    closest_left  = get_min(260, 280)
                    closest_right = get_min(80, 100)

                    # Hysteresis Logic
                    if closest_front < 0.18: self.is_recovering = True
                    elif closest_front > 0.35: self.is_recovering = False

                    if self.is_recovering:
                        # RECOVERY MODE
                        if closest_rear > 0.15:
                            v = -0.10   
                            # Reverse & Pivot away from nearest wall
                            if closest_left > closest_right:
                                omega = -0.5 if closest_right > 0.25 else 0.0
                            else:
                                omega = 0.5 if closest_left > 0.25 else 0.0
                        else:
                            # Trapped: Spin in place
                            v = 0.0
                            omega = 1.0 if closest_left > closest_right else -1.0
                            
                    elif closest_front < 0.40:
                        # APPROACH MODE: Slow down
                        safety_factor = max(0.0, min(1.0, (closest_front - 0.18) / 0.22))
                        v = v * safety_factor
                        if v < 0.02: # Anti-Stall
                            v = 0.0
                            if abs(heading_error) < 0.5:
                                 self.is_recovering = True 
                                 v = -0.05
                                 omega = 0.0
                            else:
                                 omega = 1.0 if heading_error > 0 else -1.0

                self.set_speed(v, omega)

            # ------------------------------------------------------
            # 4. DRIFT ANALYSIS
            # ------------------------------------------------------
            drift = math.hypot(gt_pos[0] - self.pose_x, gt_pos[1] - self.pose_y)
            drift_history.append(drift)
            print(f"   [Arrived] Belief:({self.pose_x:.2f}, {self.pose_y:.2f}) | Drift: {drift:.4f}m")

        self.set_speed(0, 0)
        print("\n--- MISSION COMPLETE ---")
        print(f"Avg Drift: {sum(drift_history)/len(drift_history):.4f} m")
        self.mapper.plot()

    def visualize_snapshot(self, filename="snapshot.png"):
        """ Saves a plot of Particles, LiDAR, and Robot Pose """
        plt.figure(figsize=(10, 10))
        
        # 1. Particles
        px = [p.x for p in self.pf.particles]
        py = [p.y for p in self.pf.particles]
        plt.scatter(px, py, c='blue', s=2, alpha=0.3, label='Particles')

        # 2. LiDAR Cloud
        scan = self.lidar.getRangeImage()
        lidar_x, lidar_y = [], []
        if scan:
            angles = [i * (2 * math.pi / len(scan)) for i in range(len(scan))]
            for r, angle in zip(scan, angles):
                if not math.isinf(r) and r < 2.0:
                    gx = self.pose_x + r * math.cos(self.pose_theta + angle)
                    gy = self.pose_y + r * math.sin(self.pose_theta + angle)
                    lidar_x.append(gx)
                    lidar_y.append(gy)
            plt.scatter(lidar_x, lidar_y, c='cyan', s=5, label='LiDAR Hits')

        # 3. Robot Poses
        plt.plot(self.pose_x, self.pose_y, 'gx', markersize=12, markeredgewidth=3, label='Robot Belief')
        gt_pos = self.supervisor_node.getPosition()
        plt.plot(gt_pos[0], gt_pos[1], 'r^', markersize=10, label='Ground Truth')

        # 4. Map Context
        plt.plot([-0.5, 1.5, 1.5, -0.5, -0.5], [-0.5, -0.5, 1.5, 1.5, -0.5], 'k-', linewidth=2)
        plt.legend()
        plt.title(f"State Estimation: ({self.pose_x:.2f}, {self.pose_y:.2f})")
        plt.axis('equal')
        plt.grid(True)
        plt.savefig(filename)
        plt.close()
        print(f"Snapshot saved: {filename}")

if __name__ == "__main__":
    controller = TurtleBotController()
    
    # 1. Define Path (Hardcoded from RRT or Calculated)
    # You can un-comment run_path_planning() to generate a new one
    # controller.run_square_path()
    # controller.get_feature_map()
    # controller.run_path_planning() 
    
    # Pre-calculated RRT Path (from successful run)
    controller.path = [(0.0, 0.0), (-0.00711977923913291, 0.14983093386742943), (-0.010767429965140128, 0.2997865761226679), (0.0509700168000925, 0.4364924196953187), (-0.0363243484990939, 0.5584747700047474), (-0.007655068367888984, 0.7057095226168889), (0.01274953435299946, 0.8543152162756539), (0.16272083912049415, 0.857249112377295), (0.26408390656237346, 0.7466800002402563), (0.36561020631669944, 0.8570992488257939), (0.3819443874515055, 0.7079912526396224), (0.2867611518145723, 0.5920595846033), (0.37770715438204466, 0.47277494763358247), (0.44207378821610355, 0.3372871753112353), (0.3917691922091033, 0.19597387933179644), (0.5313266546880838, 0.14098556542394922), (0.6098122570744242, 0.26881361484211597), (0.6172853664021258, 0.41862734130593576), (0.6417614778310743, 0.5666169354310555), (0.7164229321630355, 0.6967156181186079), (0.8188694140701535, 0.8062816637023313), (0.9256540601666001, 0.7009391776957032), (0.8542484989443216, 0.5690253959042185), (0.8983789403462612, 0.7123868417035337), (0.8134849058913071, 0.8360517231936361), (0.9459128949825634, 0.765604383249206), (0.8496777263887698, 0.8806643342561664), (0.9694035831454217, 0.9710287034726096), (1.0, 1.0)]
    
    
    # 2. Run Execution
    # Set True for PF+Avoidance, False for Blind Odometry
    controller.run_path_execution(enable_avoidance=True)