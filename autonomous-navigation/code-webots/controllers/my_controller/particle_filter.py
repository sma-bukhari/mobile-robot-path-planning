import math
import random
import copy

class Particle:
    def __init__(self, x, y, theta, weight):
        self.x = x
        self.y = y
        self.theta = theta
        self.weight = weight

class ParticleFilter:
    def __init__(self, num_particles, map_data, start_x=0.0, start_y=0.0, start_theta=0.0):
        self.num_particles = num_particles
        self.particles = []
        self.map_data = map_data  # Vector map (list of polygons)
        
        # Noise parameters (Tuning is key!)
        # How much does the robot slip?
        self.motion_noise_trans = 0.02  # meters (Translation noise)
        self.motion_noise_rot = 0.02    # radians (Rotation noise)
        self.sensor_sigma = 0.5         # meters (Sensor measurement noise)

        # 1. INITIALIZATION (Tracking Mode)
        # Create particles clustered around the known start position
        for _ in range(self.num_particles):
            p = Particle(
                x = random.gauss(start_x, 0.05),      # +/- 5cm uncertainty
                y = random.gauss(start_y, 0.05),
                theta = random.gauss(start_theta, 0.1), # +/- 0.1 rad uncertainty
                weight = 1.0 / self.num_particles
            )
            self.particles.append(p)
            
    def get_estimated_pose(self):
        """
        Returns the average (x, y, theta) of all particles.
        This is what the robot "thinks" its position is.
        """
        x_sum = 0.0
        y_sum = 0.0
        vx_sum = 0.0 # Vector sum for theta averaging
        vy_sum = 0.0
        
        for p in self.particles:
            x_sum += p.x
            y_sum += p.y
            vx_sum += math.cos(p.theta)
            vy_sum += math.sin(p.theta)
            
        avg_x = x_sum / self.num_particles
        avg_y = y_sum / self.num_particles
        avg_theta = math.atan2(vy_sum, vx_sum)
        
        return avg_x, avg_y, avg_theta

    # --- STEP 3: MOTION UPDATE (PREDICTION) ---
    def motion_update(self, delta_s, delta_theta):
        for p in self.particles:
            #  Only add translation noise if we actually moved!
            if abs(delta_s) > 0.001:
                noisy_s = delta_s + random.gauss(0.0, self.motion_noise_trans)
            else:
                noisy_s = 0.0 # No forward noise if spinning in place
            
            # Rotation noise is always applied
            noisy_theta = delta_theta + random.gauss(0.0, self.motion_noise_rot)
            
            # Kinematics
            p.x += noisy_s * math.cos(p.theta + noisy_theta / 2.0)
            p.y += noisy_s * math.sin(p.theta + noisy_theta / 2.0)
            p.theta += noisy_theta
            
            # Normalize angle
            p.theta = math.atan2(math.sin(p.theta), math.cos(p.theta))
            
            
    # --- STEP 4: MEASUREMENT UPDATE ---
    def measurement_update(self, robot_scan):
        """
        Robust Measurement Update: Uses dense scanning to avoid blind spots.
        """
        # Scan Step: Check every 20th ray (18 rays total) to improve speed & robustness
        step = 20 
        
        weight_sum = 0.0 
        
        for p in self.particles:
            weight_factor = 1.0
            
            # Iterate through the scan with a step
            for i in range(0, len(robot_scan), step):
                real_dist = robot_scan[i]
                
                # --- HANDLING INFINITY ---
                # In Webots, 'inf' usually means 'Out of Range' (>3.5m)
                # But sometimes it means 'Too Close' (<0.12m).
                # We clamp it to max_range to be safe.
                if math.isinf(real_dist):
                    real_dist = 3.5
                
                # Clamp small values to min range
                if real_dist < 0.12: real_dist = 0.12
                if real_dist > 3.5: real_dist = 3.5

                # Calculate Angle of this specific ray
                # Webots LDS-01: Index 0 is usually Back (-Pi), increasing CCW
                # Angle = ParticleHeading + RayOffset
                # RayOffset maps 0..360 index to -pi..pi radians
                ray_angle_local = (i / 360.0) * 2 * math.pi
                ray_angle_local = math.pi - ray_angle_local
                # Adjust phase shift if Index 0 is Back (pi)
                # Assuming index 0 = back (-pi), 180 = front (0)
                
                
                ray_global_angle = p.theta + ray_angle_local
                
                # Raycast from Particle
                pred_dist = self.raycast(p.x, p.y, ray_global_angle)
                
                # Probability Calculation
                # We use a slightly higher sigma (0.2) to tolerate map mismatches
                prob = self.gaussian(real_dist, pred_dist, self.sensor_sigma)
                
                # Add a small baseline probability to prevent weight -> 0
                weight_factor += prob
            
            p.weight = weight_factor
            weight_sum += p.weight

        # Normalize Weights
        if weight_sum > 0:
            for p in self.particles:
                p.weight /= weight_sum
        else:
            # Resurrection: If lost, re-scatter
            for p in self.particles:
                p.weight = 1.0 / self.num_particles
    
    def raycast(self, x, y, theta):
        """
        Shoots a theoretical laser beam from (x,y) at angle theta.
        Returns distance to nearest wall in self.map_data.
        """
        min_dist = 3.5 # Max Lidar Range
        
        # Ray direction vector
        dx = math.cos(theta)
        dy = math.sin(theta)
        
        # Check every wall in the map
        for obstacle in self.map_data:
            # Obstacle is a list of corners: [(x1,y1), (x2,y2)...]
            for i in range(len(obstacle) - 1):
                p1 = obstacle[i]
                p2 = obstacle[i+1]
                
                dist = self.get_ray_segment_intersection(x, y, dx, dy, p1, p2)
                if dist is not None and dist < min_dist:
                    min_dist = dist
                    
        return min_dist

    def get_ray_segment_intersection(self, rx, ry, rdx, rdy, p1, p2):
        """
        Math magic to find where a ray hits a line segment.
        Returns distance, or None if no hit.
        """
        # Segment vector
        sx = p2[0] - p1[0]
        sy = p2[1] - p1[1]
        
        # Denominator for parallel check
        denom = rdx * sy - rdy * sx
        if denom == 0: return None # Parallel
        
        t = ((p1[0] - rx) * sy - (p1[1] - ry) * sx) / denom
        u = ((p1[0] - rx) * rdy - (p1[1] - ry) * rdx) / denom
        
        # t is distance along ray, u is intersection point on segment (0 to 1)
        if t > 0 and 0 <= u <= 1:
            return t
        return None

    def gaussian(self, mu, x, sigma):
        # Probability density function
        return math.exp(- ((mu - x) ** 2) / (2 * sigma ** 2)) / (math.sqrt(2 * math.pi) * sigma)

    # --- STEP 5: RESAMPLING (Natural Selection) ---
    def resample(self):
        weights = [p.weight for p in self.particles]
        
        # Validates that we don't have empty weights
        if sum(weights) == 0: return 

        # Pick new particles based on weight probability
        # (Requires Python 3.6+)
        new_particles_data = random.choices(self.particles, weights=weights, k=self.num_particles)
        
        # Create DEEP COPIES of the chosen particles
        # (Otherwise they all point to the same object reference)
        self.particles = []
        for p in new_particles_data:
            self.particles.append(Particle(p.x, p.y, p.theta, 1.0/self.num_particles))
        
