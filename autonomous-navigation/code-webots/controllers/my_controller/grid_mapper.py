import math
import numpy as np
import matplotlib.pyplot as plt

class OccupancyGridMapper:
    def __init__(self, x_lim, y_lim, resolution=0.05):
        """
        x_lim: (min_x, max_x) of the arena
        y_lim: (min_y, max_y) of the arena
        resolution: meters per grid cell
        """
        self.resolution = resolution
        self.min_x = x_lim[0]
        self.min_y = y_lim[0]
        self.max_x = x_lim[1]
        self.max_y = y_lim[1]
        
        # Grid Dimensions
        self.width = int((self.max_x - self.min_x) / resolution)
        self.height = int((self.max_y - self.min_y) / resolution)
        
        # Map Storage (Log Odds)
        # 0 = Unknown (0.5 prob)
        # >0 = Occupied
        # <0 = Free
        self.grid = np.zeros((self.width, self.height))
        
        # Parameters
        self.LO_OCC = 1.0   # Log odds increase for hit
        self.LO_FREE = -0.5 # Log odds decrease for free space
        self.MAX_VAL = 10.0
        self.MIN_VAL = -10.0
        
    def world_to_grid(self, wx, wy):
        gx = int((wx - self.min_x) / self.resolution)
        gy = int((wy - self.min_y) / self.resolution)
        return gx, gy

    def update(self, x, y, theta, scan):
        """
        Updates the map based on robot pose (x,y,theta) and LiDAR scan
        """
        # Robot grid position
        rob_gx, rob_gy = self.world_to_grid(x, y)
        
        # Downsample rays for speed (e.g., every 5th ray)
        step = 5 
        angles = np.linspace(0, 2*math.pi, len(scan))
        
        for i in range(0, len(scan), step):
            r = scan[i]
            
            # Ignore infinite or very long ranges (max reliable range ~2.0m for mapping)
            if math.isinf(r) or r > 2.0: 
                continue
                
            # Calculate Hit Point in World Frame
            angle = angles[i]
            # Adjust angle based on your LiDAR orientation (usually scan[0] is front or back)
            # Assuming scan is 360 deg, index 0 aligns with robot theta + offset
            # NOTE: Check your Lidar Offset! Usually scan starts at rear or front.
            # If indices 0-360 map 0-2pi:
            global_angle = theta + angle 
            
            hit_wx = x + r * math.cos(global_angle)
            hit_wy = y + r * math.sin(global_angle)
            
            hit_gx, hit_gy = self.world_to_grid(hit_wx, hit_wy)
            
            # Raytrace (Bresenham) to clear free space
            self.trace_ray(rob_gx, rob_gy, hit_gx, hit_gy)
            
            # Mark the hit point as occupied
            if 0 <= hit_gx < self.width and 0 <= hit_gy < self.height:
                self.grid[hit_gx, hit_gy] += self.LO_OCC
                
        # Clamp values to prevent overflow
        np.clip(self.grid, self.MIN_VAL, self.MAX_VAL, out=self.grid)

    def trace_ray(self, x0, y0, x1, y1):
        """
        Bresenham's Line Algorithm to mark free space
        """
        dx = abs(x1 - x0)
        dy = abs(y1 - y0)
        sx = 1 if x0 < x1 else -1
        sy = 1 if y0 < y1 else -1
        err = dx - dy
        
        while True:
            # Mark as free (unless it's the endpoint, but usually endpoint is handled separate)
            if x0 == x1 and y0 == y1:
                break
                
            if 0 <= x0 < self.width and 0 <= y0 < self.height:
                self.grid[x0, y0] += self.LO_FREE
                
            e2 = 2 * err
            if e2 > -dy:
                err -= dy
                x0 += sx
            if e2 < dx:
                err += dx
                y0 += sy

    def plot(self):
        plt.figure("Occupancy Grid Map")
        # Transpose/Rotate for correct visualization relative to world
        # Flip Y to match standard cartesian
        plt.imshow(self.grid.T, cmap='Greys', origin='lower', 
                   extent=[self.min_x, self.max_x, self.min_y, self.max_y], 
                   vmin=self.MIN_VAL, vmax=self.MAX_VAL)
        plt.colorbar(label="Log Odds (Dark=Occupied)")
        plt.title("Generated Occupancy Grid")
        plt.xlabel("X (m)")
        plt.ylabel("Y (m)")
        plt.grid(False)
        plt.show()