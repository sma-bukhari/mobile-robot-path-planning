import math
import random

class RRTPlanner:
    def __init__(self, obstacle_map, boundary_x, boundary_y, robot_radius=0.10):
        self.obstacles = obstacle_map
        # Search area [min_x, max_x, min_y, max_y]
        self.min_x, self.max_x = boundary_x
        self.min_y, self.max_y = boundary_y
        self.robot_radius = robot_radius
        self.max_step_size = 0.15  # Max distance per branch
        self.goal_threshold = 0.10 # How close to get to goal

    class Node:
        def __init__(self, x, y):
            self.x = x
            self.y = y
            self.parent = None

    def plan(self, start_pos, goal_pos, max_iter=10000):
        """
        Main RRT Algorithm
        Returns: List of (x,y) tuples representing the path
        """
        start_node = self.Node(start_pos[0], start_pos[1])
        goal_node = self.Node(goal_pos[0], goal_pos[1])
        
        self.node_list = [start_node]
        
        print(f"RRT: Planning from {start_pos} to {goal_pos}...")

        for i in range(max_iter):
            # 1. Sample Random Point (with goal bias)
            if random.random() < 0.1: # 10% chance to aim at goal
                rnd_x, rnd_y = goal_node.x, goal_node.y
            else:
                rnd_x = random.uniform(self.min_x, self.max_x)
                rnd_y = random.uniform(self.min_y, self.max_y)

            # 2. Find Nearest Node
            nearest_node = self.get_nearest_node(self.node_list, rnd_x, rnd_y)

            # 3. Steer (Create New Node in that direction)
            theta = math.atan2(rnd_y - nearest_node.y, rnd_x - nearest_node.x)
            new_x = nearest_node.x + self.max_step_size * math.cos(theta)
            new_y = nearest_node.y + self.max_step_size * math.sin(theta)
            new_node = self.Node(new_x, new_y)
            new_node.parent = nearest_node

            # 4. Check Collision (Line Segment + Robot Radius)
            if not self.check_collision(nearest_node, new_node):
                self.node_list.append(new_node)

                # 5. Check Goal
                dist_to_goal = math.hypot(new_node.x - goal_node.x, new_node.y - goal_node.y)
                if dist_to_goal <= self.goal_threshold:
                    print(f"RRT: Path found in {i} iterations!")
                    goal_node.parent = new_node
                    return self.generate_final_path(goal_node)

        print("RRT: Max iterations reached. No path found.")
        return None

    def get_nearest_node(self, node_list, x, y):
        dists = [(node.x - x)**2 + (node.y - y)**2 for node in node_list]
        min_index = dists.index(min(dists))
        return node_list[min_index]

    def check_collision(self, node_from, node_to):
        """
        Returns True if collision detected.
        Checks if line segment intersects any wall OR is too close (radius).
        """
        for obstacle in self.obstacles:
            # Iterate through all edges of the obstacle polygon
            for i in range(len(obstacle) - 1):
                p1 = obstacle[i]
                p2 = obstacle[i+1]
                
                # Check 1: Simple Line Intersection
                if self.lines_intersect(node_from, node_to, p1, p2):
                    return True
                
                # Check 2: Distance from path to wall (Safety Margin)
                # If the robot moves parallel to a wall, it needs space
                dist = self.dist_segment_to_segment(node_from, node_to, p1, p2)
                if dist < self.robot_radius:
                    return True
        return False

    def generate_final_path(self, goal_node):
        path = []
        node = goal_node
        while node is not None:
            path.append((node.x, node.y))
            node = node.parent
        return path[::-1] # Reverse list

    # --- GEOMETRY HELPERS ---
    def lines_intersect(self, n1, n2, p1, p2):
        # Standard line intersection check (ccw method)
        def ccw(A, B, C):
            return (C[1]-A[1]) * (B[0]-A[0]) > (B[1]-A[1]) * (C[0]-A[0])
        
        A, B = (n1.x, n1.y), (n2.x, n2.y)
        C, D = p1, p2
        return ccw(A,C,D) != ccw(B,C,D) and ccw(A,B,C) != ccw(A,B,D)

    def dist_segment_to_segment(self, n1, n2, p1, p2):
        # Simplified: check distance from endpoints to segment
        # Full segment-segment distance is complex; this is a safe approximation
        d1 = self.point_line_dist(n1.x, n1.y, p1, p2)
        d2 = self.point_line_dist(n2.x, n2.y, p1, p2)
        d3 = self.point_line_dist(p1[0], p1[1], (n1.x, n1.y), (n2.x, n2.y))
        d4 = self.point_line_dist(p2[0], p2[1], (n1.x, n1.y), (n2.x, n2.y))
        return min(d1, d2, d3, d4)

    def point_line_dist(self, px, py, p1, p2):
        # Distance from point p to line segment p1-p2
        x1, y1 = p1
        x2, y2 = p2
        dx, dy = x2 - x1, y2 - y1
        if dx == 0 and dy == 0: return math.hypot(px - x1, py - y1)
        
        t = ((px - x1) * dx + (py - y1) * dy) / (dx*dx + dy*dy)
        t = max(0, min(1, t)) # Clamp to segment
        closest_x = x1 + t * dx
        closest_y = y1 + t * dy
        return math.hypot(px - closest_x, py - closest_y)