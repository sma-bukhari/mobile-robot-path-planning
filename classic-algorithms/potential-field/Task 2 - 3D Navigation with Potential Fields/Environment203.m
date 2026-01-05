%% APF_3D_12_Obstacles.m - 3D APF with Custom 12 Obstacle Dimensions

% --- 1. Setup Environment and Dimensions (EXACT Custom Values) ---
q_start = [-9.0, 0.0, -9.0];
q_goal = [9.0, 9.0, 9.0];

% 12 Spherical Obstacles (EXACTLY as specified)
obstacles = [
    -2.0, -1.0, 2.0, 2.3;  % 1
    0.0, 2.0, 0.0, 2.0;    % 2
    2.0, -2.0, -1.0, 2.1;  % 3
    4.0, 3.0, 2.0, 1.7;    % 4
    6.0, 1.0, 4.0, 2.0;    % 5
    7.0, 5.0, 6.0, 2.1;    % 6
    -4.0, 3.0, -2.0, 1.8;  % 7
    -6.0, 1.0, 2.0, 2.0;   % 8
    -5.0, -3.0, 0.0, 2.2;  % 9
    1.0, -5.0, 3.0, 1.6;   % 10
    3.0, -4.0, 5.0, 1.8;   % 11
    5.0, -2.0, 6.0, 2.0    % 12
];
num_obs = size(obstacles, 1);

% APF Parameters (Adjusted for larger workspace)
k_att = 1.0;
k_rep = 25.0;
Q_star = 4.0; % Increased influence range
eta = 0.2;    % Increased step size
MaxIter = 8000; % Increased iterations for long path
epsilon = 0.1; 

% Initialization
q_current = q_start;
path = q_current;
iter = 0;

% --- 2. Main APF Loop (Path Computation) ---
disp('Starting 3D APF simulation for 12 custom obstacles...');
while norm(q_current - q_goal) > epsilon && iter < MaxIter
    iter = iter + 1;
    
    % --- Attractive Force (F_attr) ---
    F_attr = k_att * (q_goal - q_current);
    
    % --- Repulsive Force (F_rep) ---
    [min_dist, closest_obs_idx] = find_nearest_distance(q_current, obstacles);
    d_q = min_dist;
    F_rep = [0, 0, 0];
    
    if d_q < Q_star
        % F_rep magnitude component: - dU_rep/dd
        grad_U_rep_d = k_rep * (1/d_q - 1/Q_star) * (-1/(d_q^2));
        
        % Unit vector away from the obstacle center (grad_d)
        c_i = obstacles(closest_obs_idx, 1:3);
        q_minus_c = q_current - c_i;
        unit_vector_away = q_minus_c / norm(q_minus_c);
        
        % F_rep = - (dU_rep/dd) * (grad_d)
        F_rep = - grad_U_rep_d * unit_vector_away;
    end
    
    % --- Total Force and Movement ---
    F_total = F_attr + F_rep;
    
    if norm(F_total) > 0
        q_next = q_current + eta * (F_total / norm(F_total));
        q_current = q_next;
        path(end+1, :) = q_current; 
    else
        disp(['Robot stuck at local minimum or goal reached at iteration ', num2str(iter)]);
        break;
    end
end

disp(['Simulation finished in ', num2str(iter), ' iterations.']);

% --- 3. Path Visualization (Full Range Axes and Clarity) ---
figure('Name', '3D APF Path Planning - 12 Custom Obstacles');
hold on;
grid on;
axis equal;
title('3D APF');
xlabel('X (m)'); ylabel('Y (m)'); zlabel('Z (m)');

% Define 12 distinct colors for the obstacles
color_map = [
    0.9, 0.1, 0.1; 0.1, 0.9, 0.1; 0.1, 0.1, 0.9; 0.9, 0.5, 0.0; 
    0.5, 0.0, 0.5; 0.0, 0.5, 0.5; 0.8, 0.6, 0.1; 0.3, 0.6, 0.9; 
    0.9, 0.1, 0.5; 0.1, 0.8, 0.3; 0.5, 0.5, 0.5; 0.8, 0.3, 0.8  % 3 new colors
];

% Apply lighting setup for the smooth, shadowed look
lighting gouraud;
camlight; 

% Plot Trajectory
plot3(path(:, 1), path(:, 2), path(:, 3), 'Color', [0 0.4 0.8], 'LineWidth', 4, 'DisplayName', 'Robot Path');

% Plot Start and Goal 
plot3(q_start(1), q_start(2), q_start(3), 'go', 'MarkerSize', 12, 'MarkerFaceColor', 'g', 'LineWidth', 2, 'DisplayName', 'Start Point');
plot3(q_goal(1), q_goal(2), q_goal(3), 'rs', 'MarkerSize', 14, 'MarkerFaceColor', 'r', 'LineWidth', 2, 'DisplayName', 'Goal Point'); 

% Plot Obstacles (Spheres - Enhanced Visual Properties)
for i = 1:num_obs
    c = obstacles(i, 1:3);
    r = obstacles(i, 4);
    
    [x, y, z] = sphere(80); 
    h = surf(r*x + c(1), r*y + c(2), r*z + c(3));
    
    % Set sphere appearance using the distinct color and lighting properties
    set(h, 'FaceColor', color_map(i, :), ...
           'FaceAlpha', 0.95, ...           
           'EdgeColor', 'none', ...        
           'SpecularStrength', 0.8, ...    
           'DiffuseStrength', 0.9);        
end

% Set axis limits dynamically to capture the entire range of coordinates
all_coords = [q_start; q_goal; obstacles(:, 1:3)];
min_val = min(min(all_coords)) - 2.5; % Ensure negative axes are clearly visible
max_val = max(max(all_coords)) + 2.5;

xlim([min_val, max_val]);
ylim([min_val, max_val]);
zlim([min_val, max_val]);


legend('Location', 'best');
view(45, 30); 
hold off;

%% Helper Function to find distance to the nearest obstacle surface
function [min_dist, closest_obs_idx] = find_nearest_distance(q, obstacles)
    num_obs = size(obstacles, 1);
    min_dist = inf;
    closest_obs_idx = 0;
    
    for i = 1:num_obs
        c_i = obstacles(i, 1:3);
        r_i = obstacles(i, 4);
        
        % Distance from q to the surface of the sphere: d(q) = ||q - c_i|| - r_i
        dist_to_surface = norm(q - c_i) - r_i;
        
        if dist_to_surface < min_dist
            min_dist = dist_to_surface;
            closest_obs_idx = i;
        end
    end
end