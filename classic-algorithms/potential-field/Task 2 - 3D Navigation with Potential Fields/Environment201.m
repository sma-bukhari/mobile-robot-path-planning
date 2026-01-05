
% --- 1. Setup Environment and Dimensions (EXACT Custom Values) ---
q_start = [0.0, 0.0, 0.0];
q_goal = [8.0, 9.0, 7.0];

% 4 Spherical Obstacles (EXACTLY as specified)
obstacles = [
    4.0, 4.0, 4.0, 2.0;    % 1
    7.0, 7.0, 2.0, 1.5;    % 2
    6.0, 2.0, 6.0, 1.0;    % 3
    2.0, 8.0, 3.0, 1.0     % 4
];
num_obs = size(obstacles, 1);

% APF Control Parameters (Tuned for Robustness)
k_att = 2.0;    % Attractive Gain
k_rep = 20.0;   % Repulsive Gain (High enough for avoidance)
Q_star = 4.0;   % Influence Distance (Wide margin)
eta = 0.2;      % Step Size

% --- LOCAL MINIMA ESCAPE PARAMETERS ---
F_min_threshold = 0.5;      % Net force below this magnitude triggers escape
F_random_magnitude = 15.0;  % Magnitude of the temporary random escape force

% Simulation Control
MaxIter = 5000; 
epsilon = 0.1; 

% Initialization
q_current = q_start;
path = q_current;
iter = 0;

% --- 2. Main APF Loop (Path Computation) ---
disp('Starting 3D APF simulation');
while norm(q_current - q_goal) > epsilon && iter < MaxIter
    iter = iter + 1;
    
    % Attractive Force (F_attr)
    F_attr = k_att * (q_goal - q_current);
    
    % Repulsive Force (F_rep)
    [min_dist, closest_obs_idx] = find_nearest_distance(q_current, obstacles);
    d_q = min_dist;
    F_rep = [0, 0, 0];
    
    if d_q < Q_star
        grad_U_rep_d = k_rep * (1/d_q - 1/Q_star) * (-1/(d_q^2));
        c_i = obstacles(closest_obs_idx, 1:3);
        q_minus_c = q_current - c_i;
        unit_vector_away = q_minus_c / norm(q_minus_c);
        F_rep = - grad_U_rep_d * unit_vector_away;
    end
    
    % Calculate Total APF Force
    F_total = F_attr + F_rep;
    
    % --- LOCAL MINIMA ESCAPE CHECK ---
    F_escape = [0, 0, 0];
    if norm(F_total) < F_min_threshold
        disp(['Local minimum detected at iteration ', num2str(iter), '. Applying random perturbation.']);
        
        % Generate a random 3D unit vector
        random_vector = rand(1, 3) - 0.5; 
        random_vector = random_vector / norm(random_vector);
        
        % Apply temporary escape force
        F_escape = F_random_magnitude * random_vector;
    end
    
    % Final combined force for movement
    F_move = F_total + F_escape;
    
    % --- Movement Step ---
    if norm(F_move) > 0
        q_next = q_current + eta * (F_move / norm(F_move));
        q_current = q_next;
        path(end+1, :) = q_current; 
    else
        disp('FAILURE: Stuck at absolute zero force.');
        break;
    end 
end

if iter < MaxIter
    disp('SUCCESS: Robot reached the goal configuration.');
else
    disp('FAILURE: Max iterations reached without converging to goal.');
end

% --- 3. Path Visualization ---
figure('Name', '3D APF Path Planning');
hold on;
grid on;
axis equal;
title('3D APF: Path Computed');
xlabel('X (m)'); ylabel('Y (m)'); zlabel('Z (m)');

% Define 4 distinct colors for the obstacles
color_map = [
    0.9, 0.1, 0.1; 0.1, 0.9, 0.1; 0.1, 0.1, 0.9; 0.9, 0.5, 0.0;
];

lighting gouraud;
camlight; 

% Plot Trajectory
plot3(path(:, 1), path(:, 2), path(:, 3), 'Color', [0 0.4 0.8], 'LineWidth', 4, 'DisplayName', 'Robot Path');

% Plot Start and Goal 
plot3(q_start(1), q_start(2), q_start(3), 'go', 'MarkerSize', 12, 'MarkerFaceColor', 'g', 'LineWidth', 2, 'DisplayName', 'Start Point');
plot3(q_goal(1), q_goal(2), q_goal(3), 'rs', 'MarkerSize', 14, 'MarkerFaceColor', 'r', 'LineWidth', 2, 'DisplayName', 'Goal Point'); 

% Plot Obstacles 
for i = 1:num_obs
    c = obstacles(i, 1:3);
    r = obstacles(i, 4);
    
    [x, y, z] = sphere(80); 
    h = surf(r*x + c(1), r*y + c(2), r*z + c(3));
    
    set(h, 'FaceColor', color_map(i, :), ...
           'FaceAlpha', 0.95, ...           
           'EdgeColor', 'none', ...        
           'SpecularStrength', 0.8, ...    
           'DiffuseStrength', 0.9);        
end

% Set axis limits dynamically 
all_coords = [q_start; q_goal; obstacles(:, 1:3)];
min_val = min(min(all_coords)) - 1.5; 
max_val = max(max(all_coords)) + 1.5;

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