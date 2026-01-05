function run_apf_planner_v2_3(test_case_id, varargin)
    close all    
    % Main function to run a specific APF planner test case.
    % Reads obstacle data from 'Task 3 Test Cases.csv'.
    %
    % USAGE:
    %   run_apf_planner(test_case_id)
    %   run_apf_planner(test_case_id, q_start, q_goal)
    %   test_case_id must be one of {1,2,3}
    
    % EXAMPLES:
    %   >> run_apf_planner(1)
    %       - Runs test case 1 with default start/goal.
    %
    %   >> run_apf_planner(2, [0, 0], [9, 8])
    %       - Runs test case 2, overriding the default start/goal.
    
    % On navigating local minima: Creates virtual obstacles to navigate
    % when stuck. To place the virtual obstacle, attraction force vector is
    % used. Obstacle is placed slightly to the right of F_attraction
    % vector. 
    % In other words, the vector to obstacle is the unit vector of
    % F_attraction rotated slightly clockwise and stretched. Constants
    % controlling this rotation and stretching are tuned for performance. A
    % small random component is also added to bias point location.
    
    % --- Set Global APF Parameters ---
    params = struct();
    params.zeta = 1.0;          % Attractive potential gain (ζ)
    params.eta = 0.2;           % Repulsive potential gain (η)
    params.Q_star = 0.3;        % Obstacle influence distance (Q*)
    params.d_goal_star = 2.0;   % Threshold for quadratic attractive potential (d*goal)
    params.alpha = 0.05;        % Gradient descent step size (α)
    params.max_iter = 2000;     % Maximum iterations to prevent infinite loops
    params.goal_tolerance = 0.1;% Tolerance to consider goal as reached
    params.F_max_rep = 5.0;     % Maximum repulsive force (to prevent instability)
    
        
    % Sets task file name; can also run with task 1 file: 'Task 1 Test Cases.csv'
    obstacle_file_name = 'Task 3 Test Cases.csv';
    
    % --- New Parameter for Vector Field ---
    % Controls the spacing of arrows in the vector field plot.
    % Smaller number = denser field, larger number = sparser field.
    params.vector_field_density = 0.2; 
    
    % for computing environment ID later
    env_id = 100*sscanf(obstacle_file_name, 'Task %d Test Cases.csv');

    % --- Select Test Case --- (to define default start and goal)
    switch test_case_id
        case 1
            environment_id = env_id+1;
            if environment_id == 301
                % Environment 301 (U-Shape)
                q_start_default = [5, 1];
                q_goal_default = [5, 9];
            elseif environment_id == 101
                % Environment 101 (U-Shape)
                q_start_default = [0, 0];
                q_goal_default = [10, 8];
            end
            plot_title = ['APF Path - Environment ',num2str(environment_id)];

        case 2
            environment_id = env_id+2;
            if environment_id == 302 
                % Environment 302 
                q_start_default = [1, 1];
                q_goal_default = [9.5, 9.5];
            elseif environment_id == 102
                % Environment 102 
                q_start_default = [-1, -1];
                q_goal_default = [11, 9];
            end
            plot_title = ['APF Path - Environment ',num2str(environment_id)];
            
        case 3
            environment_id = env_id+3;
            if environment_id == 303
                % Environment 303 
                q_start_default = [1.2, 1.2];
                q_goal_default = [11, 10.5]; % Goal is inside the "Pocket"
            elseif environment_id == 103
                % Environment 103
                q_start_default = [0, 0];
                q_goal_default = [12, 9.5];
            end
            plot_title = ['APF Path - Environment ',num2str(environment_id)];
            
        otherwise
            error('Invalid test_case_id. Please use 1, 2, or 3.');
    end
    
    % --- Load Obstacles from File ---
    try
        obstacles = load_obstacles_from_file(obstacle_file_name, environment_id);
    catch ME
        fprintf('Error loading obstacle file: %s\n', ME.message);
        fprintf('Make sure ''%s'' is in the same directory.\n', obstacle_file_name);
        return;
    end
    
    % --- Parse Optional Arguments (q_start, q_goal) ---
    p = inputParser;
    valid_test_case_id = @(x) isnumeric(x) && isscalar(x) && ...
        ismember(x, [1, 2, 3]);
    valid_q = @(x) isnumeric(x) && isvector(x) && length(x) == 2;
    addRequired(p, 'test_case_id', valid_test_case_id);
    addOptional(p, 'q_start', q_start_default, valid_q);
    addOptional(p, 'q_goal', q_goal_default, valid_q);
    
    try
        parse(p,test_case_id, varargin{:});
    catch ME
        if contains(ME.message, 'test_case_id')
            fprintf('Error: "test_case_id" must be one of the integers 1, 2, or 3.\n');
            %fprintf('Usage example: myFunction(1, [1 2], [3 4])\n');
        else
            fprintf('Error parsing optional arguments: %s\n', ME.message);
            fprintf('Please provide q_start and q_goal as 1x2 vectors, or provide neither.\n');
            return;
        end
    end
    
    q_start = p.Results.q_start;
    q_goal = p.Results.q_goal;
    
    if ~isequal(q_start, q_start_default)
        fprintf('Using custom start: [%.2f, %.2f]\n', q_start(1), q_start(2));
    end
    if ~isequal(q_goal, q_goal_default)
        fprintf('Using custom goal: [%.2f, %.2f]\n', q_goal(1), q_goal(2));
    end

    % --- Run Planner ---
    fprintf('Running planner for Test Case %d (Env %d)...\n', test_case_id, environment_id);
    [path,obstaclesWithAdditions] = apf_planner(q_start, q_goal, obstacles, params);
    
    % --- Plot Static Path with Vector Field ---
    fig_path = figure;
    plot_path(path, obstacles, q_start, q_goal, plot_title, fig_path, params,obstaclesWithAdditions);
    saveas(fig_path, sprintf('env_%d_path.png', environment_id)); % Save the plot
    
    % --- Plot Animation ---
    fprintf('Running animation...\n');
    fig_anim = figure;
    animate_path(path, obstacles, q_start, q_goal, [plot_title, ' (Animation)'], fig_anim);

end

% =========================================================================
% NESTED HELPER FUNCTIONS
% =========================================================================

% =========================================================================
% OBSTACLE FILE READER
% =========================================================================

function obstacles = load_obstacles_from_file(filename, env_id)
    % Reads the CSV file and extracts obstacle polygons for a specific env_id.
    
    % Use detectImportOptions to handle potential mixed types
    opts = detectImportOptions(filename);
    
    % Find and set the 'Y' column to be read as double, as it may have NaNs
    % This helps prevent it from being read as text
    y_var_idx = find(strcmp(opts.VariableNames, 'Y'));
    if ~isempty(y_var_idx)
        opts.VariableTypes{y_var_idx} = 'double';
    end
    
    T = readtable(filename, opts);
    
    % Remove start and goal information at the end of table
    T  = T(1:end-4,:);
    
    % Filter for the correct environment
    env_data = T(T.Environment_ID == env_id, :);
    
    if isempty(env_data)
        error('Environment ID %d not found in file.', env_id);
    end
    
    % Get unique obstacle IDs for this environment
    % Use 'stable' to keep them in file order
    obstacle_ids = unique(env_data.Obstacle_ID, 'stable');
    
    obstacles = cell(length(obstacle_ids), 1);
    for i = 1:length(obstacle_ids)
        obs_id = obstacle_ids{i};
        
        % Get vertices for this specific obstacle
        % Note: strcmp is safer for cell arrays of strings
        obs_data = env_data(strcmp(env_data.Obstacle_ID, obs_id), :);
        
        % Sort by vertex index
        obs_data = sortrows(obs_data, 'Vertex_Index');
        
        % Store [X, Y] coordinates
        obstacles{i} = [obs_data.X, obs_data.Y];
    end
end

% =========================================================================
% CORE APF PLANNER
% =========================================================================

function [path,obstacles] = apf_planner(q_start, q_goal, obstacles, params)
    % Implements the APF gradient descent planner.
    % output 'obstacles' will be passed to vector field plotting function
    
    % Initialize path with start position
    path = q_start;
    q_current = q_start;
    
    for i = 1:params.max_iter
        % 1. Check if goal is reached
        if norm(q_current - q_goal) < params.goal_tolerance
            % fprintf('Goal reached in %d iterations.\n', i);
            break;
        end
        
        % 2. Compute attractive force (F = -grad_U)
        F_attr = compute_attractive_force(q_current, q_goal, params.zeta, params.d_goal_star);
        
        % 3. Compute total repulsive force (F = -grad_U)
        F_rep = compute_repulsive_force(q_current, obstacles, params.eta, params.Q_star, params.F_max_rep);
        
        % 4. Compute total force
        F_total = F_attr + F_rep;
        
        % 5. Check for local minimum (force is near zero, but not at goal)
        if norm(F_total) < 1e-3
            fprintf('Warning: Local minimum reached at (%.2f, %.2f) after %d iterations.\n', q_current(1), q_current(2), i);
            break;
        end
        
        % 6. Perform gradient descent step
        % q_next = q_current + params.alpha * F_total; % Simple gradient step
        q_next = q_current + params.alpha * F_total / norm(F_total); % Fixed step size
        
        % 7. Update path and current position
        path = [path; q_next];
        q_current = q_next;
        
        % 8. Robust method to check if robot is stuck, 1.5 is tunable param
        if i>6 && norm(path(end,:)-path(end-5,:)) < (params.alpha*1.5)
            
            % vector normal (clockwise) to vector to goal, used to choose
            % repusive bias point
            orthToGoal = [F_attr(2) -F_attr(1)];
            
            % coordinate of new obstacle for repulsion
            % the two constants here represent distance and perpendicular
            % component in direction to repulsion bias point,
            distFromBot = 0.6;
            orthoComp = 0.4;
            randOrthoComp = 0.1;
            repulsePt = q_current + distFromBot*params.Q_star*((F_attr/norm(F_attr))...
                + (orthoComp+(randOrthoComp*rand)) * orthToGoal/norm(orthToGoal));
            
            % adds a small obstacle at repulsePt to cause repulsive bias
            obstacles{end+1,1} = [repulsePt(1) repulsePt(2);...
                repulsePt(1)+0.01*params.alpha repulsePt(2);...
                repulsePt(1)+0.01*params.alpha repulsePt(2);...
                repulsePt(1) repulsePt(2)+0.01*params.alpha];
        end
        
        if i == params.max_iter
            fprintf('Warning: Max iterations (%d) reached.\n', params.max_iter);
        end
    end
end

% =========================================================================
% FORCE COMPUTATION
% =========================================================================

function F_attr = compute_attractive_force(q, q_goal, zeta, d_goal_star)
    % Computes the attractive force F_attr = -grad(U_attr)
    
    dist_to_goal = norm(q - q_goal);
    
    if dist_to_goal <= d_goal_star
        % Quadratic potential: grad(U_attr) = ζ * (q - q_goal)
        grad_attr = zeta * (q - q_goal);
    else
        % Conic potential: grad(U_attr) = d*ζ * (q - q_goal) / ||q - q_goal||
        grad_attr = d_goal_star * zeta * (q - q_goal) / dist_to_goal;
    end
    
    F_attr = -grad_attr;
end

function F_rep_total = compute_repulsive_force(q, obstacles, eta, Q_star, F_max_rep)
    % Computes the total repulsive force from all obstacles F_rep = -grad(U_rep)
    
    F_rep_total = [0, 0];
    
    for i = 1:length(obstacles)
        obstacle = obstacles{i};
        
        % Find distance and closest point on this obstacle
        [D_q, q_closest] = pointToPolygonDistance(q, obstacle);
        
        if D_q < Q_star
            % Robot is within the influence radius
            
            % Gradient of distance: grad(D(q)) = (q - q_closest) / D(q)
            % Handle division by zero if D_q is tiny
            if D_q < 1e-6
                D_q = 1e-6;
            end
            grad_D_q = (q - q_closest) / D_q;
            
            % Gradient of repulsive potential:
            % grad(U_rep) = -η * (1/D(q) - 1/Q*) * (1/D(q)^2) * grad_D_q
            
            common_term = -eta * (1/D_q - 1/Q_star) * (1/D_q^2);
            grad_rep_i = common_term * grad_D_q;
            
            % Force is the negative gradient
            F_rep_i = -grad_rep_i;
            
            % --- Force Capping ---
            % Cap the magnitude of the repulsive force to prevent instability
            if norm(F_rep_i) > F_max_rep
                F_rep_i = F_max_rep * F_rep_i / norm(F_rep_i);
            end
            
            F_rep_total = F_rep_total + F_rep_i;
        end
    end
end

% =========================================================================
% GEOMETRY HELPER FUNCTIONS
% =========================================================================

function [min_dist, closest_point] = pointToPolygonDistance(q, polygon_vertices)
    % Finds the minimum distance from a point q to a polygon.
    % Also returns the closest point on the polygon's boundary.
    
    min_dist = inf;
    closest_point = [NaN, NaN];
    num_vertices = size(polygon_vertices, 1);
    
    for i = 1:num_vertices
        % Get edge p1-p2
        p1 = polygon_vertices(i, :);
        p2 = polygon_vertices(mod(i, num_vertices) + 1, :); % Wraps around
        
        % Find closest point on this line segment
        [dist_to_segment, point_on_segment] = pointToSegmentDistance(q, p1, p2);
        
        if dist_to_segment < min_dist
            min_dist = dist_to_segment;
            closest_point = point_on_segment;
        end
    end
end

function [dist, closest] = pointToSegmentDistance(q, p1, p2)
    % Finds the minimum distance from point q to line segment p1-p2.
    
    v = p2 - p1; % Vector from p1 to p2
    u = q - p1; % Vector from p1 to q
    
    % Project u onto v
    t = dot(u, v) / dot(v, v);
    
    if t < 0
        % Closest point is p1
        closest = p1;
    elseif t > 1
        % Closest point is p2
        closest = p2;
    else
        % Closest point is on the segment
        closest = p1 + t * v;
    end
    
    dist = norm(q - closest);
end

% =========================================================================
% PLOTTING AND ANIMATION
% =========================================================================

function plot_path(path, obstacles, q_start, q_goal, plot_title, fig_handle, params, obstaclesWithAdditions)
    % Plots the static path, obstacles, start, goal, and vector field.
    
    if nargin < 6
        figure;
    else
        figure(fig_handle);
    end
    
    hold on;
    
    % --- Define Plot Boundaries ---
    % Get plot limits based on all objects
    all_points = [path; q_start; q_goal];
    for i = 1:length(obstacles)
        all_points = [all_points; obstacles{i}];
    end
    min_x = min(all_points(:,1)) - 1;
    max_x = max(all_points(:,1)) + 1;
    min_y = min(all_points(:,2)) - 1;
    max_y = max(all_points(:,2)) + 1;
    % Apply boundaries now so vector field is contained
    axis([min_x max_x min_y max_y]);

    
    % --- Plot Vector Field ---
    density = params.vector_field_density;
    [X, Y] = meshgrid(min_x:density:max_x, min_y:density:max_y);
    FX = zeros(size(X));
    FY = zeros(size(Y));
    
    for r = 1:size(X, 1)
        for c = 1:size(X, 2)
            q_grid = [X(r,c), Y(r,c)];
            
            % Compute total force at this grid point
            F_attr = compute_attractive_force(q_grid, q_goal, params.zeta, params.d_goal_star);
            F_rep = compute_repulsive_force(q_grid, obstaclesWithAdditions, params.eta, params.Q_star, params.F_max_rep);
            F_total = F_attr + F_rep;
            
            % Normalize for visualization (so arrows show direction clearly)
            F_norm = F_total / (norm(F_total) + 1e-6); % Add epsilon for stability
            
            FX(r,c) = F_norm(1);
            FY(r,c) = F_norm(2);
        end
    end
    
    % Plot arrows with 'quiver'. 
    % Scaled to 0.4 to prevent overlap, set to gray, and hide from legend.
    quiver(X, Y, FX, FY, 0.4, 'Color', [0.6 0.6 0.6], 'LineWidth', 0.5, 'HandleVisibility', 'off');
    
    
    % --- Plot Obstacles (on top of field) ---
    for i = 1:length(obstacles)
        poly = obstacles{i};
        % Close the polygon for filling
        %fill([poly(:,1); poly(1,1)], [poly(:,2); poly(1,2)], [0.5 0.5 0.5], 'EdgeColor', 'k');
        patch([poly(:,1); poly(1,1)], [poly(:,2); poly(1,2)], [0.6 0.6 0.6], 'DisplayName', 'Obstacle');
    end
    
    % --- Plot Path and Start/Goal ---
    plot(path(:,1), path(:,2), 'b-', 'LineWidth', 2, 'DisplayName', 'Path');
    plot(q_start(1), q_start(2), 'go', 'MarkerFaceColor', 'g', 'MarkerSize', 10, 'LineWidth', 2, 'DisplayName', 'Start');
    plot(q_goal(1), q_goal(2), 'rx', 'MarkerSize', 12, 'LineWidth', 3, 'DisplayName', 'Goal');
    
    % --- Formatting ---
    xlabel('X');
    ylabel('Y');
    title(plot_title);
    % Legend only shows the main components
    legend('show', 'Location', 'eastoutside')
    %legend('Obstacles', 'Path', 'Start', 'Goal', 'Location', 'best');
    axis equal; % Important for correct distance visualization
    grid on;
    hold off;
end

function animate_path(path, obstacles, q_start, q_goal, plot_title, fig_handle)
    % Animates the robot's movement along the path.
    
    if nargin < 6
        figure;
    else
        figure(fig_handle);
    end
    
    % Set up static elements
    hold on;
    for i = 1:length(obstacles)
        poly = obstacles{i};
        fill([poly(:,1); poly(1,1)], [poly(:,2); poly(1,2)], [0.5 0.5 0.5], 'EdgeColor', 'k', 'DisplayName', 'Obstacle');
    end
    plot(q_start(1), q_start(2), 'go', 'MarkerFaceColor', 'g', 'MarkerSize', 10, 'LineWidth', 2, 'DisplayName', 'Start');
    plot(q_goal(1), q_goal(2), 'rx', 'MarkerSize', 12, 'LineWidth', 3, 'DisplayName', 'Goal');
    
    % Formatting
    xlabel('X');
    ylabel('Y');
    title(plot_title);
    axis equal;
    grid on;
    
    % Set axis limits based on data (same logic as plot_path)
    all_points = [path; q_start; q_goal];
    for i = 1:length(obstacles)
        all_points = [all_points; obstacles{i}];
    end
    min_x = min(all_points(:,1)) - 1;
    max_x = max(all_points(:,1)) + 1;
    min_y = min(all_points(:,2)) - 1;
    max_y = max(all_points(:,2)) + 1;
    axis([min_x max_x min_y max_y]);
    
    % Initialize dynamic elements
    h_path = plot(path(1,1), path(1,2), 'b-', 'LineWidth', 2, 'DisplayName', 'Path'); % Path line
    h_robot = plot(path(1,1), path(1,2), 'bo', 'MarkerFaceColor', 'b', 'MarkerSize', 8, 'DisplayName', 'Robot'); % Robot
    legend('show', 'Location', 'eastoutside')
    %legend('Obstacles', 'Start', 'Goal', 'Path', 'Robot', 'Location', 'best');
    hold off;
    
    % Animation loop
    for k = 1:5:size(path, 1) % Step by 5 for speed
        set(h_path, 'XData', path(1:k, 1), 'YData', path(1:k, 2));
        set(h_robot, 'XData', path(k, 1), 'YData', path(k, 2));
        drawnow;
        pause(0.01);
    end
    
    % Show final position
    set(h_path, 'XData', path(:, 1), 'YData', path(:, 2));
    set(h_robot, 'XData', path(end, 1), 'YData', path(end, 2));
    drawnow;
end