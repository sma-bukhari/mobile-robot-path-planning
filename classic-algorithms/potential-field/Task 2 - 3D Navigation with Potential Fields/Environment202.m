clc; clear; close all;

%% ================================
%   START & GOAL
% =================================
q_start = [-8.0, -8.0, 0.0];
q_goal  = [ 9.0,  9.0, 0.0];

%% ================================
%   SPHERICAL OBSTACLES
% =================================
obstacles = [
    -6.0, -6.0, 0.0, 2.5;
    -3.0, -3.0, 0.0, 2.2;
     0.0, -1.0, 1.0, 2.0;
     3.0,  1.0, 0.0, 2.4;
     6.0,  4.0, 0.0, 2.1;
     8.0,  7.0, 0.0, 2.0;
    -2.0,  2.5, 1.5, 1.8;
     4.5, -2.5, -1.2, 1.7;
     1, 4.5, 2, 1.6;
];
num_obs = size(obstacles, 1);

%% ================================
%   APF PARAMETERS (TUNED)
% =================================
k_att = 6.0;
k_rep = 4.0;       % reduced repulsion
Q_star = 1;       % smaller obstacle influence radius
eta = 0.2;

%% Local Minima Escape
stagnation_threshold = 0.08;
F_kick = 45;
kick_duration = 5;
kick_timer = 0;
kick_vector = [0 0 0];

MaxIter = 15000;
epsilon = 0.35;

q_current = q_start;
path = q_current;

disp("Starting APF with oscillation-based escape...");

%% ================================
%   MAIN LOOP
% =================================
for iter = 1:MaxIter

    % Goal reached?
    if norm(q_current - q_goal) < epsilon
        disp(" SUCCESS: Robot reached the goal!");
        break;
    end

    %% Attractive force
    F_attr = k_att * (q_goal - q_current);

    %% Repulsive force
    [min_dist, idx] = find_nearest_distance(q_current, obstacles);
    F_rep = [0 0 0];

    if min_dist < Q_star
        c = obstacles(idx,1:3);
        r = obstacles(idx,4);

        q_minus_c = q_current - c;
        d = norm(q_minus_c) - r;

        grad = k_rep * (1/d - 1/Q_star) * (-1/d^2);
        F_rep = -grad * (q_minus_c / norm(q_minus_c));

        %% Gradual weakening of repulsion if not too close
        if min_dist > Q_star * 0.5
            F_rep = 0.4 * F_rep;
        end
    end

    %% Total force
    F_total = F_attr + F_rep;

    %% ----- Local Minima Detection (Movement-Based) -----
    stagnation_detected = false;
    if size(path,1) > 2
        movement = norm(q_current - path(end-2,:));
        if movement < stagnation_threshold
            stagnation_detected = true;
        end
    end

    %% Apply Escape Kick if Needed
    if kick_timer > 0
        F_total = F_total + kick_vector;
        kick_timer = kick_timer - 1;

    elseif stagnation_detected
        disp(" ROBOT STUCK → Applying escape kick!");

        v = rand(1,3) - 0.5;
        v = v / norm(v);

        kick_vector = F_kick * v;
        kick_timer = kick_duration;
        F_total = F_total + kick_vector;
    end

    %% Move Robot
    q_next = q_current + eta * (F_total / norm(F_total));
    q_current = q_next;
    path = [path; q_current];
end

if iter >= MaxIter
    disp(" FAILURE: Max iterations reached. Goal not achieved.");
end

%% ================================
%   PLOTTING
% =================================
figure;
hold on; grid on; axis equal;
xlabel('X'); ylabel('Y'); zlabel('Z');
title('3D APF Path');

for i = 1:num_obs
    c = obstacles(i,1:3);
    r = obstacles(i,4);
    [x,y,z] = sphere(50);
    surf(r*x+c(1), r*y+c(2), r*z+c(3), 'FaceAlpha',0.8, 'EdgeColor','none');
end

plot3(path(:,1),path(:,2),path(:,3),'b-','LineWidth',3);
plot3(q_start(1),q_start(2),q_start(3),'go','MarkerSize',12,'MarkerFaceColor','g');
plot3(q_goal(1), q_goal(2), q_goal(3),'ro','MarkerSize',12,'MarkerFaceColor','r');

view(40,30);
hold off;


%% Helper
function [min_dist, idx] = find_nearest_distance(q, obstacles)
    distances = vecnorm(obstacles(:,1:3) - q, 2, 2) - obstacles(:,4);
    [min_dist, idx] = min(distances);
end
