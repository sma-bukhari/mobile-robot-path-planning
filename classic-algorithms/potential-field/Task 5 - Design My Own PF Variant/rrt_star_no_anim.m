
function path = rrt_star_no_anim(start, goal, obstacles, clearance, opts)
% RRT_STAR  RRT* planner in 2D bounded workspace [0,12] x [0,12]
%
% path = rrt_star(start, goal, obstacles, clearance, opts)
%
% start, goal: 1x2 [x y]
% obstacles: cell array; each cell is an Mx2 array of polygon vertices [x y]
% clearance: scalar distance to keep from obstacles
% opts: optional struct with fields:
%   maxIter (default 6000)
%   stepSize (default 0.5)
%   searchRadius (default 1.0)
%   goalSampleRate (default 0.05)
%   plot (default true)
%
% Returns path as Nx2 array of waypoints (empty if not found)

% --- default options
if nargin < 5, opts = struct(); end
if ~isfield(opts,'maxIter'), opts.maxIter = 6000; end
if ~isfield(opts,'stepSize'), opts.stepSize = 0.5; end
if ~isfield(opts,'searchRadius'), opts.searchRadius = 1.0; end
if ~isfield(opts,'goalSampleRate'), opts.goalSampleRate = 0.05; end
if ~isfield(opts,'plot'), opts.plot = true; end

bounds = [-2 14; -2 14]; % x and y bounds

% Validate inputs
start = reshape(start,1,2);
goal  = reshape(goal,1,2);
if any(start < bounds(:,1)') || any(start > bounds(:,2)') || ...
   any(goal  < bounds(:,1)') || any(goal  > bounds(:,2)')
    error('Start or goal outside workspace bounds [0,12].');
end

% Node structure: x, y, parent (index), cost
nodes(1).xy = start;
nodes(1).parent = 0;
nodes(1).cost = 0;

% Quick check: if start or goal are too close to obstacle -> fail
if ~isSafePoint(start, obstacles, clearance) || ~isSafePoint(goal, obstacles, clearance)
    warning('Start or goal within clearance distance of an obstacle. Returning empty path.');
    path = [];
    return;
end

% If plotting requested, initialize
% if opts.plot
%     figure; hold on; axis equal;
%     xlim(bounds(1,:)); ylim(bounds(2,:));
%     title('RRT*');
%     % draw obstacles
%     for k=1:numel(obstacles)
%         poly = obstacles{k};
%         if isempty(poly), continue; end
%         patch(poly(:,1), poly(:,2), [0.8 0.2 0.2], 'FaceAlpha', 0.6, 'EdgeColor','k');
%     end
%     plot(start(1), start(2), 'go', 'MarkerFaceColor','g', 'MarkerSize',8);
%     plot(goal(1),  goal(2),  'ro', 'MarkerFaceColor','r', 'MarkerSize',8);
%     drawnow;
% end

rng('shuffle');

goalReached = false;
goalIndex = -1;

for iter = 1:opts.maxIter
    % Sample point (with goal bias)
    if rand < opts.goalSampleRate
        qRand = goal;
    else
        qRand = [bounds(1,1) + rand*(bounds(1,2)-bounds(1,1)), ...
                 bounds(2,1) + rand*(bounds(2,2)-bounds(2,1))];
    end

    % Find nearest node
    coords = vertcat(nodes.xy);
    dists = sqrt(sum((coords - qRand).^2,2));
    [~, idxNearest] = min(dists);
    qNearest = nodes(idxNearest).xy;

    % Steer
    dir = qRand - qNearest;
    d = norm(dir);
    if d <= opts.stepSize
        qNew = qRand;
    else
        qNew = qNearest + (dir / d) * opts.stepSize;
    end

    % Skip if out of bounds or unsafe
    if any(qNew < bounds(:,1)') || any(qNew > bounds(:,2)') 
        continue;
    end
    if ~isSegmentSafe(qNearest, qNew, obstacles, clearance)
        continue;
    end

    % Create new node with tentative parent = nearest
    newNode.xy = qNew;
    newNode.parent = idxNearest;
    newNode.cost = nodes(idxNearest).cost + norm(qNew - qNearest);

    % Find neighbors within search radius
    coords = vertcat(nodes.xy);
    nNodes = size(coords,1);
    r = opts.searchRadius; % fixed radius; can be adapted based on nNodes if desired
    neighborIdx = find(sqrt(sum((coords - qNew).^2,2)) <= r)';

    % Choose best parent among neighbors
    bestParent = newNode.parent;
    bestCost = newNode.cost;
    for j = neighborIdx
        if isSegmentSafe(nodes(j).xy, qNew, obstacles, clearance)
            c = nodes(j).cost + norm(qNew - nodes(j).xy);
            if c < bestCost
                bestCost = c;
                bestParent = j;
            end
        end
    end
    newNode.parent = bestParent;
    newNode.cost = bestCost;

    % Append node
    nodes(end+1) = newNode;
    newIdx = numel(nodes);

    % Rewire neighbors to possibly go through new node
    for j = neighborIdx
        if j == newIdx, continue; end
        if isSegmentSafe(nodes(newIdx).xy, nodes(j).xy, obstacles, clearance)
            newCost = nodes(newIdx).cost + norm(nodes(newIdx).xy - nodes(j).xy);
            if newCost < nodes(j).cost
                nodes(j).parent = newIdx;
                nodes(j).cost = newCost;
            end
        end
    end

    % Plot edge
%     if opts.plot
%         plot([nodes(newIdx).xy(1), nodes(nodes(newIdx).parent).xy(1)], ...
%              [nodes(newIdx).xy(2), nodes(nodes(newIdx).parent).xy(2)], '-b');
%         drawnow limitrate;
%     end

    % Check connection to goal
    if norm(nodes(newIdx).xy - goal) <= opts.stepSize && ...
       isSegmentSafe(nodes(newIdx).xy, goal, obstacles, clearance)
        % add goal as node
        goalNode.xy = goal;
        goalNode.parent = newIdx;
        goalNode.cost = nodes(newIdx).cost + norm(goal - nodes(newIdx).xy);
        nodes(end+1) = goalNode;
        goalIndex = numel(nodes);
        goalReached = true;
        %fprintf('Goal reached at iter %d\n', iter);
        break;
    end
end

% If goal reached, extract path. Otherwise find nearest node to goal and try connect.
if ~goalReached
    % try to connect nearest node to goal if collision-free (optional)
    coords = vertcat(nodes.xy);
    distsToGoal = sqrt(sum((coords - goal).^2,2));
    [minD, idxMin] = min(distsToGoal);
    if minD <= opts.stepSize && isSegmentSafe(nodes(idxMin).xy, goal, obstacles, clearance)
        goalNode.xy = goal;
        goalNode.parent = idxMin;
        goalNode.cost = nodes(idxMin).cost + norm(goal - nodes(idxMin).xy);
        nodes(end+1) = goalNode;
        goalIndex = numel(nodes);
        goalReached = true;
        fprintf('Goal connected after iterations by nearest.\n');
    end
end

if ~goalReached
    warning('RRT*: failed to find path to goal within maxIter. Returning empty path.');
    path = [];
    return;
end

% Backtrack to form path
pathNodes = [];
cur = goalIndex;
while cur ~= 0
    pathNodes = [nodes(cur).xy; pathNodes]; %#ok<AGROW>
    cur = nodes(cur).parent;
end
path = pathNodes;

% Optionally draw final path
% if opts.plot && ~isempty(path)
%     plot(path(:,1), path(:,2), '-m', 'LineWidth',2.5);
%     plot(path(:,1), path(:,2), 'ko', 'MarkerFaceColor','y');
%     drawnow;
% end

% ---------- FINAL PLOT (draw tree only once) ----------
if opts.plot
    figure; hold on; axis equal;
    xlim(bounds(1,:)); ylim(bounds(2,:));
    title('RRT* Result');

    % Draw obstacles
    for k = 1:numel(obstacles)
        poly = obstacles{k};
        if ~isempty(poly)
            patch(poly(:,1), poly(:,2), [0.8 0.2 0.2], ...
                  'FaceAlpha', 0.6, 'EdgeColor', 'k');
        end
    end

    % Draw all edges of the tree
    for i = 2:numel(nodes)
        p = nodes(i).xy;
        parent = nodes(i).parent;
        pp = nodes(parent).xy;
        plot([p(1) pp(1)], [p(2) pp(2)], '-b');  % tree edges
    end

    % Draw start and goal
    plot(start(1), start(2), 'go', 'MarkerFaceColor','g', 'MarkerSize',8);
    plot(goal(1), goal(2), 'ro', 'MarkerFaceColor','r', 'MarkerSize',8);

    % Draw path (if it exists)
    if ~isempty(path)
        plot(path(:,1), path(:,2), '-m', 'LineWidth', 2.5);
        plot(path(:,1), path(:,2), 'ko', 'MarkerFaceColor','y');
    end

    hold off;
end


% --------------------- Helper functions ---------------------

    function safe = isSafePoint(pt, obs, cl)
        % point must be at least cl away from obstacle (not inside)
        safe = true;
        for k=1:numel(obs)
            poly = obs{k};
            if isempty(poly), continue; end
            % if inside polygon -> unsafe
            if inpolygon(pt(1), pt(2), poly(:,1), poly(:,2))
                safe = false; return;
            end
            % compute min distance to polygon edges
            md = minPointToPolygonDistance(pt, poly);
            if md < cl
                safe = false; return;
            end
        end
    end

    function safe = isSegmentSafe(p1, p2, obs, cl)
        % sample along segment and check distance to polygons (approximation)
        safe = true;
        L = norm(p2 - p1);
        if L == 0
            safe = isSafePoint(p1, obs, cl); return;
        end
        % choose sampling step proportional to clearance and stepSize
        ds = min( cl/2, opts.stepSize/4 );
        if ds <= 0, ds = 0.1; end
        nSamples = max(ceil(L/ds), 1);
        for t = linspace(0,1,nSamples)
            pt = p1 + (p2 - p1) * t;
            if ~isSafePoint(pt, obs, cl)
                safe = false; return;
            end
        end
        % Also check edges intersection allowing clearance: if the straight
        % segment intersects polygon inflated by clearance - sampling above usually catches it.
    end

    function d = minPointToPolygonDistance(pt, poly)
        % minimum Euclidean distance from point to polygon edges
        % poly is Mx2 array with vertices in order
        m = size(poly,1);
        dlist = inf(m,1);
        for ii = 1:m
            a = poly(ii,:);
            b = poly(mod(ii,m)+1,:);
            dlist(ii) = pointToSegmentDistance(pt, a, b);
        end
        d = min(dlist);
    end

    function d = pointToSegmentDistance(p, a, b)
        % distance from point p to segment ab
        % p, a, b are 1x2
        ap = p - a;
        ab = b - a;
        ab2 = dot(ab,ab);
        if ab2 == 0
            d = norm(p - a);
            return;
        end
        t = dot(ap,ab) / ab2;
        t = max(0, min(1,t));
        proj = a + t*ab;
        d = norm(p - proj);
    end

end
