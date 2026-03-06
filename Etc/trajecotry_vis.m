% Script to plot the 3D figure-8 trajectory
% from the command_3dfigure8 function
addpath('Common\');
clear all;
close all;

% Define time vector
t_max = 10;  % Maximum time
dt = 0.01;   % Time step
t = 0:dt:t_max;  % Time vector

% Allocate arrays for position
n_points = length(t);
x = zeros(3, n_points);

% Generate trajectory points
for i = 1:n_points
    desired = command_3dfigure8(t(i));
    x(:, i) = desired.x;
end

% Create 3D plot
figure('Position', [100, 100, 800, 600]);
plot3(x(1,:), x(2,:), x(3,:), 'LineWidth', 2);
grid on;
xlabel('X (m)');
ylabel('Y (m)');
zlabel('Z (m)');
title('3D Figure-8 Trajectory');

% Add visualization enhancements
hold on;

% Mark the starting point
plot3(x(1,1), x(2,1), x(3,1), 'ro', 'MarkerSize', 10, 'MarkerFaceColor', 'r');

% Add time annotations at regular intervals
interval = round(n_points / 10);
for i = 1:interval:n_points
    text(x(1,i), x(2,i), x(3,i), [' t=' num2str(t(i), '%.1f')]);
    plot3(x(1,i), x(2,i), x(3,i), 'b.', 'MarkerSize', 10);
end

% Set viewpoint
view(30, 20);

% Generate separate 2D plots
figure('Position', [100, 100, 800, 600]);

% X vs time
subplot(3,1,1);
plot(t, x(1,:), 'LineWidth', 1.5);
grid on;
ylabel('X (m)');
title('X Position vs Time');

% Y vs time
subplot(3,1,2);
plot(t, x(2,:), 'LineWidth', 1.5);
grid on;
ylabel('Y (m)');
title('Y Position vs Time');

% Z vs time
subplot(3,1,3);
plot(t, x(3,:), 'LineWidth', 1.5);
grid on;
xlabel('Time (s)');
ylabel('Z (m)');
title('Z Position vs Time');

% Create 2D projections of the 3D curve
figure('Position', [100, 100, 800, 600]);

% XY plane
subplot(2,2,1);
plot(x(1,:), x(2,:), 'LineWidth', 1.5);
grid on;
xlabel('X (m)');
ylabel('Y (m)');
title('XY Plane Projection');
axis equal;

% XZ plane
subplot(2,2,2);
plot(x(1,:), x(3,:), 'LineWidth', 1.5);
grid on;
xlabel('X (m)');
ylabel('Z (m)');
title('XZ Plane Projection');
axis equal;

% YZ plane
subplot(2,2,3);
plot(x(2,:), x(3,:), 'LineWidth', 1.5);
grid on;
xlabel('Y (m)');
ylabel('Z (m)');
title('YZ Plane Projection');
axis equal;

% Create an animated 3D visualization
figure('Position', [100, 100, 800, 600]);
title('3D Figure-8 Trajectory Animation');
xlabel('X (m)');
ylabel('Y (m)');
zlabel('Z (m)');
grid on;
view(30, 20);
axis equal;

% Set axis limits
min_x = min(x(1,:)) - 0.1;
max_x = max(x(1,:)) + 0.1;
min_y = min(x(2,:)) - 0.1;
max_y = max(x(2,:)) + 0.1;
min_z = min(x(3,:)) - 0.1;
max_z = max(x(3,:)) + 0.1;
axis([min_x max_x min_y max_y min_z max_z]);

% Draw the complete trajectory as a reference
hold on;
plot3(x(1,:), x(2,:), x(3,:), 'Color', [0.7 0.7 0.7], 'LineWidth', 1);

% Create animated line
h_line = animatedline('LineWidth', 2, 'Color', 'b');
h_point = plot3(x(1,1), x(2,1), x(3,1), 'ro', 'MarkerSize', 8, 'MarkerFaceColor', 'r');

% Add text for time display
h_time = text(max_x, max_y, max_z, 'Time: 0.0s', 'FontSize', 12);

% Animation speed
speed_factor = 5; % Adjust to make animation faster or slower
pause_time = dt / speed_factor;

for i = 1:n_points
    % Add point to animated line
    addpoints(h_line, x(1,i), x(2,i), x(3,i));
    
    % Update point marker
    set(h_point, 'XData', x(1,i), 'YData', x(2,i), 'ZData', x(3,i));
    
    % Update time display
    set(h_time, 'String', ['Time: ' num2str(t(i), '%.1f') 's']);
    
    drawnow;
    pause(pause_time);
end

fprintf('Visualization complete!\n');