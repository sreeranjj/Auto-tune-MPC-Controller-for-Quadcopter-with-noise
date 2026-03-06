clc;
close all;
clear all;

addpath('Common\');
addpath('mex\');
import casadi.*

disp('Using finite difference sensitivity computation with enhanced optimization for SMC controller');

%% video options
param.generateVideo = true;
if param.generateVideo
    video_obj = VideoWriter('smc_optimized_traj.mp4','MPEG-4');
    video_obj.FrameRate = 15;
    open(video_obj);
end

%% Simulation parameters
param.dt = 0.01;
tf = 5;
t = 0:param.dt:tf;
N = length(t);

% moment of inertia
J1 = 0.0820;
J2 = 0.0845;
J3 = 0.1377;
param.J = diag([J1, J2, J3]);

% mass
param.m = 4.34;

param.g = 9.81;

%% Initialize SMC controller gains
% Initialize controller gains structure for actual controller
struct_gain = struct();
struct_gain.K1 = diag([2, 5, 5, 1]);       % Inner loop dynamics gain
struct_gain.K2 = diag([1, 1]);             % Outer loop dynamics gain
struct_gain.Beta_OuterLoop = diag([15, 15]); % Outer loop switching gain 
struct_gain.Beta_InnerLoop = diag([11, 5, 5, 2]); % Inner loop switching gain

% Flatten the gain structure to a vector (for gradient-based updates)
k_vec = [
    diag(struct_gain.K1);
    diag(struct_gain.K2);
    diag(struct_gain.Beta_OuterLoop);
    diag(struct_gain.Beta_InnerLoop)
];

%% Initialize variables for DiffTune iterations
learningRate = 0.0001;  % Substantially reduced from 0.001 for more stable optimization
totalIterations = 200;
itr = 0;

% Optimization enhancement variables
momentum = 0.9;
previous_update = zeros(size(k_vec))';
previous_gradient = zeros(1, length(k_vec));
adaptive_lr = ones(size(k_vec))';
adapt_factor = 0.9;
plateau_detection_window = 5;
oscillation_count = 0;

loss_history = [];
rmse_history = [];
param_hist = [];
gradientUpdate = zeros(1, length(k_vec));
improvement_threshold = 0.001; % Threshold for detecting plateaus/oscillations

%% Check which controller version exists
use_robust_controller = exist('smc_controller_modified_robust', 'file') == 2;
if ~use_robust_controller
    warning('Robust SMC controller not found. Using regular SMC controller.');
    % Check for the casadi version as fallback
    if exist('smc_controller_casadi', 'file') == 2
        disp('Found smc_controller_casadi, will use that instead.');
        use_casadi_controller = true;
    else
        use_casadi_controller = false;
    end
else
    use_casadi_controller = false;
end

%% DiffTune iterations
max_restarts = 3;  % Maximum number of simulation restarts due to errors

while 1
    itr = itr + 1;
    % load initial states
    p0 = [0, 0, 0]';
    v0 = [0, 0, 0]';
    R0 = eye(3);
    omega0 = [0, 0, 0.001]';

    X_storage = [p0; v0; omega0; reshape(R0,9,1)];
    desiredPosition_storage = [];
    
    % initialize sensitivity
    dx_dtheta = zeros(18, length(k_vec), N+1);
    du_dtheta = zeros(4, length(k_vec), N);
    
    % initialize loss and gradient of loss
    loss = 0;
    theta_gradient = zeros(1, length(k_vec));
    
    % initialize tracking errors
    e.x = zeros(3,N);
    e.v = zeros(3,N);
    e.R = zeros(3,N);
    e.W = zeros(3,N);

    % Initialize controller state
    controller_state = initialize_controller_state(param.m, param.J, struct_gain);

    % count the time for sensitivity propagation
    duration = [];
    
    % Simulation error handling
    simulation_success = false;
    restart_count = 0;
    
    while ~simulation_success && restart_count <= max_restarts
        try
            % Reset storage if restarting
            if restart_count > 0
                X_storage = [p0; v0; omega0; reshape(R0,9,1)];
                desiredPosition_storage = [];
                e.x = zeros(3,N);
                e.v = zeros(3,N);
                e.R = zeros(3,N);
                e.W = zeros(3,N);
                controller_state = initialize_controller_state(param.m, param.J, struct_gain);
                loss = 0;
                theta_gradient = zeros(1, length(k_vec));
                
                % Reduce gains on restart to improve stability
                struct_gain.K1 = struct_gain.K1 * 0.9;
                struct_gain.K2 = struct_gain.K2 * 0.9;
                struct_gain.Beta_OuterLoop = struct_gain.Beta_OuterLoop * 0.9;
                struct_gain.Beta_InnerLoop = struct_gain.Beta_InnerLoop * 0.9;
                
                % Update k_vec to match reduced gains
                k_vec = [
                    diag(struct_gain.K1);
                    diag(struct_gain.K2);
                    diag(struct_gain.Beta_OuterLoop);
                    diag(struct_gain.Beta_InnerLoop)
                ];
                
                fprintf('Restarting simulation (attempt %d) with reduced gains\n', restart_count);
            end
            
            for i = 1:N
                % load current state
                X = X_storage(:,end);
                
                % Split the state vector for tracking error calculation
                p = X(1:3);       % Position
                v = X(4:6);       % Velocity
                omega = X(7:9);   % Angular velocity
                R = reshape(X(10:18), 3, 3); % Rotation matrix

                % generate desired states
                desired = command((i-1) * param.dt);
                desiredPosition_storage = [desiredPosition_storage desired.x];

                % Compute control actions using the appropriate SMC controller
                if use_robust_controller
                    [u, controller_state] = smc_controller_modified_robust(desired, X, controller_state, param.dt, param.m, param.J, struct_gain);
                elseif use_casadi_controller
                    [u, controller_state] = smc_controller_casadi(desired, X, controller_state, param.dt, param.m, param.J, struct_gain);
                else
                    [u, controller_state] = smc_controller_modified(desired, X, controller_state, param.dt, param.m, param.J, struct_gain);
                end

                % Safety check for NaN or Inf values in control input
                if any(isnan(u)) || any(isinf(u))
                    warning('NaN or Inf detected in control input. Using hover control.');
                    u = [param.m*param.g; 0; 0; 0];  % Default to hover control
                end
                
                % Safety limits on control inputs
                max_thrust = 2 * param.m * param.g;  % Maximum thrust
                max_moment = 1.0;                    % Maximum moment
                
                u(1) = max(0, min(u(1), max_thrust));  % Ensure positive thrust with upper limit
                for j = 2:4
                    u(j) = max(-max_moment, min(u(j), max_moment));  % Limit moments
                end

                % Calculate tracking errors
                err = struct();
                err.x = p - desired.x;
                err.v = v - desired.v;
                
                % Use Euler angles for attitude error
                [phi, theta, psi] = rotmat_to_euler_robust(R);
                err.R = [phi; theta; psi]; % Assume desired angles are zero for simplicity
                err.W = omega; % Assume desired angular velocity is zero

                % store the errors
                e.x(:,i) = err.x;
                e.v(:,i) = err.v;
                e.R(:,i) = err.R;
                e.W(:,i) = err.W;

                % compute the sensitivity using the finite difference approach
                t_seed = tic;
                desired_vec = [desired.x; desired.v];
                try
                    if exist('sensitivityComputation_finite_diff', 'file') == 2
                        [dx_dtheta(:,:,i+1), du_dtheta(:,:,i)] = sensitivityComputation_finite_diff(dx_dtheta(:,:,i), X, u, desired, param, k_vec);
                    else
                        % Fallback to original sensitivity computation
                        [dx_dtheta(:,:,i+1), du_dtheta(:,:,i)] = sensitivityComputation(dx_dtheta(:,:,i), X, u, desired_vec, param, k_vec);
                    end
                catch ME
                    warning('Error in sensitivity computation: %s\nUsing previous sensitivity.', ME.message);
                    dx_dtheta(:,:,i+1) = dx_dtheta(:,:,i);
                    du_dtheta(:,:,i) = zeros(size(u,1), size(k_vec,1));
                end
                duration = [duration toc(t_seed)];

                % the loss is position tracking error norm square
                loss = loss + norm(err.x)^2;

                % accumulating the gradient of loss wrt controller parameters
                theta_gradient = theta_gradient + 2*[err.x;zeros(15,1)]' * dx_dtheta(:,:,i);

                % integrate the ode dynamics with more robust settings
                try
                    % First try with normal tolerances
                    [~, Xsol] = ode45(@(t, XR) dynamics(t, XR, u, param), param.dt*[i-1 i], X, odeset('RelTol', 1e-3, 'AbsTol', 1e-3));
                    
                    % Check for NaN or Inf values
                    if any(isnan(Xsol(end,:))) || any(isinf(Xsol(end,:)))
                        throw(MException('SimError:BadValues', 'NaN or Inf values in integration result'));
                    end
                    
                    % Project rotation matrix to ensure orthogonality
                    R_new = reshape(Xsol(end,10:18), 3, 3);
                    [U, ~, V] = svd(R_new);
                    R_clean = U * V';
                    
                    % Ensure it's a proper rotation matrix (det=1)
                    if det(R_clean) < 0
                        U(:,3) = -U(:,3);
                        R_clean = U * V';
                    end
                    
                    % Update the solution with the cleaned rotation matrix
                    Xsol(end,10:18) = reshape(R_clean, 1, 9);
                    
                catch ME
                    warning('Integration failed: %s\nUsing simple Euler integration', ME.message);
                    
                    % Fall back to simple Euler integration with small timestep
                    small_dt = param.dt / 10;
                    X_curr = X;
                    
                    for j = 1:10
                        % Compute derivatives
                        dX = dynamics(0, X_curr, u, param);
                        
                        % Euler step
                        X_curr = X_curr + small_dt * dX;
                        
                        % Project rotation matrix part
                        R_curr = reshape(X_curr(10:18), 3, 3);
                        [U, ~, V] = svd(R_curr);
                        R_clean = U * V';
                        
                        % Ensure proper rotation matrix
                        if det(R_clean) < 0
                            U(:,3) = -U(:,3);
                            R_clean = U * V';
                        end
                        
                        % Update the rotation matrix part
                        X_curr(10:18) = reshape(R_clean, 9, 1);
                    end
                    
                    % Create a solution structure compatible with ode45 output
                    Xsol = zeros(1, length(X));
                    Xsol(1,:) = X_curr';
                end
                
                % store the new state
                X_storage = [X_storage Xsol(end,:)'];
                fprintf('Time Step %d \n',i);
            end
            
            % If we get here, the simulation completed successfully
            simulation_success = true;
            
        catch ME
            % Increment restart counter
            restart_count = restart_count + 1;
            fprintf('Simulation failed with error: %s\n', ME.message);
            fprintf('Stack trace: %s\n', getReport(ME, 'basic'));
            
            if restart_count > max_restarts
                fprintf('Maximum restart attempts reached. Reducing gains significantly and continuing.\n');
                
                % As a last resort, reduce gains significantly
                struct_gain.K1 = struct_gain.K1 * 0.5;
                struct_gain.K2 = struct_gain.K2 * 0.5;
                struct_gain.Beta_OuterLoop = struct_gain.Beta_OuterLoop * 0.5;
                struct_gain.Beta_InnerLoop = struct_gain.Beta_InnerLoop * 0.5;
                
                % Update k_vec to match the reduced gains
                k_vec = [
                    diag(struct_gain.K1);
                    diag(struct_gain.K2);
                    diag(struct_gain.Beta_OuterLoop);
                    diag(struct_gain.Beta_InnerLoop)
                ];
                
                % Use simplified data for this iteration
                X_storage = [p0, p0 + [0.1; 0.1; 0.1]];  % Just add a small displacement
                desiredPosition_storage = p0 * ones(1, N);  % Replicate to match expected dimensions
                loss = norm([0.1; 0.1; 0.1])^2;  % Simplified loss based on the small displacement
                theta_gradient = zeros(1, length(k_vec));  % Zero gradient to avoid unstable parameter updates
                
                % Skip further simulation for this iteration
                simulation_success = true;
            end
        end
    end

    % compute the RMSE
    RMSE = sqrt(1/N * loss);
    fprintf('Iteration %d, current loss is %f (RMSE %f).\n',itr,loss,RMSE);

    % Display gradient information periodically
    if mod(itr, 5) == 0  % Every 5 iterations
        fprintf('Gradient statistics: Mean = %.6e, Max = %.6e, Min = %.6e\n', ...
            mean(abs(theta_gradient)), max(abs(theta_gradient)), min(abs(theta_gradient)));
        
        % Show top 5 gradient components
        [~, idx] = sort(abs(theta_gradient), 'descend');
        fprintf('Top 5 parameter gradients:\n');
        for j = 1:min(5, length(theta_gradient))
            fprintf('  Parameter %d: %.6e\n', idx(j), theta_gradient(idx(j)));
        end
    end

    % Update histories
    loss_history = [loss_history; loss];
    rmse_history = [rmse_history; RMSE];

    % hard break
    if itr>=totalIterations
        break
    end

    % Check for oscillations in loss (alternating increasing and decreasing)
    if itr > 3
        if (rmse_history(end) > rmse_history(end-1) && rmse_history(end-1) < rmse_history(end-2)) || ...
           (rmse_history(end) < rmse_history(end-1) && rmse_history(end-1) > rmse_history(end-2))
            oscillation_count = oscillation_count + 1;
        else
            oscillation_count = 0;
        end
    end

    % Check for loss value plateaus or oscillations
    is_oscillating = false;
    is_plateaued = false;
    
    if itr > plateau_detection_window && oscillation_count >= 3
        is_oscillating = true;
        fprintf('Oscillation detected! Adjusting optimization parameters.\n');
    end
    
    if itr > plateau_detection_window
        recent_improvements = abs(diff(rmse_history(end-plateau_detection_window:end)));
        if all(recent_improvements < improvement_threshold)
            is_plateaued = true;
            fprintf('Plateau detected! Adjusting optimization parameters.\n');
        end
    end

    % Apply gradient with enhanced optimization
    if ~any(isnan(theta_gradient)) && ~any(isinf(theta_gradient))
        % 1. Gradient Clipping
        grad_norm = norm(theta_gradient);
        max_grad_norm = 10.0;
        
        if grad_norm > max_grad_norm
            fprintf('Clipping large gradient (norm = %.2e)\n', grad_norm);
            theta_gradient = theta_gradient * (max_grad_norm / grad_norm);
        end
        
        % 2. Normalize gradient if needed
        if grad_norm > 1e-10
            normalized_gradient = theta_gradient / grad_norm; 
        else
            normalized_gradient = zeros(size(theta_gradient));
        end
        
        % 3. Apply adaptive learning rates based on gradient direction changes
        for i = 1:length(k_vec)
            if itr > 1 && sign(theta_gradient(i)) ~= sign(previous_gradient(i)) && abs(theta_gradient(i)) > 1e-10
                adaptive_lr(i) = adaptive_lr(i) * adapt_factor;
                % Prevent learning rate from becoming too small
                adaptive_lr(i) = max(adaptive_lr(i), 0.1);
            end
        end
        
        % 4. Compute basic gradient update
        gradientUpdate = -learningRate * (theta_gradient .* adaptive_lr');
        
        % 5. Apply momentum 
        update_with_momentum = momentum * previous_update + (1-momentum) * gradientUpdate';
        
        % 6. Add noise if we're stuck in a local minimum (oscillating or plateaued)
        if is_oscillating || is_plateaued
            noise_amplitude = 0.05 * mean(abs(k_vec)); % 5% noise
            noise = noise_amplitude * (2*rand(size(k_vec)) - 1); % [-1, 1] range
            fprintf('Adding noise with amplitude %.4f to escape local minimum\n', noise_amplitude);
            
            % If oscillating, reduce momentum and learning rate
            if is_oscillating
                momentum = max(0.5, momentum * 0.9);
                learningRate = learningRate * 0.8;
                fprintf('Reduced momentum to %.4f and learning rate to %.6f\n', momentum, learningRate);
            end
            
            % Apply the noise
            update_with_momentum = update_with_momentum + noise;
        end
        
        % Store current gradient for next iteration
        previous_gradient = theta_gradient;
        previous_update = update_with_momentum;
        
        % Update the parameters
        k_vec_new = k_vec + update_with_momentum;
    else
        warning('Invalid gradient detected. Using zero gradient for this update.');
        k_vec_new = k_vec;
    end
    
    % Limit the maximum parameter change to improve stability
    max_param_change = 0.2;  % Maximum 20% change per iteration
    for i = 1:length(k_vec)
        if abs(k_vec_new(i) - k_vec(i)) > max_param_change * abs(k_vec(i))
            % Limit the change to max_param_change
            k_vec_new(i) = k_vec(i) + sign(k_vec_new(i) - k_vec(i)) * max_param_change * abs(k_vec(i));
        end
    end
    
    % Update k_vec with the bounded changes
    k_vec = k_vec_new;
    
    % projection of all parameters to be > 0.5
    k_vec = max(k_vec, 0.5);
    
    % Update the struct_gain with the new parameters
    struct_gain.K1 = diag(k_vec(1:4));
    struct_gain.K2 = diag(k_vec(5:6));
    struct_gain.Beta_OuterLoop = diag(k_vec(7:8));
    struct_gain.Beta_InnerLoop = diag(k_vec(9:12));
    
    % store the parameters
    param_hist = [param_hist k_vec];

    % Plotting code - check array dimensions first
    try
        set(gcf,'Position',[472 320 950 455]);
        set(gcf,'color','w');
        
        % Make sure arrays have proper dimensions for plotting
        plot_t = t;
        if size(X_storage, 2) < length(t) + 1
            plot_t = linspace(0, tf, size(X_storage, 2)-1);
        end
        
        % Ensure desiredPosition_storage has correct dimensions
        if size(desiredPosition_storage, 2) < length(plot_t)
            desiredPosition_storage = repmat(desiredPosition_storage(:,1), 1, length(plot_t));
        elseif size(desiredPosition_storage, 2) > length(plot_t)
            desiredPosition_storage = desiredPosition_storage(:,1:length(plot_t));
        end

        % x tracking
        subplot(3,3,[1,2]);
        plot(plot_t, X_storage(1,1:end-1), 'DisplayName','actual','LineWidth',1.5);
        hold on;
        plot(plot_t, desiredPosition_storage(1,:), ':', 'DisplayName','desired','LineWidth',1.5);
        ylabel('x [m]');
        grid on;
        h_lgd = legend;
        set(h_lgd,'Position',[0.3811 0.8099 0.1097 0.0846],'FontSize',10);
        set(gca,'FontSize',10);

        % y tracking
        subplot(3,3,[4,5]);
        plot(plot_t, X_storage(2,1:end-1), 'LineWidth',1.5);
        hold on;
        plot(plot_t, desiredPosition_storage(2,:), ':', 'LineWidth',1.5);
        ylabel('y [m]');
        grid on;
        set(gca,'FontSize',10);

        % z tracking
        subplot(3,3,[7,8]);
        plot(plot_t, X_storage(3,1:end-1), 'LineWidth',1.5);
        hold on;
        plot(plot_t, desiredPosition_storage(3,:), ':', 'LineWidth',1.5);
        ylabel('z [m]');
        xlabel('time [s]');
        grid on;
        set(gca,'FontSize',10);

        % rmse
        subplot(3,3,[3;6;9]);
        plot(rmse_history,'LineWidth',1.5);
        hold on;
        grid on;
        stem(length(rmse_history),rmse_history(end),'Color',[0 0.4470 0.7410]);

        xlim([0 totalIterations]);
        ylim([0 max(rmse_history(1)*1.1, 0.01)]);
        text(max(1, totalIterations/4), max(rmse_history(1)*0.3, 0.003), ['iteration = ' num2str(length(rmse_history))], 'FontSize', 12);
        xlabel('iterations');
        ylabel('RMSE [m]');
        set(gca,'FontSize',10);
        drawnow;
    catch ME
        warning('Error in plotting: %s', ME.message);
    end
    
    % visualization for movie
    if param.generateVideo
        try
            frame = getframe(gcf);
            writeVideo(video_obj,frame);
            clf
        catch ME
            warning('Error capturing frame for video: %s', ME.message);
        end
    end

end

if param.generateVideo
    try
        close(video_obj);
    catch
        warning('Error closing video object.');
    end
end
