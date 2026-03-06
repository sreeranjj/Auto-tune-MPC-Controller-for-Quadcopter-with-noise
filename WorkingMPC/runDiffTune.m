function [theta_opt, loss_hist] = runDiffTune()

rng(0);  % Reproducibility

%% Initial parameters
theta = [ones(6,1); 0.1*ones(4,1)];  % 6 output weights, 4 MV weights
alpha = 0.2;                         % Learning rate
maxIter = 20;                        % Max number of tuning iterations
delta = 1e-2;                        % Finite diff step
loss_hist = zeros(maxIter,1);

for iter = 1:maxIter
    % Evaluate current loss
    loss = evaluateMPCWithTheta(theta);
    loss_hist(iter) = loss;
    fprintf("Iter %d | Loss: %.4f\n", iter, loss);

    % Estimate gradient using finite differences
    grad = zeros(size(theta));
    for i = 1:length(theta)
        theta_perturbed = theta;
        theta_perturbed(i) = theta_perturbed(i) + delta;
        loss_perturbed = evaluateMPCWithTheta(theta_perturbed);
        grad(i) = (loss_perturbed - loss) / delta;
    end

    % Gradient descent update
    theta = theta - alpha * grad;

    % Optional: projection to keep weights positive
    theta = max(theta, 0.01);
end

theta_opt = theta;

% Plot loss history
figure;
plot(1:maxIter, loss_hist, '-o', 'LineWidth', 2);
xlabel('Iteration'); ylabel('RMSE Loss');
title('DiffTune: NMPC Weight Optimization');

end
