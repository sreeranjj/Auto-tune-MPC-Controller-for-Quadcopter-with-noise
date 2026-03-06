function controller_state = initialize_controller_state(m, J, struct_gain)
    % Initialize controller state structure for SMC controller
    controller_state = struct();
    
    % Dirty derivative filters
    controller_state.dyidt = struct('tau', 0.0125, 'order', 1, 'x_d1', [], 'dxdt', []);
    controller_state.dyidt2 = struct('tau', 0.025, 'order', 2, 'x_d1', [], 'dxdt', []);
    controller_state.dyodt = struct('tau', 0.025, 'order', 1, 'x_d1', [], 'dxdt', []);
    controller_state.dyodt2 = struct('tau', 0.05, 'order', 2, 'x_d1', [], 'dxdt', []);
    
    % Previous thrust
    controller_state.u1_d1 = 0;
    
    % Previous control input (for fallback)
    controller_state.prev_u = [m*9.81; 0; 0; 0];  % Default control - hover
    
    % Physical parameters
    controller_state.g = 9.81;
    controller_state.mass = m;
    controller_state.I = J;
    
    % Control gains - check if input is symbolic or a regular MATLAB struct
    if isa(struct_gain, 'casadi.MX') || isa(struct_gain, 'casadi.SX')
        % If it's a CasADi symbolic variable, we're likely in the auto-generation phase
        warning('Symbolic struct_gain detected. Skipping gain assignment in controller_state.');
        controller_state.K1 = diag([2, 5, 5, 1]);        % Use default values instead
        controller_state.K2 = diag([1, 1]);
        controller_state.Beta_OuterLoop = diag([15, 15]);
        controller_state.Beta_InnerLoop = diag([11, 5, 5, 2]);
    else
        % For regular MATLAB struct, copy the values directly
        controller_state.K1 = struct_gain.K1;
        controller_state.K2 = struct_gain.K2;
        controller_state.Beta_OuterLoop = struct_gain.Beta_OuterLoop;
        controller_state.Beta_InnerLoop = struct_gain.Beta_InnerLoop;
    end
end