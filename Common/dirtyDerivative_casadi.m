function [dxdt, next_state] = dirtyDerivative_casadi(x, Ts, state)
% DIRTYDERIVATIVE_CASADI Computes a filtered derivative compatible with CasADi
%
% Provides a first-order derivative implementation that works with CasADi
% symbolic variables, based on a band-limited low-pass filter with transfer
% function: G(s) = s/(tau*s + 1)
%
% Inputs:
%   x     - Current signal value (can be a CasADi symbolic variable)
%   Ts    - Sample time (can be a CasADi symbolic variable)
%   state - Structure containing filter state:
%           .tau  - Filter time constant
%           .x_d1 - Previous signal value
%           .dxdt - Previous derivative value
%
% Outputs:
%   dxdt       - Computed derivative
%   next_state - Updated filter state for the next iteration

    % Extract state variables
    tau = state.tau;
    
    % Handle initialization case
    if isfield(state, 'order') && state.order > 0
        next_state = state;
        next_state.order = state.order - 1;
        next_state.x_d1 = x;
        dxdt = zeros(size(x));
        return;
    end
    
    % Handle first real update (when x_d1 or dxdt might be empty)
    if isempty(state.x_d1)
        next_state = state;
        next_state.x_d1 = x;
        next_state.dxdt = zeros(size(x));
        dxdt = zeros(size(x));
        return;
    end
    
    if isempty(state.dxdt)
        state.dxdt = zeros(size(x));
    end
    
    % Ensure x_d1 and x have the same size
    if ~isequal(size(state.x_d1), size(x))
        state.x_d1 = reshape(state.x_d1, size(x));
    end
    
    % Ensure dxdt has the same size
    if ~isequal(size(state.dxdt), size(x))
        state.dxdt = reshape(state.dxdt, size(x));
    end
    
    % Extract remaining state variables now that sizes are fixed
    x_d1 = state.x_d1;
    dxdt_prev = state.dxdt;
    
    % Calculate digital derivative constants
    a1 = (2*tau - Ts)/(2*tau + Ts);
    a2 = 2/(2*tau + Ts);
    
    % Calculate derivative
    dxdt = a1 * dxdt_prev + a2 * (x - x_d1);
    
    % Prepare next state
    next_state = state;
    next_state.x_d1 = x;
    next_state.dxdt = dxdt;
end