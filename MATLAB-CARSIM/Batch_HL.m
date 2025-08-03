function [x_low, y_low] = generate_low_fidelity_data()
    % Parameters
    dt = 0.1; % Time step
    t_span = 0:dt:10; % Simulation time
    num_samples = 1000; % Number of input samples
    
    % Generate random inputs: [v, delta, a]
    v = rand(num_samples, 1) * 10; % Velocity (m/s)
    delta = rand(num_samples, 1) * pi/6; % Steering angle (rad)
    a = rand(num_samples, 1) * 2 - 1; % Acceleration (m/s^2)
    inputs = [v, delta, a];
    
    % Simulate low-fidelity model
    x_low = inputs; % Inputs as features
    y_low = zeros(num_samples, 3); % Outputs: [xdot, ydot, thetadot]
    
    for i = 1:num_samples
        [xdot, ydot, thetadot] = simplified_bicycle_model(v(i), delta(i), a(i), dt);
        y_low(i, :) = [xdot, ydot, thetadot];
    end
end

function [xdot, ydot, thetadot] = simplified_bicycle_model(v, delta, a, dt)
    % Simplified bicycle model equations (no friction, no slope)
    L = 2.5; % Wheelbase (m)
    beta = atan(0.5 * tan(delta));
    
    xdot = v * cos(beta);
    ydot = v * sin(beta);
    thetadot = v * tan(delta) / L;
end

function [x_high, y_high] = generate_high_fidelity_data()
    % Parameters
    dt = 0.1; % Time step
    t_span = 0:dt:10; % Simulation time
    num_samples = 1000; % Number of input samples
    
    % Generate random inputs: [v, delta, a]
    v = rand(num_samples, 1) * 10; % Velocity (m/s)
    delta = rand(num_samples, 1) * pi/6; % Steering angle (rad)
    a = rand(num_samples, 1) * 2 - 1; % Acceleration (m/s^2)
    slope = rand(num_samples, 1) * 0.1; % Slope effect (gradient)
    friction = rand(num_samples, 1) * 0.5 + 0.5; % Friction coefficient
    inputs = [v, delta, a, slope, friction];
    
    % Simulate high-fidelity model
    x_high = inputs; % Inputs as features
    y_high = zeros(num_samples, 3); % Outputs: [xdot, ydot, thetadot]
    
    for i = 1:num_samples
        [xdot, ydot, thetadot] = enhanced_bicycle_model(v(i), delta(i), a(i), slope(i), friction(i), dt);
        y_high(i, :) = [xdot, ydot, thetadot];
    end
end

function [xdot, ydot, thetadot] = enhanced_bicycle_model(v, delta, a, slope, friction, dt)
    % Enhanced bicycle model equations (with friction and slope effects)
    L = 2.5; % Wheelbase (m)
    g = 9.81; % Gravity (m/s^2)
    beta = atan(0.5 * tan(delta));
    
    % Adjust velocity based on friction and slope
    v_effective = v * friction - g * sin(slope) * dt;
    
    xdot = v_effective * cos(beta);
    ydot = v_effective * sin(beta);
    thetadot = v_effective * tan(delta) / L;
end

% Generate low-fidelity and high-fidelity data
[x_low, y_low] = generate_low_fidelity_data();
[x_high, y_high] = generate_high_fidelity_data();

% Save to CSV for Python GP code
csvwrite('low_fidelity_data.csv', [x_low, y_low]);
csvwrite('high_fidelity_data.csv', [x_high, y_high]);
