import numpy as np

class Vehicle:
    def __init__(self, mass=1500, wheelbase=2.5, max_steer=0.5, max_throttle=1.0):
        self.mass = mass  # kg
        self.wheelbase = wheelbase  # m
        self.max_steer = max_steer  # rad
        self.max_throttle = max_throttle  # normalized [0, 1]
        
        # State variables
        self.x = 0.0  # Position x
        self.y = 0.0  # Position y
        self.vx = 0.0  # Velocity in x-direction
        self.vy = 0.0  # Velocity in y-direction
        self.r = 0.0  # Yaw rate
        self.psi = 0.0  # Yaw angle
        self.terrain_friction = 0.8  # Default friction coefficient
        self.terrain_slope = 0.0  # Default slope

    def update(self, delta, throttle, dt=0.1):
        """
        Update vehicle state based on steering (delta) and throttle inputs.
        """
        # Ensure inputs are within bounds
        delta = np.clip(delta, -self.max_steer, self.max_steer)
        throttle = np.clip(throttle, -self.max_throttle, self.max_throttle)
        
        # Terrain effects
        slope_force = self.mass * 9.81 * np.sin(np.radians(self.terrain_slope))
        friction_force = self.terrain_friction * self.mass * 9.81
        
        # Simple bicycle model equations
        beta = np.arctan2(self.wheelbase / 2 * np.tan(delta), 1)
        self.x += self.vx * np.cos(self.psi + beta) * dt
        self.y += self.vx * np.sin(self.psi + beta) * dt
        self.psi += self.vx / self.wheelbase * np.tan(delta) * dt
        
        # Dynamics update
        Fx = throttle * friction_force - slope_force  # Simplified force
        self.vx += Fx / self.mass * dt
        self.vy = self.vx * np.sin(self.psi)  # Sideways velocity
        self.r = self.vx / self.wheelbase * np.tan(delta)

    def set_terrain(self, friction, slope):
        """
        Update terrain properties.
        """
        self.terrain_friction = friction
        self.terrain_slope = slope

    def get_state(self):
        """
        Return the current state of the vehicle.
        """
        return np.array([self.x, self.y, self.vx, self.vy, self.r, self.psi, self.terrain_friction, self.terrain_slope])


class RewardFunction:
    def __init__(self, track_width=5.0, progress_weight=1.0, deviation_penalty=1.0, terrain_penalty=0.5):
        self.track_width = track_width
        self.progress_weight = progress_weight
        self.deviation_penalty = deviation_penalty
        self.terrain_penalty = terrain_penalty

    def calculate(self, vehicle_state, desired_trajectory):
        """
        Calculate reward based on the vehicle's current state and desired trajectory.
        """
        x, y, vx, vy, r, psi, friction, slope = vehicle_state
        x_des, y_des = desired_trajectory
        
        # Calculate errors
        e_c = np.sqrt((x - x_des)**2 + (y - y_des)**2)  # Contouring error
        e_l = np.abs(y - y_des)  # Lateral error
        
        # Progress reward
        progress_reward = self.progress_weight * vx
        
        # Deviation and terrain penalties
        penalty = (self.deviation_penalty * (e_c + e_l) +
                   self.terrain_penalty * (1 - friction) + 
                   self.terrain_penalty * np.abs(slope))
        
        return progress_reward - penalty


# Example usage
vehicle = Vehicle()
reward_fn = RewardFunction()

# Set terrain
vehicle.set_terrain(friction=0.7, slope=10)  # Example terrain

# Simulate one step
desired_trajectory = (10, 5)  # Example target position
vehicle.update(delta=0.1, throttle=0.5)  # Apply steering and throttle
state = vehicle.get_state()
reward = reward_fn.calculate(state, desired_trajectory)

print("Vehicle State:", state)
print("Reward:", reward)
