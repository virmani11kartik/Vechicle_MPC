import flax
import flax.linen as nn
import jax
import jax.numpy as jnp
from jax import random
from flax.training import train_state

# Define a simple MLP network for the policy
class PolicyNetwork(nn.Module):
    hidden_units: int = 128

    def setup(self):
        self.dense1 = nn.Dense(self.hidden_units)
        self.dense2 = nn.Dense(self.hidden_units)
        self.out = nn.Dense(2)  # Output: [steering, throttle]

    def __call__(self, state):
        x = jax.nn.relu(self.dense1(state))
        x = jax.nn.relu(self.dense2(x))
        return self.out(x)  # Returns [steering, throttle]

# Initialize the model
def create_policy():
    return PolicyNetwork()

# Initialize the parameters
def initialize_params(key):
    model = create_policy()
    params = model.init(key, jnp.ones((1, 8)))  # Input state dimension (8 for vehicle state)
    return params
