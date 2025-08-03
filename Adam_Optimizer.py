from flax.optim import Adam

# Create the optimizer
def create_optimizer(params, learning_rate=1e-3):
    optimizer = Adam(learning_rate).create(params)
    return optimizer
