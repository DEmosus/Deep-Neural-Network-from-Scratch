import numpy as np


def sigmoid(Z):
    """
    Implements the sigmoid activation function.

    Arguments:
    Z -- numpy array of any shape (the input to the activation function, often W.X + b)

    Returns:
    A -- output of sigmoid(Z), same shape as Z
    cache -- returns Z as well, useful during backpropagation
    """

    # Sigmoid formula: 1 / (1 + e^(-Z))
    A = 1 / (1 + np.exp(-Z))

    # Cache Z for use in backward pass (needed to compute derivative later)
    cache = Z

    return A, cache


def relu(Z):
    """
    Implements the ReLU activation function.

    Arguments:
    Z -- numpy array of any shape (the input to the activation function, often W.X + b)

    Returns:
    A -- output of ReLU(Z), same shape as Z
         ReLU(Z) = max(0, Z)
    cache -- returns Z as well, useful during backpropagation
    """

    # ReLU sets negative values to 0, keeps positive values unchanged
    A = np.maximum(0, Z)

    # Sanity check: output shape must match input shape
    assert A.shape == Z.shape

    # Cache Z for use in backward pass
    cache = Z
    return A, cache


def relu_backward(dA, cache):
    """
    Implements the backward propagation for a single ReLU unit.

    Arguments:
    dA -- gradient of the loss with respect to the activation output A
          (same shape as Z)
    cache -- Z (stored during forward pass)

    Returns:
    dZ -- gradient of the loss with respect to Z
    """

    Z = cache

    # Copy dA into dZ (so we can modify values safely)
    dZ = np.array(dA, copy=True)

    # Derivative of ReLU:
    #   dZ = dA if Z > 0
    #   dZ = 0 if Z <= 0
    dZ[Z <= 0] = 0

    # Sanity check: output shape must match input shape
    assert dZ.shape == Z.shape

    return dZ


def sigmoid_backward(dA, cache):
    """
    Implements the backward propagation for a single Sigmoid unit.

    Arguments:
    dA -- gradient of the loss with respect to the activation output A
          (same shape as Z)
    cache -- Z (stored during forward pass)

    Returns:
    dZ -- gradient of the loss with respect to Z
    """

    Z = cache

    # Recompute sigmoid(Z) to get activation value
    s = 1 / (1 + np.exp(-Z))

    # Derivative of sigmoid:
    #   sigmoid'(Z) = s * (1 - s)
    # So:
    #   dZ = dA * sigmoid'(Z)
    dZ = dA * s * (1 - s)

    # Sanity check: output shape must match input shape
    assert dZ.shape == Z.shape

    return dZ
