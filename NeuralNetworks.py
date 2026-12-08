# NeuralNetworks.py
#
# Goal: build a neural network from scratch.
# Libraries: Python and NumPy only. Nothing else.
#
# BUILD PLAN (sections, in order):
#   1. Activation functions (ReLU + its derivative)     done
#   2. Input (load MNIST images) + a single neuron (weights, bias, forward pass)    
#   3. A dense layer (many neurons at once, using NumPy matrices)
#   4. A full network (stack layers, forward pass through all of them)
#   5. Loss function (measures how wrong the network's output is)
#   6. Backpropagation (compute gradients, layer by layer, backwards)
#   7. Training loop (gradient descent: update weights, repeat)
#   8. Test it on a small problem (e.g. XOR) and check the accuracy

import os
import numpy as np


# =============================================================================
# SECTION 1: Activation functions            <- WE START HERE
# What we build: functions that let the network learn curved, non-linear
# patterns instead of only straight-line ones. We use ReLU, which passes
# positive numbers through unchanged and turns negative numbers into 0.
# =============================================================================

def relu(x):
    

    return np.maximum(0, x)


def relu_derivative(x):
    # Slope of ReLU at x: 1 where x is positive, 0 otherwise.
    # Needed later for backpropagation (Section 6).
    return np.where(x > 0, 1.0, 0.0)




# =============================================================================
# SECTION 2: Input and a single neuron       (input: done, neuron: not started)
# What we build: one neuron = inputs * weights + bias, then an activation.
# =============================================================================


MNIST_IMAGES_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "train-images-idx3-ubyte",
    "train-images.idx3-ubyte",
)


def load_mnist_images(path):
    with open(path, "rb") as f:
        data = f.read()

    magic = int.from_bytes(data[0:4], "big")
    if magic != 2051:  # 0x00000803: unsigned bytes, 3 dimensions
        raise ValueError(f"Not an MNIST image file (magic number {magic})")

    count = int.from_bytes(data[4:8], "big")
    rows = int.from_bytes(data[8:12], "big")
    cols = int.from_bytes(data[12:16], "big")

    pixels = np.frombuffer(data, dtype=np.uint8, offset=16)
    images = pixels.reshape(count, rows * cols)
    return images.astype(np.float64) / 255.0


# The input: all 60,000 training images as one NumPy array, shape (60000, 784).
input = load_mnist_images(MNIST_IMAGES_PATH)


# Quick check: print the shape and value range of input.
if __name__ == "__main__":
    print("input shape:", input.shape)
    print("min:", input.min(), "max:", input.max())


# =============================================================================
# SECTION 3: A dense layer                   (not started yet)
# What we build: a layer of many neurons, computed at once with a matrix
# multiplication (np.dot). Holds its weights, biases, and forward pass.
# =============================================================================


# =============================================================================
# SECTION 4: A full network                  (not started yet)
# What we build: a list of layers; the forward pass feeds the output of each
# layer into the next.
# =============================================================================


# =============================================================================
# SECTION 5: Loss function                   (not started yet)
# What we build: a number that says how far the network's output is from the
# correct answer (e.g. mean squared error). Training tries to make it smaller.
# =============================================================================


# =============================================================================
# SECTION 6: Backpropagation                 (not started yet)
# What we build: the chain rule applied from the loss back through every
# layer, producing a gradient for every weight and bias.
# =============================================================================


# =============================================================================
# SECTION 7: Training loop                   (not started yet)
# What we build: repeat forward pass -> loss -> backprop -> weight update
# (gradient descent) many times.
# =============================================================================


# =============================================================================
# SECTION 8: Testing                         (not started yet)
# What we build: train on a small known problem (XOR) and check that the
# network predicts the right answers.
# =============================================================================
