# NeuralNetworks.py
#
# Goal: build a neural network from scratch.
# Libraries: Python and NumPy only. Nothing else.
#
# BUILD PLAN (sections, in order):
#   1. Activation functions (ReLU + its derivative)     done
#   2. Input (load images from train.csv) + a single neuron (weights, bias, forward pass)
#   3. A dense layer (many neurons at once, using NumPy matrices)
#   4. A full network (stack layers, forward pass through all of them)
#   5. Loss function (measures how wrong the network's output is)
#   6. Backpropagation (compute gradients, layer by layer, backwards)
#   7. Training loop (gradient descent: update weights, repeat)
#   8. Test it on a small problem (e.g. XOR) and check the accuracy

import csv
import os
import struct
import zlib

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
# SECTION 2: Inputs and neurons       (input: done, neuron: not started)
# What we build: one neuron = inputs * weights + bias, then an activation.
# =============================================================================


PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = os.path.join(PROJECT_DIR, "train.csv")


def read_png_pixels(path):
    # Decode an 8-bit grayscale PNG into a 2D NumPy array of pixel values 0-255.
    # Uses only Python's built-in zlib module to undo the PNG compression.
    with open(path, "rb") as f:
        data = f.read()

    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError(f"Not a PNG file: {path}")

    width = height = None
    idat_parts = []
    pos = 8
    while pos < len(data):
        length = int.from_bytes(data[pos:pos + 4], "big")
        chunk_type = data[pos + 4:pos + 8]
        chunk = data[pos + 8:pos + 8 + length]
        pos += 12 + length  # 4 length + 4 type + data + 4 CRC

        if chunk_type == b"IHDR":
            width, height, bit_depth, color_type = struct.unpack(">IIBB", chunk[:10])
            if bit_depth != 8 or color_type != 0:
                raise ValueError(f"Expected an 8-bit grayscale PNG: {path}")
        elif chunk_type == b"IDAT":
            idat_parts.append(chunk)
        elif chunk_type == b"IEND":
            break

    raw = zlib.decompress(b"".join(idat_parts))

    # Each row starts with a filter type byte, then one byte per pixel.
    # Undo the filter so every row holds the real pixel values.
    stride = width
    pixels = bytearray(width * height)
    prev = bytearray(stride)  # the row above; all zeros for the first row
    i = 0
    for y in range(height):
        filter_type = raw[i]
        line = bytearray(raw[i + 1:i + 1 + stride])
        i += 1 + stride
        for x in range(stride):
            left = line[x - 1] if x > 0 else 0
            up = prev[x]
            up_left = prev[x - 1] if x > 0 else 0
            if filter_type == 0:
                predictor = 0
            elif filter_type == 1:
                predictor = left
            elif filter_type == 2:
                predictor = up
            elif filter_type == 3:
                predictor = (left + up) // 2
            elif filter_type == 4:
                p = left + up - up_left
                pa, pb, pc = abs(p - left), abs(p - up), abs(p - up_left)
                if pa <= pb and pa <= pc:
                    predictor = left
                elif pb <= pc:
                    predictor = up
                else:
                    predictor = up_left
            else:
                raise ValueError(f"Unknown PNG filter type {filter_type}: {path}")
            line[x] = (line[x] + predictor) & 255
        pixels[y * stride:(y + 1) * stride] = line
        prev = line

    return np.frombuffer(bytes(pixels), dtype=np.uint8).reshape(height, width)


def load_csv_dataset(csv_path):
    # train.csv has one row per image: "filepath,label", where filepath is
    # relative to the project folder (e.g. train/0/16585.png).
    # Returns images as an (N, 784) float array scaled to 0-1, and labels as (N,).
    images = []
    labels = []
    with open(csv_path, newline="") as f:
        for row in csv.DictReader(f):
            image_path = os.path.join(PROJECT_DIR, row["filepath"])
            images.append(read_png_pixels(image_path).reshape(-1))
            labels.append(int(row["label"]))

    images = np.array(images, dtype=np.float64) / 255.0
    labels = np.array(labels, dtype=np.int64)
    return images, labels


# The input: all training images as one NumPy array, shape (60000, 784),
# and their labels (which digit each image shows).
input, labels = load_csv_dataset(CSV_PATH)


# Quick check: print the shapes and value range of input.
if __name__ == "__main__":
    print("input shape:", input.shape)
    print("labels shape:", labels.shape)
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
