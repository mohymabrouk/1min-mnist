# 1min-mnist

Permuted MNIST competition project optimized for limited hardware (&lt;1 min per episode, 4 GB RAM, 2 CPU cores, no GPU). Hosted on ml-arena.com

## Agent Class

A simple wrapper around RandomForestClassifier designed for tasks such as MNIST classification. It flattens input tensors automatically and handles training and prediction.

## Overview

The Agent class encapsulates a random forest model with configurable parameters. It's meant for datasets like MNIST where each sample may be a 2D array (e.g., 28×28 images).

## Features

- Uses RandomForestClassifier from scikit-learn
- Handles multi-dimensional inputs (automatically reshapes)
- Supports easy training and prediction

## Requirements

- Python 3.8+
- scikit-learn
