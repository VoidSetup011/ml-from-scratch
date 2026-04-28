# ml-from-scratch

This repository contains my self-driven study projects on classical machine learning algorithms. The goal is to understand how core ML methods work internally, not only how to use them through high-level libraries.

## Contents

- `notebooks/01_linear_regression.ipynb` - linear regression from scratch
- `notebooks/02_optimization.ipynb` - gradient descent and optimization methods
- `notebooks/03_sgd.ipynb` - stochastic and mini-batch gradient descent experiments
- `notebooks/04_linear_classification.ipynb` - linear classification and logistic regression
- `notebooks/05_knn.ipynb` - k-nearest neighbors

## Focus

The project focuses on implementing key components manually, running experiments, visualizing convergence and comparing results with standard library implementations where appropriate.

## Practical Value

The repository demonstrates understanding of the mathematical and algorithmic foundations of machine learning, including optimization, loss functions, gradients, regularization, metrics and model evaluation.

## Structure

```text
ml-from-scratch/
  README.md
  requirements.txt
  notebooks/
    01_linear_regression.ipynb
    02_optimization.ipynb
    03_sgd.ipynb
    04_linear_classification.ipynb
    05_knn.ipynb
    modules/
      __init__.py
      optimizers.py
```

The `notebooks/modules` package is included so the SGD notebook can import helper optimizers without additional setup.
