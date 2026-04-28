import numpy as np
from abc import ABC, abstractmethod


class BaseOptimizer(ABC):
    def __init__(self, learning_rate: float):
        self.lr = learning_rate
        self.k = 0

    @abstractmethod
    def step(self, weights: np.ndarray, grad: np.ndarray) -> np.ndarray:
        pass


class GradientDescent(BaseOptimizer):
    def __init__(self, learning_rate: float = 0.005):
        super().__init__(learning_rate)

    def step(self, weights: np.ndarray, grad: np.ndarray) -> np.ndarray:
        return weights - self.lr * grad


class PolyakGradientDescent(BaseOptimizer):
    def __init__(self, learning_rate: float = 0.005, momentum_scale: float = 0.9):
        super().__init__(learning_rate)
        self.momentum = momentum_scale
        self.v = None

    def step(self, weights: np.ndarray, grad: np.ndarray) -> np.ndarray:
        if self.v is None:
            self.v = np.zeros_like(weights)

        self.v = self.lr * grad + self.momentum * self.v
        return weights - self.v


class NesterovGradientDescent(BaseOptimizer):
    def __init__(self, learning_rate: float = 0.005, momentum_scale: float = 0.9):
        super().__init__(learning_rate)
        self.momentum = momentum_scale
        self.v = None

    def step(self, weights: np.ndarray, grad: np.ndarray) -> np.ndarray:
        if self.v is None:
            self.v = np.zeros_like(weights)

        v_prev = self.v.copy()
        self.v = self.momentum * self.v + self.lr * grad
        return weights - (self.momentum * v_prev + self.lr * grad)


class AdaptiveGradientDescent(BaseOptimizer):
    def __init__(self, learning_rate: float = 0.005, epsilon: float = 0.001):
        super().__init__(learning_rate)
        self.eps = epsilon
        self.grad_scaler = None

    def step(self, weights: np.ndarray, grad: np.ndarray) -> np.ndarray:
        if self.grad_scaler is None:
            self.grad_scaler = np.zeros_like(weights)

        self.grad_scaler += grad ** 2
        scaled_grad = grad / np.sqrt(self.grad_scaler + self.eps)
        return weights - self.lr * scaled_grad


class RMSPropGradientDescent(BaseOptimizer):
    def __init__(
        self,
        learning_rate: float = 0.005,
        decay_rate: float = 0.9,
        epsilon: float = 0.001,
    ):
        super().__init__(learning_rate)
        self.gamma = decay_rate
        self.eps = epsilon
        self.grad_scaler = None

    def step(self, weights: np.ndarray, grad: np.ndarray) -> np.ndarray:
        if self.grad_scaler is None:
            self.grad_scaler = np.zeros_like(weights)

        self.grad_scaler = self.gamma * self.grad_scaler + (1 - self.gamma) * (grad ** 2)
        scaled_grad = grad / np.sqrt(self.grad_scaler + self.eps)
        return weights - self.lr * scaled_grad


class AdaptiveMomentumGradientDescent(BaseOptimizer):
    def __init__(
        self,
        learning_rate: float = 0.01,
        beta_1: float = 0.9,
        beta_2: float = 0.99,
        epsilon: float = 1e-8,
    ):
        super().__init__(learning_rate)
        self.b1 = beta_1
        self.b2 = beta_2
        self.eps = epsilon
        self.v = None
        self.G = None

    def step(self, weights: np.ndarray, grad: np.ndarray) -> np.ndarray:
        if self.v is None:
            self.v = np.zeros_like(weights)
        if self.G is None:
            self.G = np.zeros_like(weights)

        self.k += 1

        self.v = self.b1 * self.v + (1 - self.b1) * grad
        self.G = self.b2 * self.G + (1 - self.b2) * (grad ** 2)

        v_hat = self.v / (1 - self.b1 ** self.k)
        G_hat = self.G / (1 - self.b2 ** self.k)

        return weights - self.lr * v_hat / (np.sqrt(G_hat) + self.eps)


class NesterovAdaptiveMomentumGradientDescent(BaseOptimizer):
    def __init__(
        self,
        learning_rate: float = 0.01,
        beta_1: float = 0.9,
        beta_2: float = 0.99,
        epsilon: float = 1e-8,
    ):
        super().__init__(learning_rate)
        self.b1 = beta_1
        self.b2 = beta_2
        self.eps = epsilon
        self.v = None
        self.G = None

    def step(self, weights: np.ndarray, grad: np.ndarray) -> np.ndarray:
        if self.v is None:
            self.v = np.zeros_like(weights)
        if self.G is None:
            self.G = np.zeros_like(weights)

        self.k += 1

        self.v = self.b1 * self.v + (1 - self.b1) * grad
        self.G = self.b2 * self.G + (1 - self.b2) * (grad ** 2)

        v_nag = self.b1 * self.v + (1 - self.b1) * grad

        v_hat = v_nag / (1 - self.b1 ** self.k)
        G_hat = self.G / (1 - self.b2 ** self.k)

        return weights - self.lr * v_hat / (np.sqrt(G_hat) + self.eps)