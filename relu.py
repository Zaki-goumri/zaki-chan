from backend import np


class ReLU:
    def __init__(self):
        self.relu_out = None

    def forward(self, inputs):
        self.relu_out = np.maximum(0, inputs)
        return self.relu_out

    def backward(self, prev_grad):
        return prev_grad * (self.relu_out > 0)
