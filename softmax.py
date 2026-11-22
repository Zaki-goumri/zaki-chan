from backend import np


def apply_softmax(inputs):
    exps = np.exp(inputs - np.max(inputs, axis=-1, keepdims=True))
    return exps / np.sum(exps, axis=-1, keepdims=True)


def softmax_backward(softmax_out, prev_grad):
    dot = np.sum(prev_grad * softmax_out, axis=-1, keepdims=True)
    return softmax_out * (prev_grad - dot)


class Softmax:
    def __init__(self):
        self.softmax_out = None

    def forward(self, inputs):
        self.softmax_out = apply_softmax(inputs)
        return self.softmax_out

    def backward(self, prev_grad):
        return softmax_backward(self.softmax_out, prev_grad)
