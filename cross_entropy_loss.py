from backend import np


class CrossEntropyLoss:
    def __init__(self):
        self.probs = None
        self.targets = None

    def forward(self, logits, targets):
        shifted = logits - np.max(logits, axis=-1, keepdims=True)
        log_probs = shifted - np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))
        self.probs = np.exp(log_probs)
        self.targets = targets.reshape(-1)
        rows = np.arange(self.targets.size)
        return -np.mean(log_probs.reshape(self.targets.size, -1)[rows, self.targets])

    def backward(self):
        grad = self.probs.copy()
        flat = grad.reshape(self.targets.size, -1)
        flat[np.arange(self.targets.size), self.targets] -= 1
        return grad / self.targets.size
