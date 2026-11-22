from backend import DTYPE, np


class LayerNormalization:
    def __init__(self, d_model, epsilon=1e-5):
        self.epsilon = epsilon
        self.gamma = np.ones(d_model, dtype=DTYPE)
        self.beta = np.zeros(d_model, dtype=DTYPE)
        self.grad_gamma = np.zeros_like(self.gamma)
        self.grad_beta = np.zeros_like(self.beta)
        self.normalized = None
        self.std_inv = None

    def forward(self, inputs):
        mean = np.mean(inputs, axis=-1, keepdims=True)
        variance = np.var(inputs, axis=-1, keepdims=True)
        self.std_inv = 1.0 / np.sqrt(variance + self.epsilon)
        self.normalized = (inputs - mean) * self.std_inv
        return self.normalized * self.gamma + self.beta

    def backward(self, grad_output):
        d_model = grad_output.shape[-1]
        grad_flat = grad_output.reshape(-1, d_model)
        self.grad_gamma += np.sum(grad_flat * self.normalized.reshape(-1, d_model), axis=0)
        self.grad_beta += np.sum(grad_flat, axis=0)

        grad_normalized = grad_output * self.gamma
        sum_grad = np.sum(grad_normalized, axis=-1, keepdims=True)
        sum_grad_norm = np.sum(grad_normalized * self.normalized, axis=-1, keepdims=True)
        return (
            self.std_inv
            / d_model
            * (d_model * grad_normalized - sum_grad - self.normalized * sum_grad_norm)
        )

    def get_params(self):
        return [self.gamma, self.beta], [self.grad_gamma, self.grad_beta]
