from backend import DTYPE, np


class Linear:
    def __init__(self, input_dim, output_dim, include_bias=True):
        self.weights = (np.random.randn(input_dim, output_dim) * 0.02).astype(DTYPE)
        self.grad_weights = np.zeros_like(self.weights)
        self.include_bias = include_bias
        if include_bias:
            self.biases = np.zeros(output_dim, dtype=DTYPE)
            self.grad_biases = np.zeros_like(self.biases)
        self.inputs = None

    def forward(self, inputs):
        self.inputs = inputs
        output = inputs @ self.weights
        if self.include_bias:
            output = output + self.biases
        return output

    def backward(self, grad_output):
        inputs_flat = self.inputs.reshape(-1, self.inputs.shape[-1])
        grad_output_flat = grad_output.reshape(-1, grad_output.shape[-1])
        self.grad_weights += inputs_flat.T @ grad_output_flat
        if self.include_bias:
            self.grad_biases += grad_output_flat.sum(axis=0)
        return (grad_output_flat @ self.weights.T).reshape(self.inputs.shape)

    def get_params(self):
        if self.include_bias:
            return [self.weights, self.biases], [self.grad_weights, self.grad_biases]
        return [self.weights], [self.grad_weights]
