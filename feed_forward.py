from linear import Linear
from relu import ReLU


class FeedForward:
    def __init__(self, input_dim, hidden_dim, output_dim):
        self.linear1 = Linear(input_dim, hidden_dim)
        self.linear2 = Linear(hidden_dim, output_dim)
        self.activation = ReLU()

    def forward(self, inputs):
        x = self.linear1.forward(inputs)
        x = self.activation.forward(x)
        return self.linear2.forward(x)

    def backward(self, grad_output):
        grad_output = self.linear2.backward(grad_output)
        grad_output = self.activation.backward(grad_output)
        return self.linear1.backward(grad_output)

    def get_params(self):
        params, grads = [], []
        for layer in (self.linear1, self.linear2):
            p, g = layer.get_params()
            params += p
            grads += g
        return params, grads
