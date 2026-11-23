from backend import DTYPE, np, scatter_add


class EmbaddingLayer:
    def __init__(self, vocab_size, embadding_dim):
        self.embaddings = (np.random.randn(vocab_size, embadding_dim) * 0.02).astype(DTYPE)
        self.gradients = np.zeros_like(self.embaddings)
        self.inputs = None

    def forward(self, inputs):
        self.inputs = inputs
        return self.embaddings[inputs]

    def backward(self, prev_grad):
        scatter_add(self.gradients, self.inputs, prev_grad)

    def get_params(self):
        return [self.embaddings], [self.gradients]
