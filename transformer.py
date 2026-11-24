from feed_forward import FeedForward
from multihead_attention import MultiHeadAttention
from normalization import LayerNormalization


class TransformerBlock:
    def __init__(self, d_model, num_heads, ln_position="pre"):
        if ln_position not in ("pre", "post"):
            raise ValueError("ln_position must be 'pre' or 'post'")
        self.ln_position = ln_position
        self.multihead_attention = MultiHeadAttention(d_model, num_heads)
        self.layer_norm1 = LayerNormalization(d_model)
        self.feed_forward = FeedForward(d_model, d_model * 4, d_model)
        self.layer_norm2 = LayerNormalization(d_model)

    def forward(self, inputs):
        if self.ln_position == "pre":
            x = inputs + self.multihead_attention.forward(self.layer_norm1.forward(inputs))
            return x + self.feed_forward.forward(self.layer_norm2.forward(x))

        x = self.layer_norm1.forward(inputs + self.multihead_attention.forward(inputs))
        return self.layer_norm2.forward(x + self.feed_forward.forward(x))

    def backward(self, grad_output):
        if self.ln_position == "pre":
            grad_x = grad_output + self.layer_norm2.backward(
                self.feed_forward.backward(grad_output)
            )
            return grad_x + self.layer_norm1.backward(
                self.multihead_attention.backward(grad_x)
            )

        grad_sum2 = self.layer_norm2.backward(grad_output)
        grad_x = grad_sum2 + self.feed_forward.backward(grad_sum2)
        grad_sum1 = self.layer_norm1.backward(grad_x)
        return grad_sum1 + self.multihead_attention.backward(grad_sum1)

    def get_params(self):
        params, grads = [], []
        for layer in (
            self.layer_norm1,
            self.multihead_attention,
            self.layer_norm2,
            self.feed_forward,
        ):
            p, g = layer.get_params()
            params += p
            grads += g
        return params, grads
