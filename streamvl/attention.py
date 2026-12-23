"""Full attention over a long history, at a cost close to the hardware's.

Stock Transformers has two costs that grow with history. `DynamicLayer`
concatenates, so every append rewrites all earlier keys and values. And when
several tokens arrive on top of a cache it passes a mask, which rules out the
Flash kernel, and expands the key/value heads into one real copy per query head
sharing them (four for Qwen3.5-4B).
"""
from torch.nn.attention.bias import causal_lower_right
from torch.nn.functional import scaled_dot_product_attention
from transformers.cache_utils import DynamicLayer
from transformers.integrations.sdpa_attention import sdpa_attention_forward
from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

LONG_HISTORY = "sdpa_long_history"


def long_history_attention(module, query, key, value, attention_mask, scaling=None, **kwargs):
    """Causal attention that describes the mask to Flash instead of building it."""
    new, total = query.shape[2], key.shape[2]
    if attention_mask is not None:
        raise ValueError("this attention is always causal and takes no mask")
    if new == 1 or new == total:  # Let SDPA select the backend.
        return sdpa_attention_forward(module, query, key, value, None, scaling=scaling, **kwargs)
    # Lower right: new token i sees all history and new tokens up to i. SDPA's own
    # is_causal means upper left, which would hide the history.
    out = scaled_dot_product_attention(
        query, key, value, attn_mask=causal_lower_right(new, total), scale=scaling,
        enable_gqa=key.shape[1] != query.shape[1])
    return out.transpose(1, 2).contiguous(), None


def no_mask(*args, attention_mask=None, **kwargs):
    if attention_mask is not None and not attention_mask.all():
        raise ValueError("padding is not supported")


ALL_ATTENTION_FUNCTIONS.register(LONG_HISTORY, long_history_attention)
ALL_MASK_ATTENTION_FUNCTIONS.register(LONG_HISTORY, no_mask)


class GrowingLayer(DynamicLayer):
    """Keys and values in a buffer with spare room, so appends write only new tokens.

    The buffer doubles when full, so copying stays proportional to tokens added.
    """

    def __init__(self, max_length, initial=4096):
        super().__init__()
        self.max_length, self.capacity, self._initial = max_length, 0, initial

    def update(self, key_states, value_states, *args, **kwargs):
        start = self.get_seq_length()
        end = start + key_states.shape[-2]
        if end > self.capacity:
            self._grow(end, key_states)
        self._keys[..., start:end, :] = key_states
        self._values[..., start:end, :] = value_states
        self.is_initialized = True
        self.truncate(end)
        return self.keys, self.values

    def truncate(self, length):
        """Keep the first `length` tokens. Nothing is copied or cleared."""
        self.keys, self.values = self._keys[..., :length, :], self._values[..., :length, :]

    def _grow(self, needed, like):
        if needed > self.max_length:
            raise RuntimeError(f"{needed} tokens exceeds the limit of {self.max_length}")
        start = self.get_seq_length()
        self.capacity = min(self.max_length, max(needed, 2 * self.capacity, self._initial))
        for name, old in (("_keys", self.keys), ("_values", self.values)):
            new = like.new_empty(*like.shape[:-2], self.capacity, like.shape[-1])
            if start:
                new[..., :start, :] = old
            setattr(self, name, new)
