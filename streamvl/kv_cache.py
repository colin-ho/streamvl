"""KV caches that grow without copying, in 16 or 8 bits, and FlashAttention 3 to read them.

`VirtualLayer` reserves virtual addresses for the whole context window and maps physical GPU memory as video arrives, 2 MB at a
time. Keys and values never move, and there is no spare capacity beyond the last 2 MB. `Float8Layer` stores them as FP8,
which halves them again. Only FlashAttention 3 reads FP8.
"""
import ctypes

import torch

from .engine import GrowingLayer, long_history_attention
from .fused import FLOAT8_MAX

SPLITS = 64  # of the keys, for FP8. Adding up fewer products at a time keeps the H100's FP8 rounding error small


class Location(ctypes.Structure):  # CUmemLocation
    _fields_ = [("type", ctypes.c_int), ("id", ctypes.c_int)]


class Properties(ctypes.Structure):  # CUmemAllocationProp, with its last struct as 8 zero bytes
    _fields_ = [("type", ctypes.c_int), ("handles", ctypes.c_int), ("location", Location),
                ("windows", ctypes.c_void_p), ("flags", ctypes.c_ubyte * 8)]


class Access(ctypes.Structure):  # CUmemAccessDesc
    _fields_ = [("location", Location), ("flags", ctypes.c_int)]


class VirtualMemory:
    """`size` bytes of virtual addresses on the GPU. `grow` maps physical memory to the first ones, `shrink` unmaps it."""
    page = driver = None

    @classmethod
    def call(cls, name, *args):
        code = getattr(cls.driver, name)(*args)
        if code == 2:
            raise torch.OutOfMemoryError(name)
        if code:
            raise RuntimeError(f"{name} returned {code}")

    def __init__(self, size):
        cls = VirtualMemory
        if cls.driver is None:
            cls.driver = ctypes.CDLL("libcuda.so.1")
            on_gpu = Location(1, torch.cuda.current_device())
            cls.kind, cls.access = Properties(type=1, location=on_gpu), Access(on_gpu, 3)
            page = ctypes.c_size_t()
            cls.call("cuMemGetAllocationGranularity", ctypes.byref(page), ctypes.byref(cls.kind), 0)
            cls.page = page.value
        self.size, self.mapped, start = -(-size // self.page) * self.page, 0, ctypes.c_uint64()
        self.call("cuMemAddressReserve", ctypes.byref(start), ctypes.c_size_t(self.size), ctypes.c_size_t(0),
                  ctypes.c_uint64(0), ctypes.c_ulonglong(0))
        self.start = start.value

    def grow(self, size):
        while self.mapped < size:
            handle, at, page = ctypes.c_ulonglong(), ctypes.c_uint64(self.start + self.mapped), ctypes.c_size_t(self.page)
            create = lambda: self.call("cuMemCreate", ctypes.byref(handle), page, ctypes.byref(self.kind), ctypes.c_ulonglong(0))
            try:
                create()
            except torch.OutOfMemoryError:  # PyTorch may be holding freed memory
                torch.cuda.empty_cache()
                create()
            self.call("cuMemMap", at, page, ctypes.c_size_t(0), handle, ctypes.c_ulonglong(0))
            self.call("cuMemRelease", handle)  # the memory itself stays until it is unmapped
            self.call("cuMemSetAccess", at, page, ctypes.byref(self.access), ctypes.c_size_t(1))
            self.mapped += self.page

    def shrink(self, size):
        """The GPU must have finished using it."""
        keep = -(-size // self.page) * self.page
        if self.mapped > keep:
            self.call("cuMemUnmap", ctypes.c_uint64(self.start + keep), ctypes.c_size_t(self.mapped - keep))
            self.mapped = keep

    def free(self):
        self.shrink(0)
        self.call("cuMemAddressFree", ctypes.c_uint64(self.start), ctypes.c_size_t(self.size))

    def tensor(self):
        """All of it, as int16. The first page must be mapped, or PyTorch can't tell which GPU it is on."""
        self.__cuda_array_interface__ = dict(shape=(self.size // 2,), typestr="<i2", data=(self.start, False), version=3)
        return torch.as_tensor(self, device="cuda")


class VirtualLayer(GrowingLayer):
    """Keys and values in virtual memory, as [tokens, heads, size], so each grows at its end."""
    memory = ()

    def _grow(self, needed, like):
        if needed > self.max_length:
            raise RuntimeError(f"{needed} tokens exceeds the limit of {self.max_length}")
        first = not self.memory
        if first:
            self.token_bytes = like[0, :, 0].nbytes
            self.memory = [VirtualMemory(self.max_length * self.token_bytes) for _ in range(2)]
        for m in self.memory:
            m.grow(needed * self.token_bytes)
        if first:
            self._keys, self._values = (
                m.tensor().view(like.dtype)[:self.max_length * self.token_bytes // like.element_size()]
                .view(1, self.max_length, like.shape[1], like.shape[3]).transpose(1, 2) for m in self.memory)
        self._count()

    def _count(self):
        self.capacity = min(m.mapped for m in self.memory) // self.token_bytes

    def shrink(self, length):
        """Keep `length` tokens and release the memory after them."""
        self.truncate(length)
        for m in self.memory:
            m.shrink(length * self.token_bytes)
        self._count()

    def free(self):
        self.keys = self.values = self._keys = self._values = None
        for m in self.memory:
            m.free()
        self.memory = ()


class Float8Layer(VirtualLayer):
    """Keys and values as FP8, with one scale per key/value head. The first update sets the scales, leaving room for values
    twice as large. Stored as uint8, which every PyTorch operation can move."""
    scales = None
    kernels = None  # a fused.Kernels, for every layer
    latest = None   # the layer updated last, which is the one attention reads next

    def update(self, keys, values, *args, **kwargs):
        if self.scales is None:
            self.scales = [largest(x, (0, 2, 3)) * 2 / FLOAT8_MAX for x in (keys, values)]
        start = self.get_seq_length()
        end = start + keys.shape[2]
        if end > self.capacity:
            self._grow(end, torch.empty(keys.shape, dtype=torch.uint8, device="meta"))
        for x, scale, stored in zip((keys, values), self.scales, (self._keys, self._values)):
            self.kernels.to_float8(x, scale, stored.transpose(1, 2)[:, start:end])
        self.is_initialized, Float8Layer.latest = True, self
        self.truncate(end)
        return self.keys, self.values


def largest(x, dims):
    return torch.linalg.vector_norm(x, float("inf"), dims, dtype=torch.float32)


class FlashAttention3:
    """An attention function for Transformers. `calls` counts how often it ran on 16-bit and on FP8 keys and values."""

    def __init__(self, kernel=None):
        self.kernel, self.calls = kernel or flash_attention_3(), {"bfloat16": 0, "float8": 0}

    def __call__(self, module, query, key, value, attention_mask, scaling=None, **kwargs):
        if key.dtype == torch.uint8:
            return self.float8(query, key, value, scaling), None
        new, total = query.shape[2], key.shape[2]
        if new == 1 or new == total:  # FlashAttention 2 is as fast for one token
            return long_history_attention(module, query, key, value, attention_mask, scaling, **kwargs)
        self.calls["bfloat16"] += 1
        # num_splits=0 splits the keys to use the whole GPU. The default, 1, leaves most of it idle for a few queries
        return self.kernel(*(t.transpose(1, 2) for t in (query, key, value)), softmax_scale=scaling, causal=True, num_splits=0), None

    def float8(self, query, key, value, scaling):
        """Queries have to be FP8 too. Each call gives them one scale per key/value head."""
        self.calls["float8"] += 1
        layer, (_, heads, tokens, size) = Float8Layer.latest, query.shape
        scale = largest(query.unflatten(1, (key.shape[1], -1)), (0, 2, 3, 4)) / FLOAT8_MAX
        small = torch.empty(1, tokens, heads, size, dtype=torch.uint8, device=query.device)
        layer.kernels.to_float8(query, scale, small)
        scales = dict(zip(("q_descale", "k_descale", "v_descale"), (x[None] for x in (scale, *layer.scales))))
        return self.kernel(*(x.view(torch.float8_e4m3fn) for x in (small, key.transpose(1, 2), value.transpose(1, 2))),
                           softmax_scale=scaling, causal=True, num_splits=SPLITS, **scales)


def flash_attention_3():
    try:
        from flash_attn_interface import flash_attn_func
    except ImportError:
        from flash_attn_3.flash_attn_interface import flash_attn_func

    def call(*args, **kwargs):
        try:
            return flash_attn_func(*args, **kwargs)
        except RuntimeError as e:  # it allocates through PyTorch's C interface, which loses the type of the error
            if "aoti_torch" in str(e) and ("empty" in str(e) or "zeros" in str(e)):
                raise torch.OutOfMemoryError(str(e)[:200]) from None
            raise
    return call
