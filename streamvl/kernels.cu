// Fused CUDA kernels for Qwen3.5's Gated DeltaNet layers, RMSNorm, and the conversion of keys and values to FP8.
//
//   conv_norm    causal convolution, SiLU and the L2 norm of queries and keys; then each token's decay and beta
//   recurrence   the gated delta rule, one token after another
//   norm_gate    RMSNorm of the output, times SiLU(z); then the convolution's state
//   rmsnorm      RMSNorm of one token
//   to_float8    bfloat16 to FP8 (E4M3), with one scale per key/value head
//
// Every thread block has 32 threads and works on one head of one token. In `recurrence` it works on COLUMNS columns of one
// head's state. Tokens of several streams are concatenated: starts[n] is the first token of stream n, and conv[n] and
// state[n] are the addresses of its convolution and recurrent states, which are updated in place.
//
// fused.py compiles this file for the GPU. It also compiles as C++, where EACH loops over the 32 threads and every
// per-thread variable is a row of an array, so the arithmetic can be tested without a GPU.
typedef unsigned short bf16;
typedef long long address;
#ifdef __CUDACC_RTC__
#define FN static __device__ __forceinline__
#define THREADS 1
#define EACH for (int t = threadIdx.x, me = 0, once = 1; once; once = 0)
#define KERNEL(name, params, args) extern "C" __global__ void name(params) { name##_block(blockIdx.x, args); }
FN unsigned bits(float x) { return __float_as_uint(x); }
FN float number(unsigned x) { return __uint_as_float(x); }
FN float inverse_root(float x) { return rsqrtf(x); }
template <int N> FN void sum_over_threads(float (&a)[1][N]) {
    for (int far = 16; far; far /= 2)
        for (int n = 0; n < N; n++) a[0][n] += __shfl_xor_sync(0xffffffffu, a[0][n], far);
}
#else
#include <cmath>
#include <cstring>
#define FN static inline
#define THREADS 32
#define EACH for (int t = 0, me = 0; t < 32; me = ++t)
#define KERNEL(name, params, args) extern "C" void name(int blocks, params) { for (int b = 0; b < blocks; b++) name##_block(b, args); }
FN unsigned bits(float x) { unsigned y; memcpy(&y, &x, 4); return y; }
FN float number(unsigned x) { float y; memcpy(&y, &x, 4); return y; }
FN float inverse_root(float x) { return 1 / sqrtf(x); }
template <int N> FN void sum_over_threads(float (&a)[32][N]) {
    for (int n = 0; n < N; n++) {
        float sum = 0;
        for (int t = 0; t < 32; t++) sum += a[t][n];
        for (int t = 0; t < 32; t++) a[t][n] = sum;
    }
}
#endif
#define P(...) __VA_ARGS__
#define EPS 1e-6f
#define TAPS 4                         // width of the convolution, in tokens
#define ROWS (HEAD / 32)               // of a head's HEAD rows, how many each thread has

FN float get(bf16 x) { return number((unsigned)x << 16); }
FN bf16 put(float x) { unsigned u = bits(x); return (u + 0x7fff + (u >> 16 & 1)) >> 16; }  // rounds to nearest, ties to even
FN float rounded(float x) { return get(put(x)); }
FN float sigmoid(float x) { return 1 / (1 + expf(-x)); }

// RMSNorm of one token. Rows of x are `stride` elements apart.
FN void rmsnorm_block(int b, const bf16 *x, const bf16 *weight, bf16 *y, int stride, int size) {
    float sum[THREADS][1];
    x += (address)b * stride, y += (address)b * size;
    EACH {
        sum[me][0] = 0;
        for (int i = t; i < size; i += 32) sum[me][0] += get(x[i]) * get(x[i]);
    }
    sum_over_threads(sum);
    EACH {
        float r = inverse_root(sum[me][0] / size + EPS);
        for (int i = t; i < size; i += 32) y[i] = put(get(x[i]) * r * (1 + get(weight[i])));
    }
}
KERNEL(rmsnorm, P(const bf16 *x, const bf16 *weight, bf16 *y, int stride, int size), P(x, weight, y, stride, size))

// FP8 (E4M3), rounded to nearest, ties to even, as PyTorch converts it.
FN unsigned char float8(float x) {
    unsigned u = bits(x), sign = u & 0x80000000u;
    u ^= sign;
    u = u < 121u << 23 ? bits(number(u) + number(141u << 23)) - (141u << 23) : (u + (u >> 20 & 1) + 0x407ffffu) >> 20;
    return (unsigned char)(u | sign >> 24);
}

// Queries, keys or values as FP8. Every `each` heads share a scale. In x, heads are `head_stride` elements apart and tokens
// `token_stride`. y is [tokens, heads, size].
FN void to_float8_block(int b, const bf16 *x, const float *scale, unsigned char *y, int heads, int each, int head_stride, int token_stride, int size) {
    int token = b / heads, h = b % heads;
    x += (address)token * token_stride + (address)h * head_stride, y += (address)b * size;
    EACH for (int i = t; i < size; i += 32) {
        float v = get(x[i]) / scale[h / each];
        y[i] = float8(v > 448 ? 448 : v < -448 ? -448 : v);
    }
}
KERNEL(to_float8, P(const bf16 *x, const float *scale, unsigned char *y, int heads, int each, int head_stride, int token_stride, int size),
       P(x, scale, y, heads, each, head_stride, token_stride, size))

// Convolution over the last TAPS tokens and SiLU, then the L2 norm of queries and keys: one block per head of each token.
// The last `tokens` blocks compute each token's decay and beta.
FN void conv_norm_block(int b, const bf16 *qkv, const bf16 *taps, const address *conv, const int *starts, const int *stream,
                        const bf16 *a, const bf16 *beta, const bf16 *a_log, const bf16 *dt_bias, bf16 *out, float *gate,
                        int tokens, int held, int kheads, int vheads) {
    int heads = 2 * kheads + vheads, width = heads * HEAD;
    if (b >= tokens * heads) {
        int at = (b - tokens * heads) * vheads;
        EACH for (int h = t; h < vheads; h += 32) {
            float x = get(a[at + h]) + get(dt_bias[h]), plus = x > 20 ? x : log1pf(expf(x));
            gate[2 * (at + h)] = expf(-expf(get(a_log[h])) * plus);
            gate[2 * (at + h) + 1] = rounded(sigmoid(get(beta[at + h])));
        }
        return;
    }
    int token = b / heads, h = b % heads, n = stream[token], first = starts[n];
    const bf16 *old = (const bf16 *)conv[n];
    float x[THREADS][ROWS], sum[THREADS][1];
    EACH {
        sum[me][0] = 0;
        for (int r = 0; r < ROWS; r++) {
            int c = h * HEAD + t * ROWS + r;
            float mix = 0;
            for (int j = 0; j < TAPS; j++) {
                int from = token - TAPS + 1 + j;
                mix += get(taps[c * TAPS + j]) * get(from >= first ? qkv[(address)from * width + c] : old[c * held + held + from - first]);
            }
            mix = rounded(mix);
            x[me][r] = rounded(mix * sigmoid(mix));
            sum[me][0] += x[me][r] * x[me][r];
        }
    }
    if (h < 2 * kheads) sum_over_threads(sum);
    EACH {
        float scale = h < 2 * kheads ? inverse_root(sum[me][0] + EPS) : 1;
        for (int r = 0; r < ROWS; r++) out[(address)token * width + h * HEAD + t * ROWS + r] = put(x[me][r] * scale);
    }
}
KERNEL(conv_norm, P(const bf16 *qkv, const bf16 *taps, const address *conv, const int *starts, const int *stream, const bf16 *a,
                 const bf16 *beta, const bf16 *a_log, const bf16 *dt_bias, bf16 *out, float *gate, int tokens, int held, int kheads, int vheads),
       P(qkv, taps, conv, starts, stream, a, beta, a_log, dt_bias, out, gate, tokens, held, kheads, vheads))

// The gated delta rule. A head's state S is HEAD x HEAD and its columns are never combined, so each block keeps COLUMNS of
// them in registers. For each token:
//   1. S = decay * S
//   2. KS = k @ S
//   3. S = S + k^T @ (beta * (v - KS))
//   4. out = q @ S
// Step 4 equals q @ S after step 1, plus (q @ k) * beta * (v - KS). So every sum over the threads can happen at once.
FN void recurrence_block(int b, const bf16 *qkv, const float *gate, const address *state, const int *starts, bf16 *out,
                    int kheads, int vheads) {
    const int parts = HEAD / COLUMNS;
    int n = b / (vheads * parts), h = b / parts % vheads, left = b % parts * COLUMNS, width = (2 * kheads + vheads) * HEAD;
    int kh = h * kheads / vheads;
    float *held = (float *)state[n] + (address)h * HEAD * HEAD + left;
    float s[THREADS][ROWS][COLUMNS], k[THREADS][ROWS], sum[THREADS][2 * COLUMNS + 1];
    EACH for (int r = 0; r < ROWS; r++) for (int c = 0; c < COLUMNS; c++) s[me][r][c] = held[(t * ROWS + r) * HEAD + c];
    for (int token = starts[n]; token < starts[n + 1]; token++) {
        const bf16 *at = qkv + (address)token * width, *value = at + (2 * kheads + h) * HEAD + left;
        float decay = gate[2 * (token * vheads + h)], beta = gate[2 * (token * vheads + h) + 1];
        EACH {
            for (int c = 0; c <= 2 * COLUMNS; c++) sum[me][c] = 0;
            for (int r = 0; r < ROWS; r++) {
                float q = get(at[kh * HEAD + t * ROWS + r]);
                k[me][r] = get(at[(kheads + kh) * HEAD + t * ROWS + r]);
                for (int c = 0; c < COLUMNS; c++) {
                    s[me][r][c] *= decay;
                    sum[me][c] += k[me][r] * s[me][r][c];
                    sum[me][COLUMNS + c] += q * s[me][r][c];
                }
                sum[me][2 * COLUMNS] += q * k[me][r];
            }
        }
        sum_over_threads(sum);
        EACH for (int c = 0; c < COLUMNS; c++) {
            float change = beta * (get(value[c]) - sum[me][c]);
            for (int r = 0; r < ROWS; r++) s[me][r][c] += k[me][r] * change;
            if (t == c) out[((address)token * vheads + h) * HEAD + left + c] = put((sum[me][COLUMNS + c] + sum[me][2 * COLUMNS] * change) * SCALE);
        }
    }
    EACH for (int r = 0; r < ROWS; r++) for (int c = 0; c < COLUMNS; c++) held[(t * ROWS + r) * HEAD + c] = s[me][r][c];
}
KERNEL(recurrence, P(const bf16 *qkv, const float *gate, const address *state, const int *starts, bf16 *out, int kheads, int vheads),
       P(qkv, gate, state, starts, out, kheads, vheads))

// RMSNorm of each head's output, times SiLU(z): one block per head of each token. The last blocks, one per head of each
// stream, save the last tokens as the convolution's next state.
FN void norm_gate_block(int b, const bf16 *x, const bf16 *z, const bf16 *weight, const bf16 *qkv, const address *conv,
                    const int *starts, bf16 *y, int tokens, int held, int kheads, int vheads) {
    if (b >= tokens * vheads) {
        int heads = 2 * kheads + vheads, n = (b - tokens * vheads) / heads, h = (b - tokens * vheads) % heads;
        int first = starts[n], count = starts[n + 1] - first;
        EACH for (int r = 0; r < ROWS; r++) {
            int c = h * HEAD + t * ROWS + r;
            bf16 *keep = (bf16 *)conv[n] + c * held;
            for (int s = 0; s < held; s++)  // in increasing order, so every element is read before it is overwritten
                keep[s] = s + count < held ? keep[s + count] : qkv[(address)(first + s + count - held) * heads * HEAD + c];
        }
        return;
    }
    float sum[THREADS][1];
    x += (address)b * HEAD, z += (address)b * HEAD, y += (address)b * HEAD;
    EACH {
        sum[me][0] = 0;
        for (int i = t; i < HEAD; i += 32) sum[me][0] += get(x[i]) * get(x[i]);
    }
    sum_over_threads(sum);
    EACH {
        float r = inverse_root(sum[me][0] / HEAD + EPS);
        for (int i = t; i < HEAD; i += 32) {
            float gate = get(z[i]);
            y[i] = put(rounded(get(weight[i]) * rounded(get(x[i]) * r)) * (gate * sigmoid(gate)));
        }
    }
}
KERNEL(norm_gate, P(const bf16 *x, const bf16 *z, const bf16 *weight, const bf16 *qkv, const address *conv, const int *starts, bf16 *y,
                int tokens, int held, int kheads, int vheads),
       P(x, z, weight, qkv, conv, starts, y, tokens, held, kheads, vheads))
