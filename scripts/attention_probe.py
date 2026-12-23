"""Isolate first-prefix full attention on synthetic data with real model dimensions."""
from contextlib import nullcontext
import json
from pathlib import Path
import sys
from time import perf_counter
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import torch
from torch.nn.attention import sdpa_kernel, SDPBackend
from transformers import AutoConfig
from streamvl.engine import MODEL, REVISION
from streamvl.attention import long_history_attention


def profile(fn):
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
        fn()
        torch.cuda.synchronize()
    return [e.key for e in prof.key_averages() if "attention" in e.key]


@torch.inference_mode()
def main():
    torch.manual_seed(0)
    cfg = AutoConfig.from_pretrained(MODEL, revision=REVISION, local_files_only=True).text_config
    heads, kv, dim = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
    module = SimpleNamespace(num_key_value_groups=heads//kv, is_causal=True, training=False, config=cfg)
    print("DEVICE", torch.cuda.get_device_name(), torch.__version__, heads,kv,dim, flush=True)
    def data(*dims):
        return torch.randn(*dims, device="cuda", dtype=torch.bfloat16)
    def test(n, history, forced):
        q = data(1,n,heads,dim).transpose(1,2)
        k,v = data(2,1,kv,4096,dim)[...,:n+history,:].unbind()
        def attention():
            return long_history_attention(module,q,k,v,None,scaling=dim**-.5)[0]
        def time_call():
            torch.cuda.synchronize()
            t = perf_counter()
            out = attention()
            torch.cuda.synchronize()
            return (perf_counter()-t)*1000,out
        scope = sdpa_kernel(SDPBackend.FLASH_ATTENTION) if forced else nullcontext()
        with scope:
            first,a = time_call()
            repeat,b = time_call()
            kernels = profile(attention)
        print("PROBE",json.dumps(dict(tokens=n,history=history,flash_only=forced,
              first=first,repeat=repeat,kernels=kernels,stable=torch.equal(a,b))),flush=True)

    for forced in (False,True):
        for n in (916,643,625,621,590,625):
            try:
                test(n,0,forced)
            except RuntimeError as exc:
                print("UNSUPPORTED",forced,str(exc)[:125],flush=True)
                break
    for n in (625,621,590):
        test(n,916,False)
    # Force Flash first on previously unseen sizes, then time automatic dispatch.
    for n in (627,641):
        for forced in (True,False):
            try:
                test(n,0,forced)
            except RuntimeError as exc:
                print("UNSUPPORTED",forced,str(exc)[:125],flush=True)
    print("PROBE COMPLETE",flush=True)


if __name__ == "__main__":
    main()
