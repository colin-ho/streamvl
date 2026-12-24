"""Replay cached vision output through causal LM schedules at each question."""
from contextlib import nullcontext
import json
import random
from omit_pilot import (torch, Engine, Scorer, MemorySession, questions, path,
                        pairs, decode_grid, by_cosine, barrier, OVO)
from torch.nn.attention import sdpa_kernel, SDPBackend
from scripts.budget import batches, configs
from token_reuse import by_chance


def encode(engine, qs):
    enc = MemorySession(engine, fps=2, max_pairs=1)
    n = pairs(qs[-1]["time"],2)
    t = barrier()
    frames = decode_grid(path(qs[0]), 2*n, 2)
    td = barrier()
    features = [enc._encode_pair(frames[2*i:2*i+2])[0] for i in range(n)]
    te = barrier()
    assert all(len(x)==220 for x in features)
    return features, enc.grid, td-t, te-td


def trial(engine, scorer, qs, features, grid, config):
    name,omit,rule = config
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    start = barrier()
    s = MemorySession(engine, fps=2, max_pairs=1)
    s.grid, s.memory_start = grid, 0
    choose = by_cosine(.80)
    prev = None
    omitted = []
    random_drop = by_chance(omitted, 0, qs[0]["video"], .80) if name == "random" else None
    calls, answers, counts = [], [], []
    selection = append = 0.
    for q in qs:
        begin, stop = s.newest+1, pairs(q["time"],2)
        t = barrier()
        keep = []
        for i in range(begin,stop):
            x = features[i]
            if omit:
                skip = (choose(i,prev,x) if prev is not None else
                        torch.zeros(len(x),dtype=torch.bool,device=x.device))
                prev = torch.where(skip[:,None],prev,x) if prev is not None else x
                keep.append(~skip)
        # One GPU-to-host copy per question prefix, only using arrived frames.
        mask = torch.stack(keep).cpu() if keep else None
        new = mask.sum(1).tolist() if mask is not None else [220]*(stop-begin)
        if random_drop is not None and mask is not None:
            omitted.extend(220-n for n in new)
            for i in range(max(1,begin),stop):
                mask[i-begin] = ~random_drop(i,None,mask[i-begin])
            if mask.sum(1).tolist() != new:
                raise ValueError("random token budget mismatch")
        counts.extend(new)
        schedule = list(batches(begin,new,**rule))
        ready = barrier()
        selection += ready-t
        for ix in schedule:
            m = None if mask is None else mask[ix.start-begin:ix.stop-begin]
            length = s.state.length
            with sdpa_kernel(SDPBackend.FLASH_ATTENTION) if not length else nullcontext():
                s._append([s.stamp(i) for i in ix],features[ix.start:ix.stop],keep_visual=m)
            s.newest = ix.stop-1
            now = barrier()
            calls.append([len(ix),sum(counts[ix.start:ix.stop]),s.state.length-length,
                          round((now-ready)*1000,3)])
            append += now-ready
            ready = now
        assert s.newest+1 == stop
        prompt = (f"Question time: {q['time']:g} seconds. Latest video pair: "
                  f"{s.latest_stamp}. {q['question']}")
        got = scorer.ask(s,q,prompt)
        answers.append([q["id"],stop,s.state.length,s.state.next_position,
                        got["score"],[a.index(max(a)) for a in got["letter_logits"]]])
    elapsed = barrier()-start
    _,kv = s.state.tensors()
    return dict(name=name,select=selection,append=append,seconds=elapsed,
                peak=torch.cuda.max_memory_allocated(),kv=sum(x.nbytes for x in kv),
                counts=counts,calls=calls,answers=answers)


@torch.inference_mode()
def main():
    print("DEVICE",torch.cuda.get_device_name(),torch.__version__,flush=True)
    engine = Engine()
    scorer = Scorer(engine)
    items = questions("sb101")+questions("ovo")
    def sample(video):
        end = 119 if video in OVO else 115
        return sorted((q for q in items if q["video"]==video and q["time"]<=end),
                      key=lambda q:q["time"])
    order = list(configs())
    warm = sample("101")[:1]
    f,g,_,_ = encode(engine,warm)
    for cfg in order:
        trial(engine,scorer,warm,f,g,cfg)
        print("WARM",cfg[0],flush=True)
    del f
    rng = random.Random(42)
    for j,video in enumerate(("101","102","103","122",*OVO)):
        qs = sample(video)
        features,grid,decode,vision = encode(engine,qs)
        print("VIDEO",json.dumps([j,video,decode,vision]),flush=True)
        rng.shuffle(order)
        repeated = {"fresh4","fresh16","omit4","omit16","budget880","budget1760","budget3520"}
        refs = {}
        for rep,sequence in enumerate((order,[cfg for cfg in reversed(order) if cfg[0] in repeated])):
            for cfg in sequence:
                r = trial(engine,scorer,qs,features,grid,cfg)
                meta = (r["counts"],r["kv"],[a[:4] for a in r["answers"]])
                assert refs.setdefault(cfg[1],meta) == meta, (video,cfg[0],"prefix mismatch")
                print("TRIAL",json.dumps(dict(j=j,rep=rep,**r),separators=(",",":")),flush=True)
            print("PASS",j,rep,flush=True)
        assert [a[3] for a in refs[True][2]] == [a[3] for a in refs[False][2]]
        del features
    print("SWEEP COMPLETE",flush=True)


if __name__=="__main__":
    main()
