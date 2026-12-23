"""Trace first-use stalls without changing the pilot's token selection or model."""
import cProfile
import json
import pstats
from collections import Counter
from time import perf_counter
import omit_pilot as pilot
from omit_pilot import torch, Engine, Scorer, MemorySession, questions
from streamvl.memory import LanguageState
from triton.runtime.autotuner import Autotuner

# Only instrument this diagnostic process. Reverting additions to Triton's
# in-process config cache does not modify compiled binaries or persistent data.
events = Counter()
changes = {}
rows = []
active = None
original_bench = getattr(Autotuner, "_bench", None)
original_extend = LanguageState.extend
original_append = MemorySession._append
original_choose = pilot.by_cosine


def elapsed(t):
    return (perf_counter()-t)*1000


def bench(self, *args, **kwargs):
    if active is None:
        return original_bench(self, *args, **kwargs)
    if id(self) not in changes:
        changes[id(self)] = (self, set(self.cache))
    name = getattr(getattr(self, "base_fn", None), "__name__", "unknown")
    t = perf_counter()
    try:
        return original_bench(self, *args, **kwargs)
    finally:
        events[name] += elapsed(t)


def choose(threshold):
    fn = original_choose(threshold)
    def apply(*args):
        global selection
        t = perf_counter()
        result = fn(*args)
        selection += elapsed(t)
        return result
    return apply


def extend(self, embeds, positions, advance):
    if active is None:
        return original_extend(self, embeds, positions, advance)
    t = pilot.barrier()
    active.update(tokens=embeds.shape[1], prefix=self.length, pack=1000*(t-active.pop("begin")))
    result = original_extend(self, embeds, positions, advance)
    active["lm"] = 1000*(pilot.barrier()-t)
    return result


def append(self, *args, **kwargs):
    global active, selection
    events.clear()
    active = dict(begin=perf_counter(), cosine_host=selection)
    selection = 0
    original_append(self, *args, **kwargs)
    active["bench"] = dict(events)
    rows.append(active)
    active = None


def profile_summary(prof):
    stats = pstats.Stats(prof).stats
    def brief(key):
        path, line, name = key
        return f"{path.split('/')[-1]}:{line}:{name}"[:120]
    # Self time is non-overlapping. Compile totals may nest inside tuning.
    top = sorted(stats, key=lambda k:stats[k][2], reverse=True)[:8]
    return dict(top_ms={brief(k):round(stats[k][2]*1000,2) for k in top},
                compile_ms={brief(k):round(v[3]*1000,2) for k,v in stats.items()
                            if "triton" in k[0] and k[2] in ("compile","_do_compile","_compile_kernel")})


@torch.inference_mode()
def main():
    global selection
    print("DEVICE", torch.cuda.get_device_name(), flush=True)
    engine = Engine()
    scorer = Scorer(engine)
    items = questions("sb101") + questions("ovo")
    def sample(video):
        return sorted((q for q in items if q["video"] == video and
                       q["time"] <= (119 if video in pilot.OVO else 115)), key=lambda q:q["time"])
    for mode in ("fresh","omit","reuse","random"):
        pilot.run(engine, scorer, sample("101")[:1], mode)
        print("WARM", mode, flush=True)
    if original_bench:
        Autotuner._bench = bench
    LanguageState.extend = extend
    MemorySession._append = append
    pilot.by_cosine = choose
    for i,video in enumerate(("101","102","103","122",*pilot.OVO)):
        qs = sample(video)
        first, other = ("omit","random") if i%2==0 else ("random","omit")
        reference = {}
        schedules = []
        reset = []
        def trial(label, mode):
            global selection
            selection = 0
            rows.clear()
            changes.clear()
            prof = cProfile.Profile() if i in (1, 4) and label in ("first", "same") else None
            if prof:
                prof.enable()
            r = pilot.run(engine, scorer, qs, mode)
            if prof:
                prof.disable()
            original = reference.setdefault(mode,r["answers"])
            same_logits = original == r["answers"]
            same_scores = [x["score"] for x in original] == [x["score"] for x in r["answers"]]
            if mode != "fresh":
                schedules.append([(x["tokens"],x["prefix"]) for x in rows])
                assert schedules[-1] == schedules[0]
            if label == "first":
                for obj, old in changes.values():
                    for key in set(obj.cache)-old:
                        reset.append((obj,key))
            detail = dict(same_logits=same_logits, same_scores=same_scores, i=i, label=label, mode=mode, wall=r["seconds"], prefill=r["prefill"],
                          visual=r["visual"], count=len(rows), profile=profile_summary(prof) if prof else None)
            for j in range(0,len(rows),6):
                print("CHUNKS", json.dumps([i,label,j,rows[j:j+6]]), flush=True)
            print("TRACE", json.dumps(detail), flush=True)
            print("DONE", i, label, mode, round(r["prefill"],3),
                  round(sum(sum(x["bench"].values()) for x in rows)/1000,3), flush=True)

        trial("dense", "fresh")
        trial("first", first)
        trial("same", first)
        trial("other", other)
        if reset and i in (0,2,3,5,7):
            for obj,key in reset:
                obj.cache.pop(key,None)
            print("EVICT",i,len(reset),[str(key)[:90] for obj,key in reset[:3]],flush=True)
            trial("evicted",first)
        # Reverse the warmed comparison order on alternate videos.
        for mode in (("fresh","omit") if i%2 else ("omit","fresh")):
            trial("warm_"+mode,mode)
    print("TRACE COMPLETE",flush=True)


if __name__ == "__main__":
    main()
