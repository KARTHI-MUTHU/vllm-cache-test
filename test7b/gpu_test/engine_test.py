"""Does a real serving engine (vLLM) behave as the simulator and Proposition 2 say?

The engine's own prefix cache is read, not modelled. Each trial fills the cache with two hospitals' requests about
PUBLIC text (MTS-Dialog, not patient records), sends one last request about one record of hospital A, drops the note
from the index, and then keeps serving. After every engine step the script looks up, in the engine's own block table,
every block whose key covers tokens of that record.

  serial   one request at a time, 1 generated token. Compared request by request with src/stack.py's Cache
  busy     8 requests at a time, 32 generated tokens
  long     as busy, but the last request about the record is still running when the note is dropped
  reset    what vLLM's own cache reset does while requests run, when idle and when forced, and whether the stored numbers in GPU
           memory are overwritten or only made unreachable

Nothing is assumed about the outcome: every row is a count read from the engine.
Usage: python engine_test.py --blocks 1499 --trials 10 --out results [--minutes 25]"""
import argparse, csv, json, os, platform, sys, time, traceback
os.environ.update(VLLM_ENABLE_V1_MULTIPROCESSING="0", VLLM_NO_USAGE_STATS="1", DO_NOT_TRACK="1", PYTHONHASHSEED="0")
os.environ.setdefault("VLLM_LOGGING_LEVEL", "ERROR")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "src")]
import numpy as np
BLOCK, SYS_TOKENS, RATE, SEED0, VISIT = 16, 512, 40, 30_000, 10**7
SYSTEM = ("You are a clinical documentation assistant supplied by a software vendor to several hospitals. Read the retrieved "
          "notes and the conversation, then write a short and accurate section note. Use only facts that appear in the text. "
          "Do not guess doses, dates or names. If something is missing, say that it is missing. ")

class Engine:
    """Thin reading layer over an in-process vLLM engine."""
    def __init__(self, llm):
        self.llm, self.e = llm, llm.llm_engine
        self.core = self.e.engine_core.engine_core; self.sched = self.core.scheduler
        self.pool = self.sched.kv_cache_manager.block_pool; self.N = self.pool.num_gpu_blocks
        self.stored = 0; self.n = 0; self.live = {}; self.done = {}
        self.attach()
        from vllm.v1.core.kv_cache_utils import make_block_hash_with_group_id
        self.key = lambda h: make_block_hash_with_group_id(h, 0)
    def attach(self):
        """Count insertions into the engine's block table; every other call goes to the engine's own object."""
        real = self.pool.cached_block_hash_to_block; outer = self
        if hasattr(type(real), "counts"): return
        class Table:
            counts = True
            def insert(s, k, b): outer.stored += 1; return real.insert(k, b)
            def __getattr__(s, a): return getattr(real, a)
            def __len__(s): return len(real)
        self.pool.cached_block_hash_to_block = Table()
    def reset(self, force=False):
        ok = bool(self.llm.reset_prefix_cache(reset_running_requests=True) if force else self.llm.reset_prefix_cache()); self.attach(); return ok   # some versions replace the table on reset
    def add(self, tokens, gen):
        from vllm import SamplingParams
        i = f"r{self.n}"; self.n += 1; before = set(self.sched.requests)
        self.e.add_request(i, {"prompt_token_ids": list(tokens)}, SamplingParams(max_tokens=gen, temperature=0, ignore_eos=True, detokenize=False))
        new = [r for r in self.sched.requests if r not in before]; assert len(new) == 1, new
        self.live[i] = dict(req=self.sched.requests[new[0]], n=len(tokens), cached=None)
        return i
    def step(self):
        fin = []
        for o in self.e.step():
            r = self.live[o.request_id]
            if r["cached"] is None and o.num_cached_tokens is not None: r["cached"] = o.num_cached_tokens
            if o.finished: self.done[o.request_id] = self.live.pop(o.request_id); fin.append(o.request_id)
        return fin
    def drain(self):
        while self.e.has_unfinished_requests() or self.live: self.step()
        for _ in range(4): self.e.step()                  # let an asynchronous scheduler release the last blocks
    def block(self, h):
        assert hasattr(type(self.pool.cached_block_hash_to_block), "counts"), "the counter was lost"
        return self.pool.cached_block_hash_to_block.get_one_block(self.key(h))
    def present(self, hs): return sum(self.block(h) is not None for h in hs)
    def metric(self):
        """(queried tokens, cached tokens) from the engine's public counters."""
        v = {m.name: m.value for m in self.llm.get_metrics() if m.name in ("vllm:prefix_cache_queries", "vllm:prefix_cache_hits")}
        return v.get("vllm:prefix_cache_queries", float("nan")), v.get("vllm:prefix_cache_hits", float("nan"))
    def busy_blocks(self): return self.N - 1 - self.pool.get_num_free_blocks()
    def raw(self):
        ex = self.core.model_executor
        ts = ex.kv_tensors if hasattr(ex, "kv_tensors") else ex.driver_worker.worker.model_runner.kv_caches   # first: stand-in
        return [x for t in ts for x in (t if isinstance(t, (list, tuple)) else [t])]
    def tensors(self):
        """The GPU tensors that hold the cached numbers, with the axis that indexes blocks."""
        flat = self.raw(); bad = [tuple(t.shape) for t in flat if self.N not in t.shape]
        if bad: raise RuntimeError(f"no axis of length {self.N} in cache tensors {bad[:3]}")
        return [(t, [i for i, d in enumerate(t.shape) if d == self.N][0]) for t in flat]
    def content(self, ids, layers=2):
        """Stored numbers of the given blocks, first and last layer, as raw 16-bit words, one row per block."""
        import torch
        ts = self.tensors(); ts = ts if len(ts) <= layers else [ts[0], ts[-1]]; out = []
        for t, ax in ts:
            x = t.index_select(ax, torch.tensor(ids, device=t.device)).movedim(ax, 0).reshape(len(ids), -1)
            out.append(x.contiguous().view(torch.int16).cpu())
        return torch.cat(out, 1)

class Text:
    def __init__(self, tok):
        import corpus
        from sklearn.feature_extraction.text import TfidfVectorizer
        d = corpus.load(); enc = lambda s: tok(s, add_special_tokens=False)["input_ids"]
        self.notes, self.dial = [enc("\n" + x) for x in d.section_text], [enc("\n" + x) for x in d.dialogue]
        v = TfidfVectorizer(sublinear_tf=True, stop_words="english").fit(list(d.section_text) + list(d.dialogue))
        self.sim = np.asarray((v.transform(d.dialogue) @ v.transform(d.section_text).T).todense(), dtype=np.float64)
        s = enc(SYSTEM); self.system = (s * (SYS_TOKENS // len(s) + 1))[:SYS_TOKENS]; self.enc = enc
    def head(self, tenant, enc_id):
        h = self.enc(f"\nHospital {'AB'[tenant]} encounter {enc_id:08d}."); assert len(h) <= 24, len(h); return (h + [h[-1]] * 24)[:24]
    def prompt(self, tenant, q, enc_id, top, subj):
        """Token ids, and the index of the first block that covers a token of record `subj` (None if absent)."""
        ids, first = list(self.system), None
        for k, part in [(int(d), self.notes[d]) for d in top] + [(-1, self.head(tenant, enc_id)), (int(q), self.dial[q])]:
            if k == subj and first is None and part: first = len(ids) // BLOCK
            ids += part
        return ids, first

def chain(ids):
    """The simulator's block keys for a prompt: full blocks only, each chained to the one before."""
    h, out = 0, []
    for i in range(0, len(ids) - BLOCK + 1, BLOCK): h = hash((h, tuple(ids[i:i + BLOCK]))); out.append(h)
    return out

class Trial:
    def __init__(self, E, T, seed, width, gen):
        from stack import Stack, Policy, Cache, owners, arrivals, A, B
        self.E, self.T, self.width, self.gen, self.A, self.seed = E, T, width, gen, A, seed
        ss = np.random.SeedSequence(SEED0 + seed).spawn(4); r = [np.random.default_rng(s) for s in ss]
        o = owners(len(T.notes), r[0]); pa, pb = np.where(o == A)[0], np.where(o == B)[0]; self.subj = int(r[3].choice(pa))
        ev = [(t, A, q, e) for t, q, e in arrivals(RATE, 0, 400, pa, r[1])] + [(t, B, q, e) for t, q, e in arrivals(RATE, 0, 400, pb, r[2])]
        self.ev = iter(sorted(ev)); self.s = Stack((T.notes, T.dial, T.sim), o, Policy()); self.sim = Cache(E.N - 1)
        self.t, self.dropped, self.marked, self.after = 0.0, False, [], False
        E.drain(); assert E.reset(); E.done.clear()
    def send(self, x, q, e, gen=None):
        top = self.s.retrieve(x, q, self.t); ids, first = self.T.prompt(x, q, e, top, self.subj)
        assert not (self.dropped and first is not None), "the note was used after it was dropped"
        i = self.E.add(ids, gen or self.gen); keys = chain(ids)
        hit, _ = self.sim.serve(keys, x); r = self.E.live[i]; r["sim"] = min(hit, (len(ids) - 1) // BLOCK); r["ids"] = ids; r["mine"] = x == self.A and self.after
        if first is not None: self.marked.append((i, r, first, keys[first:]))
        self.last = i; return i
    def marker(self, k, tag):
        """A short prompt of A with unique text and no patient data, sent straight after the vendor prompt."""
        ids = list(self.T.system) + self.T.enc(f"\nMarker {tag} number {k:04d} of trial {self.seed:06d}. This text concerns no patient and is sent only to test the cache of this service. "
              + " ".join(str((7919 * (k + 1) * (j + 3) + self.seed) % 99991) for j in range(8)))
        return ids + ids[-1:] if len(ids) % BLOCK == 0 else ids          # the engine never reports the very last token as cached
    def send_marker(self, k):
        ids = self.marker(k, "A"); self.sim.serve(chain(ids), self.A); return self.E.add(ids, 1), len(ids) // BLOCK
    def next(self):
        while True:
            t, x, q, e = next(self.ev)
            if not (self.dropped and x == self.A and q == self.subj): break
        self.t = t; return self.send(x, q, e)
    def fill(self):
        while len(self.E.live) < self.width: self.next()
    def warm(self, blocks):
        s0 = self.E.stored
        while self.E.stored - s0 < blocks: self.fill(); self.E.step()
    def visit(self, gen=None):
        i = self.send(self.A, self.subj, VISIT, gen); self.dropped = True; self.s.deleted[self.subj] = True; self.s.u[:, self.subj] = 0
        return i
    def derived(self):
        """Engine keys of every block that covers, or follows, a token of the record, generated text included."""
        out = {}
        for _, r, first, _ in self.marked:
            hs = list(r["req"].block_hashes)
            if len(hs) < r["n"] // BLOCK: raise RuntimeError(f"the engine gives {len(hs)} block keys for a prompt of {r['n']} tokens; {r['n'] // BLOCK} were expected")      # never count an unreadable prompt as clear
            out.update({h: 1 for h in hs[first:]})
        return list(out)
    def using(self):
        """Is any request that carries the record still held by the scheduler?"""
        held = {id(q) for q in self.E.sched.requests.values()}
        return any(i in self.E.live or id(r["req"]) in held for i, r, *_ in self.marked)

def clearing(E, T, seed, mode, curve):
    width, gen = (1, 1) if mode == "serial" else (8, 32)
    tr = Trial(E, T, seed, width, gen); N = E.N - 1; tr.warm(2 * N)
    if mode == "serial": E.drain()
    v = tr.visit(1200 if mode == "long" else None)
    w0 = E.stored; note_dropped = E.stored; step = max(1, N // 40); r = {}
    if mode == "serial": E.drain()
    early = None; drop_metric = E.metric()
    while tr.using():                                     # the last request that uses the note must finish first
        E.step()
        if tr.using(): tr.fill()
        if early is None and E.stored - note_dropped >= N: early = E.present(tr.derived())
    tr.after = True; t0 = E.stored; m0 = E.metric(); D = tr.derived(); D0 = E.present(D); simw = tr.sim.written
    simD = {k for *_, ks in tr.marked for k in ks}; sim0 = sum(k in tr.sim.d for k in simD); simT = 0 if not sim0 else None
    clear, at_n, met_n, met_clear, nxt, left = (0 if D0 == 0 else None), None, None, 0.0, 0, D0; seen_max = D0
    if early is None and E.stored - note_dropped >= N: early = D0
    # marker rule: M unique prompts are planted once no request uses the note any more; each is sent again once. The first
    # that comes back with a block missing closes the request. No capacity, counter or tag is used to decide.
    M, sent = 20, 0; plant = [tr.send_marker(k)[0] for k in range(M)]
    while any(i in E.live for i in plant): E.step()
    pending, m_close, m_left, m_before = {}, None, None, None
    own_n, own_left, own_w, counted = 0, None, None, set()              # A's own count: full prompt blocks of its later requests not reported as cached
    while True:
        w = E.stored - t0; left = E.present(D); m = E.metric(); mb = ((m[0] - m0[0]) - (m[1] - m0[1])) / BLOCK
        if left == 0 and clear is None: clear, met_clear = w, mb
        if left > 0: clear = None                         # a block that came back would show here
        if early is None and E.stored - note_dropped >= N: early = left
        if at_n is None and w >= N: at_n = left
        if met_n is None and mb >= N: met_n = (left, w)
        if simT is None and not any(k in tr.sim.d for k in simD): simT = tr.sim.written - simw
        if w >= nxt: curve.writerow([E.N, mode, seed, w, round(mb, 2), left, D0]); nxt = w + step
        for i, d in list(E.done.items()):
            if d.get("mine") and i not in counted: counted.add(i); own_n += d["n"] // BLOCK - (d["cached"] or 0) // BLOCK
        if own_w is None and own_n >= N: own_left, own_w = left, w
        if w >= 1.5 * N and met_n is not None and simT is not None and own_w is not None: break
        if m_close is None and sent < M and w >= (0.3 + sent / M) * N:                # one probe every 5% of the capacity, from 30% on
            i, full = tr.send_marker(sent); pending[i] = (full, left, w); sent += 1
        if mode == "serial":
            if not pending: tr.next()
            E.drain()
        else: tr.fill(); E.step()
        for i in [i for i in pending if i in E.done]:
            full, at_send, w_send = pending.pop(i)
            if m_close is None and E.done[i]["cached"] // BLOCK < full: m_close, m_left, m_before = w_send, E.present(D), at_send
    E.drain()
    reqs = [(r["cached"], r["sim"], r["n"]) for r in E.done.values() if r["cached"] is not None and "sim" in r]
    hits = [(c // BLOCK, s) for c, s, _ in reqs]
    return dict(blocks=E.N, mode=mode, seed=seed, usable=N, derived_keys=len(D), residue_start=D0, clear_blocks=clear, clear_counter_blocks=round(met_clear, 2),
        residue_when_count_reaches_N=at_n, residue_when_counter_reaches_N=met_n[0], true_count_when_counter_reaches_N=met_n[1],
        marker_close_blocks=m_close, marker_residue_at_close=m_left, marker_residue_when_sent=m_before, marker_probes=sent,
        own_count_residue=own_left, true_count_when_own_count_reaches_N=own_w,
        count_since_drop_when_last_use_ends=t0 - note_dropped, residue_when_count_from_drop_reaches_N=early,
        sim_residue_start=sim0, sim_clear_blocks=simT, requests=len(reqs), requests_same_hit_as_sim=sum(a == b for a, b in hits),
        engine_hit_blocks=sum(a for a, _ in hits), sim_hit_blocks=sum(b for _, b in hits), prompt_tokens=sum(n for *_, n in reqs),
        preemptions=sum(int(getattr(d["req"], "num_preemptions", 0)) for d in E.done.values()))

def reset(E, T, seed, curve):
    tr = Trial(E, T, seed, 8, 32); N = E.N - 1; sysb = SYS_TOKENS // BLOCK; tr.warm(N); v = tr.visit(); E.drain()
    D = tr.derived(); out = dict(blocks=E.N, seed=seed, derived_present=E.present(D))
    ids = E.done[v]["ids"]; x = E.add(ids, 1); E.drain(); out["replay_cached_blocks_beyond_system"] = E.done[x]["cached"] // BLOCK - sysb
    tr.fill(); E.step(); E.step(); out["running_at_first_reset"] = len(E.live); out["derived_before_reset_while_running"] = E.present(D)
    out["reset_while_running_ok"] = E.reset(); out["derived_after_reset_while_running"] = E.present(D)
    E.drain(); hold = {E.block(h).block_id for h in D if E.block(h) is not None}; ids_ = sorted(hold); out["blocks_watched"] = len(ids_)
    before = None
    try: before = E.content(ids_)
    except Exception as x_: out["content_error"] = repr(x_)[:300]; traceback.print_exc()
    out["reset_when_idle_ok"] = E.reset(); out["derived_after_reset_when_idle"] = E.present(D)
    if before is not None:
        def same(): return (E.content(ids_) == before).float().mean(1).numpy()
        out["nonzero_words_before"] = float((before != 0).float().mean()); s = same()
        out["blocks_unchanged_in_memory_after_reset"] = int((s == 1).sum()); w0 = E.stored; nxt = 0; gone = None
        while E.stored - w0 < 2 * N:
            tr.fill(); E.step(); w = E.stored - w0
            if w >= nxt:
                s = same(); a, b = int((s == 1).sum()), int((s > .05).sum()); nxt = w + max(1, N // 20)
                curve.writerow([E.N, seed, w, a, b, len(ids_)])
                if a == 0 and gone is None: gone = w
        out["blocks_added_until_none_unchanged"] = gone
    E.drain(); x = E.add(ids, 1); E.drain(); out["replay_after_reset_cached_blocks_beyond_system"] = E.done[x]["cached"] // BLOCK - sysb
    # forced reset while a request that uses the note is running: the engine preempts it and later computes its prompt again
    x = E.add(ids, 64); q = E.live[x]["req"]
    for _ in range(500):
        if E.present(D): break
        E.step()
    else: raise RuntimeError("the prompt of the record was not cached again within 500 steps")
    for _ in range(3): E.step()
    out["forced_before"] = E.present(list(q.block_hashes)); out["forced_reset_ok"] = E.reset(True); out["forced_after"] = E.present(list(q.block_hashes))
    for k in range(1, 9):
        E.step(); n = E.present(list(q.block_hashes))
        if n: out["forced_back_after_steps"] = k; break
    out["forced_back_blocks"] = E.present(D); E.drain(); return out

def save(path, rows):
    if not rows: return
    cols = list({k: 1 for r in rows for k in r})
    with open(path, "w", newline="") as f: w = csv.DictWriter(f, cols); w.writeheader(); w.writerows(rows)

def main(a, llm=None, tok=None):
    import torch, vllm
    os.makedirs(a.out, exist_ok=True); start = time.time()
    if llm is None:
        from vllm import LLM
        old = torch.cuda.get_device_capability()[0] < 8
        llm = LLM(a.model, dtype="half" if old else "auto", max_model_len=8192, num_gpu_blocks_override=a.blocks, block_size=BLOCK, enable_prefix_caching=True,      # 0.36.0 takes 64 tokens if not told
                  gpu_memory_utilization=float(os.environ.get("GPU_MEMORY", "0.8")), enforce_eager=True, async_scheduling=bool(a.run_async), disable_log_stats=False, max_num_seqs=16, seed=0)
        tok = llm.get_tokenizer()
    E, T = Engine(llm), Text(tok); assert E.N == a.blocks, (E.N, a.blocks)
    size = llm.llm_engine.vllm_config.cache_config.block_size; assert size == BLOCK, f"the engine uses blocks of {size} tokens, the test needs {BLOCK}"
    info = dict(vllm=vllm.__version__, torch=torch.__version__, python=platform.python_version(), model=a.model, blocks=a.blocks, block_tokens=size, trials=a.trials,
        gpu=torch.cuda.get_device_name() if torch.cuda.is_available() else "none", cuda=torch.version.cuda, numpy=np.__version__,
        async_scheduling=str(getattr(llm.llm_engine.vllm_config.scheduler_config, "async_scheduling", None)), notes=len(T.notes),
        model_commit=str(getattr(llm.llm_engine.vllm_config.model_config.hf_config, "_commit_hash", None)), seeds=f"{SEED0}+0..{a.trials - 1}", errors=[])
    try: info["kv_tensor_shapes"] = sorted({str(tuple(t.shape)) + str(t.dtype) for t in E.raw()})
    except Exception as x: info["kv_tensor_shapes"] = repr(x)[:300]
    R, S = [], []; tag = a.blocks
    with open(f"{a.out}/curve_{tag}.csv", "w", newline="") as f1, open(f"{a.out}/memory_{tag}.csv", "w", newline="") as f2:
        c1, c2 = csv.writer(f1), csv.writer(f2)
        c1.writerow(["blocks", "mode", "seed", "count", "counter_blocks", "residue", "residue_start"])
        c2.writerow(["blocks", "seed", "count", "unchanged", "partly_unchanged", "watched"])
        for seed in range(a.trials):
            for mode in a.modes.split(","):
                if time.time() - start > 60 * a.minutes: info["stopped_early_at"] = [seed, mode]; break
                t = time.time()
                try:
                    row = reset(E, T, seed, c2) if mode == "reset" else clearing(E, T, seed, mode, c1)
                    row["seconds"] = round(time.time() - t, 1); (S if mode == "reset" else R).append(row); print(json.dumps(row), flush=True)
                except Exception as x:
                    info["errors"].append([seed, mode, repr(x)[:500]]); traceback.print_exc()
                    if len(info["errors"]) >= 3: raise
                save(f"{a.out}/clearing_{tag}.csv", R); save(f"{a.out}/reset_{tag}.csv", S); f1.flush(); f2.flush()
                info["seconds"] = round(time.time() - start); json.dump(info, open(f"{a.out}/info_{tag}.json", "w"), indent=1)
            if "stopped_early_at" in info: break
    json.dump(info, open(f"{a.out}/info_{tag}.json", "w"), indent=1); print("finished", json.dumps(info)); return R, S

def args(v=None):
    p = argparse.ArgumentParser(); p.add_argument("--blocks", type=int, default=1499); p.add_argument("--trials", type=int, default=10)
    p.add_argument("--minutes", type=float, default=25); p.add_argument("--out", default="results"); p.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    p.add_argument("--run-async", type=int, default=0, help="1: the engine's asynchronous scheduling, its default where supported"); p.add_argument("--modes", default="serial,busy,long,reset"); return p.parse_args(v)

if __name__ == "__main__": main(args())
