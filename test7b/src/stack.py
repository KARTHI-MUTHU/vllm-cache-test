"""Two-tenant inference stack: shared retrieval index plus block-level prefix cache.

Cache rules follow the public vLLM prefix-caching design: a block is 16 tokens; its key is
hash(parent key, block tokens, extra keys); the salt enters the first block; only full blocks are
cached; eviction is LRU; a finished request frees its blocks in reverse order.
Simplifications: requests are served one at a time, generated tokens are not cached, and
partly filled blocks take no capacity.
"""
from collections import OrderedDict
from dataclasses import dataclass, replace
import numpy as np
A, B, LIB = 0, 1, 2
BLOCK, SYS_BLOCKS = 16, 32                 # 512-token vendor system prompt
CALLS, GAP = 3, 1 / 6                      # requests per encounter; mean gap 10 minutes

@dataclass(frozen=True)
class Policy:
    salt: tuple = (0, 0)                   # cache salt of tenant A, tenant B
    partition: bool = False                # split cache capacity in half per tenant
    content_filter: bool = False           # a tenant retrieves only its own and library notes
    own_chart: bool = False                # a request retrieves only the patient's own note and library notes
    usage_per_tenant: bool = False         # usage counters kept per tenant
    beta: float = 0.01                     # weight of usage in ranking
    gamma: float = 0.97                    # hourly decay of usage
    capacity: int = 20000                  # blocks
    k: int = 5
    passages_first: bool = True
    ttl: float = float('inf')              # hours a block may sit idle before it is dropped

class Cache:
    """LRU over cached blocks. value = (creating tenant, subjects whose tokens lie in or before it)."""
    def __init__(self, cap, ttl=float("inf")):
        self.cap, self.ttl, self.d, self.touch, self.on_evict = cap, ttl, OrderedDict(), {}, None; self.written = 0
    def expire(self, t):
        """Drop blocks idle for longer than ttl. LRU order means the oldest touch is at the head."""
        while self.d:
            h = next(iter(self.d))
            if t - self.touch[h] <= self.ttl: break
            v = self.d.pop(h); at = self.touch.pop(h) + self.ttl
            if self.on_evict: self.on_evict(h, v, at)
    def serve(self, keys, tenant, tags=None, t=0.0):
        if self.ttl < float("inf"): self.expire(t)
        d, hit = self.d, 0
        for h in keys:
            if h in d: hit += 1
            else: break
        origin = [d[h][0] for h in keys[:hit]]
        old = {h: d.pop(h) for h in keys if h in d}          # protect the request's own blocks
        self.written += len(keys) - len(old)                 # blocks added to the cache
        need = len(d) + len(keys) - self.cap
        for _ in range(max(0, min(need, len(d)))):
            h, v = d.popitem(last=False)
            self.touch.pop(h, None)
            if self.on_evict: self.on_evict(h, v, None)
        for i in range(len(keys) - 1, -1, -1):               # reverse order: tail evicted first
            h = keys[i]
            d[h] = old.get(h) or (tenant, tags[i] if tags else None); self.touch[h] = t
        return hit, origin

class Stack:
    def __init__(self, corpus, owner, pol):
        self.notes, self.dial, self.sim = corpus
        self.p, self.owner = pol, owner
        n = len(self.notes)
        self.u = np.zeros((2, n)); self.t = 0.0
        self.deleted = np.zeros(n, bool)
        cap = pol.capacity // 2 if pol.partition else pol.capacity
        c = Cache(cap, pol.ttl); self.caches = (c, Cache(cap, pol.ttl)) if pol.partition else (c, c)
        self.mask = [np.where((owner == LIB) | (owner == x), 0.0, -np.inf) for x in (A, B)]

    def retrieve(self, tenant, q, t):
        p = self.p
        if t > self.t: self.u *= p.gamma ** (t - self.t); self.t = t
        row = tenant if p.usage_per_tenant else 0
        s = self.sim[q] + p.beta * np.log1p(self.u[row])
        if p.content_filter: s = s + self.mask[tenant]
        if p.own_chart: s = np.where((self.owner == LIB) | (np.arange(len(s)) == q), s, -np.inf)
        if self.deleted.any(): s = np.where(self.deleted, -np.inf, s)
        top = np.argpartition(-s, p.k)[:p.k]
        top = top[np.lexsort((top, -s[top]))]
        self.u[row, top] += 1.0
        return top

    def prompt_keys(self, tenant, q, enc, top, subject=None):
        """Chained block keys. tags[i]: 0 none, 1 state downstream of the subject's tokens, 2 holds them."""
        parts = [(("n", d), self.notes[d]) for d in top]
        head = [-(1 + tenant + 2 * (BLOCK * enc + j)) for j in range(BLOCK)]   # unique encounter header
        rec = [(("q", q), head + self.dial[q])]
        parts = parts + rec if self.p.passages_first else rec + parts
        toks, mark = [], []
        for (_, idx), ids in parts:
            toks += ids
            if subject is not None: mark += [idx == subject] * len(ids)
        h = hash((self.p.salt[tenant], "sys"))
        keys = [h := hash((h, i)) for i in range(SYS_BLOCKS)]
        tags = [0] * SYS_BLOCKS; tainted = False
        for i in range(0, len(toks) - BLOCK + 1, BLOCK):
            h = hash((h, tuple(toks[i:i + BLOCK]))); keys.append(h)
            if subject is not None:
                m = any(mark[i:i + BLOCK]); tainted |= m
                tags.append(2 if m else int(tainted))
        return keys, (tags if subject is not None else None)

    def request(self, tenant, q, enc, t, subject=None):
        top = self.retrieve(tenant, q, t)
        keys, tags = self.prompt_keys(tenant, q, enc, top, subject); self.last_keys = keys
        hit, origin = self.caches[tenant].serve(keys, tenant, tags, t)
        foreign = sum(o != tenant for o in origin[SYS_BLOCKS:])   # beyond the vendor's own prompt
        return top, hit, foreign, len(keys)

def owners(n, rng):
    """Random equal split of records: tenant A, tenant B, vendor library."""
    o = np.arange(n) % 3
    return rng.permutation(o)

def arrivals(rate, t0, t1, pool, rng, calls=CALLS, gap=GAP):
    """`rate` is requests per hour. Encounters are Poisson; each makes `calls` requests about the
    same record, spaced by exponential gaps (mean `gap` hours). Returns times, records, encounter ids."""
    m = rng.poisson(rate / calls * (t1 - t0)); rec = rng.choice(pool, m)
    t = rng.uniform(t0, t1, m)[:, None] + np.c_[np.zeros(m), np.cumsum(rng.exponential(gap, (m, calls - 1)), axis=1)]
    ev = sorted((x, int(rec[i]), i) for i in range(m) for x in t[i] if x < t1)
    return ev
