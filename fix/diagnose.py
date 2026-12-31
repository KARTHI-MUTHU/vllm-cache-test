"""Two-minute check of what engine_test.py can read from vLLM with a real model. It changes nothing and draws no conclusion.
Usage, from the folder gpu_test: GPU_MEMORY=0.25 python diagnose.py [model]          Send back everything it prints."""
import engine_test as T
import hashlib, os, platform, sys, traceback
def show(*x): print("DIAG", *x, flush=True)
if __name__ == "__main__":
    import torch, transformers, vllm
    from vllm import LLM
    show("versions", vllm.__version__, torch.__version__, transformers.__version__, platform.python_version(), torch.cuda.get_device_name())
    here = os.path.dirname(os.path.abspath(__file__))
    for f in ("engine_test.py", "../src/stack.py", "../src/corpus.py"): show("file", f, hashlib.sha256(open(os.path.join(here, f), "rb").read()).hexdigest()[:16])
    llm = LLM(sys.argv[1] if len(sys.argv) > 1 else "Qwen/Qwen2.5-7B-Instruct", max_model_len=8192, num_gpu_blocks_override=1499, block_size=T.BLOCK, enable_prefix_caching=True, enforce_eager=True,
              gpu_memory_utilization=float(os.environ.get("GPU_MEMORY", "0.25")), async_scheduling=False, disable_log_stats=False, max_num_seqs=16, seed=0)
    E, X = T.Engine(llm), T.Text(llm.get_tokenizer()); c = llm.llm_engine.vllm_config.cache_config
    show("classes", type(E.core), type(E.sched), type(E.pool)); show("blocks", E.N, "block_size", c.block_size, "hash_block_size", getattr(c, "hash_block_size", None), "caching", c.enable_prefix_caching)
    show("hash_algo", c.prefix_caching_hash_algo, "lookahead", getattr(llm.llm_engine.vllm_config, "num_hash_lookahead_tokens", None), "hasher", getattr(E.core, "request_block_hasher", None) is not None)
    show("tokens", len(X.system), [len(x) for x in X.notes[:5]], [len(x) for x in X.dial[:5]])
    try:
        ids, first = X.prompt(0, 0, 1, [1, 2, 3, 4, 5], 0); i = E.add(ids, 8); q = E.live[i]["req"]; k = 0
        show("added", type(q), "prompt", len(ids), "expected keys", len(ids) // 16, "keys", len(q.block_hashes), "first", first, "stored", E.stored)
        while E.live and k < 50:
            E.step(); k += 1; show("step", k, "keys", len(q.block_hashes), "tokens", q.num_tokens, "same object", E.sched.requests.get(q.request_id) is q, "stored", E.stored)
        hs = list(q.block_hashes); show("finished", "keys", len(hs), "found", E.present(hs), "stored", E.stored)
        j = E.add(ids, 1); E.drain(); show("sent again", "cached tokens", E.done[j]["cached"])
        show("tensor", tuple(E.raw()[0].shape))
    except Exception: traceback.print_exc()
    show("end")
