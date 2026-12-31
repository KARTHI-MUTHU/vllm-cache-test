# vllm-cache-test

A Google Colab notebook that tests how the prefix cache of the vLLM engine behaves after a record is deleted.

**Open it in Colab:** https://colab.research.google.com/github/KARTHI-MUTHU/vllm-cache-test/blob/main/vllm_cache_test.ipynb

1. Runtime > Change runtime type > T4 GPU > Save.
2. Runtime > Run all. Keep the tab open.
3. At the end `vllm_cache_results.zip` downloads.

It uses public text only (MTS-Dialog, CC BY 4.0). No patient data, password or key is needed.

## Test on a server with the 7B model

```
git clone https://github.com/KARTHI-MUTHU/vllm-cache-test.git new_test
cd new_test/test7b
bash START.sh
```

It needs an NVIDIA card with 26 GB free. Send back `RESULTS_7B.zip`. The older `vllm-server-test.zip` does not work with vLLM 0.36.0; do not use it.
