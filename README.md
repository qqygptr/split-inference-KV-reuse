# PCK: Prefix-Chain-Based KV Cache Reuse for Split (U-shaped) LLM Inference

Reference implementation and experiment code for the paper *"Prefix-Chain-Based KV Cache
Reuse for Split LLM Inference"* (BlockSys 2027 submission).

In split inference the model is cut into three segments: the edge device runs the first
segment (and the last one), the cloud runs the middle segment. The two sides therefore hold
different views of the same request — the edge sees tokens, the cloud only sees hidden
states — and neither can address the other's KV cache. PCK makes the reuse decision
comparable across the two sides with a chained hash: each side maintains a hash chain over
its own blocks, and the reusable length is the smaller of the lengths the two sides
independently agree on.

```
block_hash_i = SHA256( block_hash_{i-1} || serialize(B_i) )
```

- edge chain: `B_i` is a 16-token block, hashed from the token ids;
- cloud chain: `B_i` is the hidden-state block at the split point, hashed after
  bf16/INT8 quantization (see `ucache/hashing.py`);
- the two chains are compared block by block, the agreed prefix `m_reuse` is what gets
  reused; no shared storage is required and no KV is migrated.

## Repository layout

| Path | What it is |
|---|---|
| `u_kv_protocol.py` | block segmentation, quantization + chained hashing, payload (de)serialization |
| `ucache/hashing.py` | hash chain over quantized hidden-state blocks, `hex_id`, chain helpers |
| `ucache/hidden_extract.py` | model loading and hidden-state extraction |
| `ucache/store.py` | simple server-side KV store used by the early single-process experiments |
| `fastapi_u_cloud_v2.py` | cloud node: block-level cache `_blocks[block_idx][block_hash]`, `/v2/*` endpoints |
| `exp18_edge_index.py` | edge-side index `EdgeKVIndex` over the token chain |
| `exp18_run_multiturn.py` | multi-turn driver (edge + cloud), produces the TTFT curves |
| `exp17_testset_matrix.py` | experiment matrix E1–E4 on a standard test corpus |
| `exp16_matrix.py` | earlier parameter matrix (kept for reference) |
| `run_exp18_selfcontained.py` | starts a cloud process and runs `exp18_run_multiturn.py` against it |
| `run_exp17_selfcontained.py` / `run_exp17_full.py` / `run_exp16_selfcontained.py` | same for exp17 / exp16 |
| `plot_exp17_full.py`, `plot_exp18.py` | figure scripts |
| `src/split_models.py` | `FirstQwen2ForCausalLM` / `SecondQwen2ForCausalLM` / `ThirdQwen2ForCausalLM` |
| `deploy/` | Dockerfile and Linux two-machine deployment notes |
| `results/` | raw summaries behind the figures in the paper |

## Requirements

```bash
pip install -r requirements.txt        # CPU-only torch wheel is enough
```

Tested with Python 3.12, `torch==2.10.0+cpu`, `transformers==5.1.0`, float32, CPU only.
A GPU is not required; the paper's measurements were taken on CPU-only machines on purpose,
so that memory management and kernel fusion do not hide the effect of reuse.

### Model and corpus

Neither weights nor corpora are shipped here.

```bash
export MODEL_DIR=/path/to/Qwen2.5-1.5B-Instruct     # or Qwen2.5-7B-Instruct
export CORPUS_FILE=/path/to/wikitext-2-test.txt     # one sample per line; optional
```

Without `CORPUS_FILE` the loader falls back to a local `datasets` cache
(`wikitext-2-raw-v1`) and finally to a few built-in samples, which is enough for a smoke test.
Split points default to `c1 = 8`, `c2 = 20` on 28-layer Qwen2.5 models; override with
`FIRST_SPLIT_LAYER` / `SECOND_SPLIT_LAYER`.

## Running

Start the cloud node first (one process, port 8002):

```bash
uvicorn fastapi_u_cloud_v2:app --host 0.0.0.0 --port 8002
```

then run an experiment from the edge side. The self-contained runners start their own cloud
process, so they are the simplest way to reproduce a number:

```bash
# multi-turn TTFT, 10 sessions x 16 turns
python run_exp18_selfcontained.py --turns 16 --samples 10

# share-ratio sweep (rho = 0.1 ... 0.9, plus a rho = 0 reference)
python run_exp17_full.py --exp E2 --rhos 0.1,0.25,0.5,0.75,0.9

# correctness scenarios A/B/C/F and the ablation
python run_exp17_full.py --exp E1
python run_exp17_full.py --exp E4
```

`exp17_testset_matrix.py` is the workhorse: `--exp E1` runs the four correctness scenarios
(full hit, partial hit, prefix growth, zero hit), `E2` sweeps the share ratio, `E3` sweeps the
network RTT, `E4` is the ablation over continuation length and block size.

Groups of the paper:

| Paper item | Code |
|---|---|
| Fig. 4, multi-turn TTFT | `exp18_run_multiturn.py` |
| Fig. 5, TTFT vs. share ratio ρ | `exp17_testset_matrix.py --exp E2` |
| Fig. 6 / Fig. 7, corpus and model scale | `--exp E2` with another `CORPUS_FILE` / `MODEL_DIR` |
| Correctness (top-1 agreement) | `--exp E1`, field `top1_equal` |
| Ablation on block size / continuation length | `--exp E4` (restart the cloud with `BLOCK_TOKENS=8/16/32`) |

All runs write `results/<exp>_<runid>_rounds.jsonl` and `_summary.json`. The summaries used in
the paper are included under `results/`.

## Protocol

`fastapi_u_cloud_v2.py` exposes five data-plane endpoints plus a health check. The edge decides
the reusable length *before* the first segment runs; the cloud confirms it with a hash-only
probe, and the final length is the minimum of the two.

| Endpoint | Payload | Purpose |
|---|---|---|
| `POST /v2/warmup` | first-segment hidden states + hash chain | full first pass; caches middle-segment KV per block, returns boundary hidden states |
| `POST /v2/probe` | hash chain only | length check without transferring activations |
| `POST /v2/reuse` | hidden states of the unmatched suffix + chain | reuse `m_reuse` blocks, prefill the suffix, return its hidden states |
| `POST /v2/full` | first-segment hidden states | full prefill, no cache lookup (baseline) |
| `POST /v2/prefill` | sub-block continuation | continuation that is not block aligned |
| `GET /v2/health` | — | readiness |

## Notes and scope

- The baseline is measured *inside the same request*: the same request is served twice in the
  same round, once with reuse and once with a full prefill, through the same pipeline, protocol
  and serialization. Only the cache lookup differs.
- No comparison against vLLM / SGLang prefix caching is included: those systems require the
  cache and the attention that reads it to live in one memory space, so a head-to-head number
  under a split deployment would mix in hardware and partitioning effects.
- Measurements are single-client and CPU-only; concurrent cache eviction under load is not
  covered.
- `exp13`–`exp16` are earlier iterations of the same idea and are kept only where the current
  pipeline still imports them.

## Citation

```bibtex
@inproceedings{pck2027,
  title     = {Prefix-Chain-Based {KV} Cache Reuse for Split {LLM} Inference},
  author    = {Zhang, Shiqi and others},
  booktitle = {BlockSys},
  year      = {2027}
}
```

(to be updated with the final author list and venue.)

## License

MIT. See `LICENSE`.
