# LocalAI

Recipes for running open-weights models locally on commodity hardware (GB10 /
DGX Spark, Apple silicon). No credentials, no private data — recipes and
experiment notes only.

## recipes/

| Script | What it does |
|--------|--------------|
| `deploy-inkling.sh` | Serve Thinking Machines' Inkling-2-Mini (looped MoE) on a DGX Spark with SGLang: single-replica TP=1 topology, tuned page-size, MoE fusion, optional DSpark or DFlash 2 speculative decoding. |
| `deploy-lingsante.sh` | Research recipe for InclusionAI's LingSante-3.1-flash (560B MoE, 25B active, medical) on a 2× DGX Spark setup: refuses the vendor MXFP4 path that cannot fit, serves the one viable single-Spark profile (vcruz305 SAGE REXL3 1.51 bpw pack, ~106 GiB resident), and is honest about what is and is not proven. |
| `deploy-qwen4.sh` | Qwen4-35B-A3B (Qwen's hybrid GDN + QSA MoE, 1M context) on a DGX Spark via SGLang v1.0.1 (first release with Qwen4): the vendor DGX Spark cells (NVFP4+MTP default, optional FP8 official, optional BF16 max-fidelity; gated opt-in DFlash2), FP4 KV pool via the merged `fp4_e4m3_block16` auto-default (GB10-gated, verify before trusting), explicit `--max-running-requests`, honest caveats. |
| `deploy-nemotron-decision.sh` | NVIDIA Nemotron 3.5 Decision 8B (decision model: state + question + options → option probabilities, no text generation) on a DGX Spark via SGLang: BF16 verified-cell default, NVFP4 opt-in, pinned nightly image with the decision stack, `/v1/decisions` verify gate, prefill-ceiling and qwen4-coexistence guidance, LoRA post-training hook. |
| `deploy-muse-glimmer.sh` | Meta Muse Glimmer 1.5 30B (dense multimodal agentic: text+image+video, 1M+ context) on a DGX Spark via SGLang: NVFP4 + DFlash-2 drafter default (cookbook-verified image pin), BF16 opt-in, `muse` reasoning/tool parsers, replicas-not-TP topology guidance, four-stage `verify` gate. |
| `deploy-cascade3.sh` | NVIDIA Nemotron-Labs Cascade-3 30B-A3B (hybrid Mamba/MoE agentic-coding model, ~3B active, OpenMDW-1.1) on a DGX Spark via SGLang: BF16-only default (vendor quants don't exist yet — refusal with the math), `nemotron_3` reasoning + `qwen3_coder` tool parsers, cheap-KV/long-context guidance, no-MTP note, tool-call `verify` gate. |
| `deploy-nemochonk-nano.sh` | Mistral 5 "NemoChonk Nano" 95B-A7B Preview on a DGX Spark via **MiaAI-Lab `nemochonk-engine`** (bare-metal C++/CUDA built from scratch for the model, tag `v1.04` pin — the last GB10 field-verified tag; `v1.1` is gate-blocked on GB10 field hardware as of 2027-01-01, available via `ENGINE_REF`; repo renamed to `NemoChonk-Engine` 2026-12-30; no docker/vLLM, the local `sm_121a` build runs on R580 drivers where upstream vLLM needs R595+): lossless MXFP8 default, 768K×8 growth cell by default (34.8 GiB pool, ~20 GB headroom; 524K×8 verified cell one flag away; author-reported v1.1 deltas: +12.6% decode / +47.4% prefill; ~81 GiB resident Track B), 1M-ctx pool math + slot guidance, test-suite gate before launch, native `cached_tokens` reporting for LiteLLM, four-stage `verify`. |
| `deploy-colab.sh` | Serve any open-weight model on a rented **Google Colab GPU** (the repo's first cloud recipe): headless runtime provisioning via the official google-colab-cli, configurable GPU (T4/L4/G4/H100/A100) and model, vLLM OpenAI-compatible server, SSH tunnel to localhost, compute-unit-aware. Host-side auth only — no credentials in the repo. |

### Cache reporting (LiteLLM cache-read counting)

All SGLang-based recipes pass `--enable-cache-report`: SGLang only populates
`usage.prompt_tokens_details.cached_tokens` in its OpenAI-compatible responses
when this flag is set (default off; gated in the serving usage processor), and
LiteLLM derives `cache_read_input_tokens` from exactly that field — without it,
cache reads count as zero. It is a server-level, model-independent argument.
`deploy-lingsante.sh` is the exception: it serves the REXL3 pack through a
user-provided EXL3/TabbyAPI `SERVE_CMD`, not SGLang, so the flag does not apply
there.

## Makefile

The root `Makefile` is generated from a single pattern per verb — the shared
recipe CLI — so adding a recipe is one line in the `RECIPES` list (or nothing:
`recipes/deploy-<name>.sh` is all that's needed).

**Generic recipe targets** (one per recipe × verb — `up-<recipe>`,
`dry-run-<recipe>`, `status-<recipe>`, `verify-<recipe>`, `logs-<recipe>`,
`stop-<recipe>`, `diag-<recipe>`, `pool-<recipe>`). Recipes: `inkling`,
`lingsante`, `qwen4`, `nemotron-decision`, `muse-glimmer`, `cascade3`.

**Inkling special profiles** (explicit, take precedence over patterns):
`make up`, `make up-agents` (360K, 0.85, graph bs 16, cap 8),
`make up-overlay`, `make up-dflash`, `make up-overlay-agents`. `ARGS` is
forwarded, so:

```bash
make up-overlay-agents                      # the agents-like overlay+DFlash2 command (360K, 0.85, bs 16, cap 8)
make up-qwen4 ARGS="--wait 120"
make up-qwen4 ARGS="--checkpoint bf16"
```

`make test` runs the hermetic smoke suites.

## tests/

`make test` runs a hermetic smoke test (no docker, no GPU, no network):
`bash -n`, `--dry-run` assertions for the tuned/agents/overlay/overlay-dflash
profiles, guards (`--profile` + `--overlay` refusal), and fake-docker `up` runs
verifying the container command (entrypoint, dfpolicy cap, `/draft` mount).
Fixtures and fakebin live in `tests/fixtures/` and `tests/fakebin/`; the stub
overlay and drafter in `tests/fixtures/` are test-only and never loaded in
production.

`tests/smoke-lingsante.sh` is the same class of hermetic check for the LingSante
recipe: `bash -n`, `--dry-run` assertions (default hole, `SERVE_CMD` echoed,
`NAME` override), and refusal guards (MXFP4 path, unknown flag, missing pack).

`tests/smoke-nemotron-decision.sh` covers the Nemotron Decision recipe:
`bash -n`, `--dry-run` assertions (BF16 verified-cell default, NVFP4 opt-in,
no `--mem-fraction-static` by default, sidecar memfrac/prefill knobs, LoRA
join, metrics toggle), and refusal guards (unknown flag, bad checkpoint).

`tests/smoke-muse-glimmer.sh` covers the Muse Glimmer recipe: `bash -n`,
`--dry-run` assertions (NVFP4 + DFlash-2 default with the cookbook-verified
flag set, BF16 checkpoint swap, `--no-drafter`, `--text-only`, KV-dtype
overrides + the loud nvfp4 warning, ctx/pool-pin overrides, env passthrough,
name/memfrac overrides), and refusal guards (unknown flag, bad checkpoint,
GGUF/packed-INT4 out-of-scope, bad kv-dtype, bad DRAFTER).

## LingSante-3.1-flash on 2× GB10

LingSante-3.1-flash (560B total / 25B active, medical) does **not** fit a
2× (128 GiB) GB10 setup at any trustworthy precision: the vendor MXFP4 pack is
~292 GiB on disk (~146 GiB/rank at TP=2 — it cannot load; the documented-good
path is vLLM TP=4 + EP=4 on 4× GB10), and the official FP8/BF16 and Xylolabs
Q8_0 GGUF are all far too large. What fits is the third-party vcruz305 SAGE
REXL3 1.51 bpw pack: ~106 GiB resident on a single Spark (the second Spark is
left idle), with all the quality caveats the pack's author publishes
(88.68% top-1 agreement vs the unquantized checkpoint, mean KLD 0.1662, method
unpublished).

```bash
./recipes/deploy-lingsante.sh up            # REXL3 single-Spark profile
./recipes/deploy-lingsante.sh up --dry-run  # print the docker command only
# vendor path:
./recipes/deploy-lingsante.sh up --profile mxfp4-tp4   # refused, with the math
```

The engine serving the REXL3 pack is a third-party invocation this repo does
not invent or verify; set `SERVE_CMD` (or `--serve-cmd`) to the exact
exllamav3/TabbyAPI invocation before deploying. The pack is third-party —
download it yourself (`hf download vcruz305/LingSante-3.1-Flash-REXL3-SAGE-1.51bpw --local-dir $PACK`).


## Qwen4-35B-A3B on a single DGX Spark

Qwen4-35B-A3B is Qwen's next-generation hybrid architecture: 40 layers of
Gated DeltaNet linear attention interleaved 3:1 with Qwen Sparse Attention,
256 routed experts (top-8) + 1 shared expert, hyper-connections, n-gram
embeddings, an in-checkpoint MTP layer, and a 1M-token native context. It is
now in an official SGLang release — the day-0 PR (#55182) merged as split PRs
and **v1.0.1 (2026-12-22)** is the first release with it (qwen4/qwen4_moe
checkpoints load as Qwen4-Exp per #55674). The recipe defaults to the digest-
pinned `lmsysorg/sglang:v1.0.1` image; the old day-0 `lmsysorg/sglang:qwen4`
tag (last pushed 2026-12-04, pre-FP4-KV) stays reachable via `--image`. The
recipe serves it on a single Spark, TP=1, using the vendor DGX Spark cells.

```bash
./recipes/deploy-qwen4.sh up                   # NVFP4 + MTP (default; vendor DGX Spark cell)
./recipes/deploy-qwen4.sh up --checkpoint fp8  # FP8 + MTP (official checkpoint, more headroom)
./recipes/deploy-qwen4.sh up --checkpoint bf16 # BF16 + MTP (max fidelity, file-backed PLE offload)
./recipes/deploy-qwen4.sh up --speculative none  # no speculative decoding
./recipes/deploy-qwen4.sh up --speculative dflash2 --image <custom-build> --ack-dflash2-taps
                                                # DFlash2 — opt-in, requires custom SGLang build
./recipes/deploy-qwen4.sh up --ctx 1048576     # full 1M window (opt-in; OOMs under concurrency)
./recipes/deploy-qwen4.sh up --kv-dtype fp8_e4m3        # middle KV fallback (half of BF16)
./recipes/deploy-qwen4.sh up --image lmsysorg/sglang:qwen4  # legacy day-0 image (pre-FP4-KV)
./recipes/deploy-qwen4.sh up --mtp-steps 2     # MTP-2 (NEXTN 2/1/3) under heavy concurrency
./recipes/deploy-qwen4.sh up --env SGLANG_FOO=1  # extra container env (repeatable)
./recipes/deploy-qwen4.sh up --dry-run
```

The default emits the vendor DGX Spark `nvfp4 × mtp` cell (RadixArk repo,
`--no-ple-offload-embedding`, mem-fraction 0.65 — the vendor cell; 0.75
measured too hot on the v1.0.1 stack, see Headroom below, NEXTN 3/1/4, FP8
QSA indexer, KV cache left to `auto` — which on v1.0.1 + GB10 now resolves
to **FP4 KV** (`fp4_e4m3_block16`, sglang #55684; see the KV-dtype note
below), FlashInfer GDN, BF16 mamba state, `qwen4` parsers) plus four
stability pins the vendor cells leave unset: `--context-length 524288` (512K
— the top of the measured working range on one Spark; the full 1M window
OOMs under concurrent long sessions),
`--max-total-tokens 4194304` (fixed KV-pool ceiling — the real cap is the
mem-fraction budget, since `mem-fraction-static` is a fraction of memory *free
at startup* and the auto-sized pool swings wildly with box state; with FP4 KV
the 0.65 budget can approach the 4M ceiling, on BF16-class KV the budget caps
below the pin),
`--max-running-requests 16` (SGLang resets it to 48 when MTP is on and the
flag is omitted), and `--oom-score-adj -900` (host OOM killer targets other
containers first). `--ctx 1048576` opts back into the full native window on a
quiet box; `--max-total-tokens ""` restores free-memory sizing. The engine
prints the actual KV pool at startup and warns if the requested context
exceeds it — see Max concurrency and the KV-dtype note below.

**Research verdicts** (SGLang cookbook, DGX Spark, 35B-A3B cells — all marked
verified by the vendor, none re-measured in this repo):

- **Quantization: NVFP4 at default, FP8/BF16 as alternatives.** NVFP4
  (`RadixArk/Qwen4-35B-A3B-NVFP4`, ~44 GiB, incl. ~19 GiB PLE) —
  `--no-ple-offload-embedding` + mem-fraction 0.65 (the vendor cell; 0.75 was the measured-safe default on the pre-v1.0.1 stack but left sol at 3 GiB available + swap in use at idle once v1.0.1's prefill CUDA-graph ladder landed outside the static budget — 2027-01-01; 0.85 OOM'd under multi-agent load) — is the smallest footprint
  (most KV headroom) but is a third-party checkpoint; quality is unverified.
  FP8 (`Qwen/Qwen4-35B-A3B-FP8`, ~56 GiB, incl. ~19 GiB PLE) — PLE in unified
  memory + mem-fraction 0.60 — is the official checkpoint (verified cell),
  slightly more headroom than BF16, no NVMe dependency. BF16
  (`Qwen/Qwen4-35B-A3B`, ~106 GiB, incl. ~38 GiB PLE) — file-backed PLE offload
  + mem-fraction 0.70 — is the highest-fidelity official checkpoint, but the
  PLE table streams from local NVMe and the least headroom. **None are
  re-measured here.**
- **Speculative decoding: MTP (NEXTN 3/1/4) by default; `--mtp-steps 1|2|3`
  tunes it.** Community measurements under load: MTP-2 beat MTP-3 by +15–25%
  on FP8+DFlash2 (rnijhara/qwen4-35b-a3b-dgx-spark), and MTP-1 was the best
  multi-user config on vLLM (NVIDIA forums, MhaWay) — speculative acceptance
  drops as batch size grows (~74% single-user → ~68% at 10 concurrent).
  Neither was measured on this NVFP4+MTP stack, so the cookbook default stays;
  under heavy agent concurrency try `--mtp-steps 2`, then `1`. DFlash2 (opt-in via
  `--speculative dflash2`) is fastest on paper (acceptance length ~4.35 pooled,
  thinking-on, T=1.0, on **GB300**) but has three honest caveats:
  (1) it needs an SGLang build that captures the Qwen4 DFlash taps
  (`radixark/sglang-day0-qwen4` at `e5465283`) — **no** published lmsysorg
  image has them (day-0 `qwen4` tag or the v1.0.x releases); on those, startup
  dies during CUDA graph capture.
  (2) the draft runs BF16 KV (an FP4-KV target with a DFlash draft is
  supported by the engine — the draft KV is forced to BF16 — but the taps
  wall is unchanged).
  (3) the acceptance numbers are at **~40K context**, not full 1M. The script
  refuses the default image unless `--ack-dflash2-taps` is passed with an
  explicit custom `--image`; the draft pulls `RadixArk/Qwen4-35B-A3B-Dflash2`
  at runtime. RadixArk's own serving command disables the radix cache and
  caps context at 40960 — on the published-image default the script keeps both
  defaults, and you should gate on a deterministic completion first.
- **Cache settings: radix cache ON (default).** The vendor DGX Spark cells do
  not set `--max-total-tokens` and only tight 32 GB/16 GB cells disable radix
  cache or cap context. This recipe pins `--max-total-tokens 1048576` (a
  ceiling) and defaults `--context-length` to 524288 (measured on a single
  Spark: 512K-token inputs dropped free memory to ~5.9 GiB and 1M was not
  reachable — dev.classmethod). The engine reports its actual KV pool at
  startup; check that line before trusting concurrent sessions, and adjust
  `--memfrac`/`--ctx`/`--max-total-tokens` if you need more.
- **KV dtype: `--kv-dtype auto` by default — and on v1.0.1 + GB10 that now
  resolves to FP4 KV.** sglang #55684 (merged 2026-12-15, in v1.0.1) added
  `--kv-cache-dtype fp4_e4m3_block16` for Qwen4 QSA: Qwen4 was *trained* with
  FP4 KV (block-16 E2M1 + E4M3 scales), so the format matches training and
  the pool stores ~¼ of the BF16 bytes per token — a ~4× bigger pool at the
  same mem-fraction, or the same pool at a lower memfrac (more OS headroom).
  The Qwen4-Exp override defaults to it on Blackwell when the checkpoint
  declares no KV recipe; the gate is `is_blackwell` = capability major
  {10, 11, 12}, and GB10 is (12, 1) — it qualifies. The RadixArk NVFP4
  checkpoint declares **no** `kv_cache_quant_algo` (verified in its
  config.json — the only FP8 entry is the PLE embedding *weights*), so `auto`
  is not suppressed. Confirm in the startup log: "Use fp4_e4m3_block16 KV
  cache by default for Qwen4 on Blackwell" (`pool` reports it).
  **The GB10 catch — why this is gated, not just flipped:** the fast
  trtllm-gen sparse-decode route is SM100/SM120-exact only and explicitly
  EXCLUDES SM121 ("silently corrupts long-context decode on SM121/GB10",
  #36806 lineage), and the FP4 fast-decode kernel is SM120-only. On GB10 the
  FP4/FP8 pool is read through the packed varlen fallback with
  dequant-to-BF16-scratch — correct by design, decode tok/s unmeasured. One
  backend path raises `NotImplementedError("FP4 QSA KV is read back from the
  cache")`, so multi-turn/prefix-reuse (radix cache is ON) must be exercised.
  Gate any KV-dtype run on: the FP4 default line + `max_total_num_tokens`, a
  ≥120K-token needle test (this chip's corruption history lives at long
  context), multi-turn prefix reuse, decode tok/s vs the BF16-class baseline,
  and `free -g` under load. Fallback ladder: `--kv-dtype fp8_e4m3` (½ of
  BF16, no FP4 read-back guard) → `bf16`/`auto` on the legacy day-0 image.
  Do NOT use the `nvfp4` KV *flag* — the recipe refuses it: the old generic
  `--kv-cache-dtype nvfp4` path still crashes Qwen4-35B-A3B during decode
  graph capture. It is a different dtype from the Qwen4-native
  `fp4_e4m3_block16`; the model's "native NVFP4" is the routed-expert WEIGHTS,
  not KV. Watch (open, not merged): #55441 defaults
  `mamba_full_memory_ratio` 0.9→0.4 for Qwen4-Exp — measured +35.7% KV pool
  on B300; Qwen4's GDN state is the other big hybrid-pool consumer and stacks
  with this.
- **`--max-running-requests`: explicit 16 (default).** SGLang resets it to 48
  when MTP is on and the flag is omitted. Drop toward 4 on tight boxes (the
  32 GB RTX 5090 MTP cell uses 4). **16 slots reflect only the slot cap, not
  a 16-session allowance** — the KV pool is the real limit; see below.

**Max concurrency.** The KV pool (printed as `max_total_num_tokens` after
startup) is the binding constraint — the slot cap only decides admission.
On v1.0.1 with the FP4-KV auto-default and the 0.65 budget the pool can
approach the 4,194,304 ceiling (**~8 max-length 512K sessions at 0.75; the
0.65 budget lands somewhat lower — `pool` prints the resolved KV dtype and
the real number, trust it over both the pin and this estimate**); typical
agent sessions use far less, so more fit, and 16 slots of short requests
(8–32K) fit comfortably. On BF16-class KV (legacy image, or an explicit
`--kv-dtype bf16`) the budget caps below the pin and the old math (~2
max-length sessions at a 1M pool) still binds. The pin is a ceiling — the
real cap is the mem-fraction budget. Sessions beyond the pool get rejected or
queue; that is the pool doing its job, not a bug. The default mem-fraction
0.65 (the vendor cell) is the safe starting point — 0.75 measured too hot on
the v1.0.1 + FP4-KV + 4M-pin cell (sol, 2027-01-01: 3 GiB available + swap
in use at idle), and 0.85 OOM'd under multi-agent load, so don't raise it
without re-measuring `free -g` under load. For a bigger pool the lever is
the KV dtype (FP4 `fp4_e4m3_block16`, gated — see above), not mem-fraction;
the old generic `nvfp4` KV flag still crashes this model and stays refused.
A single `--ctx 1048576` session is a quiet-box experiment: measured OOM
territory under real concurrency.

**Guardrails:** mem-fraction leaves ≥12 GiB of unified memory to the OS and ambient
services or the script refuses to start. Change one knob per restart; unified
memory is shared with the OS. First start downloads ~44 GiB (NVFP4) and compiles
kernels — allow 20–40 minutes cold.

**Surviving an OOM.** The container runs `--oom-score-adj -900` so the host
OOM killer takes other containers first and sglang dies *last* (the kill-order
pattern from soern/llm_deploy: GPU allocations don't count toward oom_score
on unified memory, so the adj sets the order). For full self-healing on the
host: `earlyoom` (SIGTERM victims before the kernel panic-zones) plus a
systemd watchdog that every 30 s checks `/health`, restarts after
crash/OOM/reboot once memory is free, and restarts a hung server (health
failing 10× in a row **and** no batch log line for 5 min). soern's
`watchdog.sh` + `sglang-watchdog.service` is a working reference. Note a plain
`docker stop` looks like a crash to such a watchdog — use `./deploy-qwen4.sh
down` (it removes the container) when stopping on purpose.

**Experiment hooks.** `--env KEY=VAL` (repeatable) passes extra env into the
container — the community's optimized DFlash2 stack (rnijhara: NVFP4 draft
quantization, FA4 draft-KV ring shrinking draft KV 1.52 GB → 0.22 GB, GB10
Triton MoE configs) runs through `SGLANG_QWEN4_NVFP4_DRAFT=1`,
`SGLANG_ENABLE_DFLASH_DRAFT_KV_RING=1`,
`--speculative-draft-attention-backend fa4`, and `SGLANG_MOE_CONFIG_DIR`, but
needs their patched SGLang build — pair with `--image` + `--ack-dflash2-taps`
and the DFlash2 refusal guard. Host-level, no patch needed: pin SGLang host
threads to the fast Cortex-X925 cores (`cpuset: 5-9,15-19` in the compose/run
args; the A725 cores are ~2.8 GHz vs 3.9 GHz).

**Headroom on a Spark.** The vendor cell (0.65) leaves ~43 GiB nominal to the
OS. Raising mem-fraction grows the KV pool fastest toward the OS floor — but
the nominal formula is optimistic, because v1.0.1's prefill CUDA-graph ladder
(~60 batch sizes up to bs 8192, "breakable" backend) and FP4-KV growth land
largely OUTSIDE the static reservation: on sol 2027-01-01, 0.75 + the 4M pin
left 3 GiB available + 1 GB of swap in use at idle, with ~18 GiB between
`available_gpu_mem` at pool sizing and idle `free`. History: 0.75 was the
measured-safe default on the pre-v1.0.1 stack (~31 GB free, no OOM); 0.85
(~18 GB left) OOM'd under multi-agent load (luna measured ~3.6 GB free at
0.85) and is deliberately *not* the default. The script refuses anything
below 12 GiB headroom, but the guard is optimistic — check `free -g` under
load, not just the formula. If 0.65 still shows <12–15 GiB available, the
next lever is the prefill-graph ladder (`--disable-prefill-cuda-graph` or a
trimmed `--cuda-graph-bs-prefill`), not more mem-fraction. The
`--max-running-requests 16` slot count is intentionally unchanged — raise
mem-fraction only to give the pool more room, not to buy more concurrent
full-context sessions.

`make test` runs the hermetic smoke checks (no GPU/docker). Recipe is **not
re-measured in this repo** — gate on a deterministic completion before
trusting in production.

## Nemotron 3.5 Decision 8B on a single DGX Spark

`recipes/deploy-nemotron-decision.sh` serves NVIDIA's first open decision
model: an 8B Ministral-backbone model with **fully bidirectional attention**
that returns the probability of every option for typed questions — no text is
generated. You send a *state* (text/JSON), a *question*, and *options*
(`choice` / `yes_no` / `score`), and get probabilities plus a confidence
(`label_mass`) back in one pass (~18 ms median per decision on an RTX PRO
6000; on the speed/accuracy frontier in EXO Labs' local.ai benchmark **on DGX
Spark**). It is a router / safety gate / triage sidecar — **not** a chat
model: don't point a chat client or a litellm chat route at it (the
checkpoint rejects multi-token generation and images).

```bash
make up-nemotron-decision                          # BF16 (the verified DGX Spark cell)
make up-nemotron-decision ARGS="--checkpoint nvfp4" # ~6.6 GiB weights (Blackwell; verify first)
make verify-nemotron-decision                      # POSTs a real /v1/decisions request
```

**API** (SGLang extensions — plain HTTP, not OpenAI SDK methods):
`POST /v1/decisions` and `POST /v1/systemone` on the recipe's port. Limits
per checkpoint: 512 questions per request, 2–501 options/levels, 131,072
tokens per read. Example:

```bash
curl -s http://127.0.0.1:30000/v1/decisions -H 'Content-Type: application/json' -d '{
  "model": "nemotron-decision",
  "input": {"ticket": "The service is down. All users are affected."},
  "questions": [
    {"id": "down", "type": "yes_no", "question": "Is the service down?"},
    {"id": "team", "type": "choice", "question": "Which team should handle this?",
     "options": [{"name": "billing", "description": "Payments and invoices"},
                 {"name": "operations", "description": "Service outages"}]}
  ]}'
# → answers.down.probabilities.yes, answers.team.choice, …
```

**Checkpoints.** BF16 (~17 GB) is the default and the cell the vendor matrix
marks *verified* on DGX Spark 128 GB. NVFP4 (~6.6 GiB; mixed NVFP4/FP8
projections, BF16 activations) is an opt-in: GB10 is Blackwell and the
Marlin-style W4A16 path worked for Qwen4's experts on SM121, but this
checkpoint's NVFP4 layout is **not re-verified on SM121 in this repo** — try
it and gate on `verify`.

**Image pin.** Default image is `lmsysorg/sglang:nightly-dev-cu13-20261215-2e64d25d`
(arm64 manifest confirmed, CUDA 13). The decision stack is present at that
exact commit (verified against the GitHub tree), and it is the **newest**
published nightly — lmsysorg's nightly builds stopped at 2026-12-15, and the
other tags (`latest` Dec 1, `qwen4` Dec 4, `spark` Nov 2025) all predate the
decision merge. `verify` is the gate: HTTP 404 on `/v1/decisions` means the
image predates decision support — re-pin via `--image` / `IMAGE` with a newer
nightly or a source build.

**Prefill ceiling (the one real gotcha).** No `--mem-fraction-static` is
passed by default: automatic sizing keeps a 128K-token prefill ceiling on
GPUs with ≥60 GiB (a Spark qualifies). Passing `--mem-fraction-static`
skips automatic activation sizing and **drops the ceiling to 16K** unless
`--max-prefill-tokens` raises it; oversized prompts fail hard ("requires the
complete prompt in one prefill"). The checkpoint limit is 131,072 tokens per
read either way.

**Small footprint (`--lean`).** `--lean` = NVFP4 weights + mem-fraction 0.12
+ 16K prefill ceiling: on an empty box that's a ~14 GiB engine budget (~105
GiB stays with the OS), so the decision model can live permanently beside
qwen4 instead of needing its own machine. Explicit flags win over the
profile. For a sidecar beside another engine, remember mem-fraction is a
fraction of memory *free at startup* — ~0.4 of ~30 GB free ≈ a 12 GiB
budget, not 0.12. Trade-off: reads longer than ~16K tokens are rejected
(gate/triage states are usually <2K).

**Coexistence with qwen4 on one Spark** (arithmetic, not measured): BF16
(~17 GB weights + pool) does **not** fit beside qwen4 @ 0.75 (~30 GB free)
without pushing the OS under the 12 GiB floor. Cleanest is running this on
the *other* Spark. If it must share: NVFP4 sidecar
(`--memfrac 0.35 --max-prefill 16384`, ~7 GB weights) or drop qwen4 to 0.65
and run BF16 at `--memfrac 0.45`. Co-located runs need distinct `--port`
values (`check_port` refuses collisions).

**Post-training.** LoRA adapters are first-class: `--lora name=/path`
(repeatable — each becomes a separate value of one `--lora-paths`, SGLang's
`nargs="*"` form), then request `"model": "<served-name>:name"`. NVIDIA's
open recipes: NeMo AutoModel and the model-distillation-finetuning-recipes
repo (a Docusign example: F1 66%→82% on document classification, ~3 h on one
GPU). Validate adapters on examples from their intended task before trusting
scores.

**License.** OpenMDW-1.1 — commercial use OK, attribution required (keep the
checkpoint's attribution/NOTICE with any redistribution).

**Agent wiring.** `decision/` ships the client side (all stdlib-only):
`decide.py` (CLI, single + batch questions, scriptable confidence exit code),
a zero-dependency **stdio MCP server** (one `decide` tool — register with pi
via `pi mcp add`, Hermes via `mcp_servers:`, or any MCP client), and the
Hermes integration: a **`pre_tool_call` safety-gate hook** (asks the decision
model whether a terminal command is risky; blocks above threshold; fail-open
if the server is down) plus a **skill** teaching the bounded-decision
patterns. See `decision/README.md`.

## Muse Glimmer 1.5 30B on a single DGX Spark

`recipes/deploy-muse-glimmer.sh` serves Meta's Muse Glimmer 1.5: a 30B dense
multimodal reasoning model (~28B decoder + 1.8B ViT-G/14 perception encoder,
52 layers) built for long-running agentic and coding sessions. Hybrid
attention — 39 sliding-window layers (window 2048) + 13 global attention
layers (NoPE) — GQA 32Q/2KV, 1M+ token context, text+image+video input (no
audio), Apache 2.0, released 2026-12-17/18. Reasoning is always on: depth is
set per request via `chat_template_kwargs.reasoning_effort`
(`low|medium|high|xhigh`, default `xhigh`; use `high`/`xhigh` for agentic
work). Recommended sampling: `temperature=1.0, top_p=0.95, top_k=64`.

**Engine: SGLang only.** Native Muse Glimmer 1.5 support merged 2026-12-19
(sglang#59492, merge `fe4a794aaf70`, branch `muse-glimmer-1.5` — not in a
release yet). Meta's own `muse-inference` runtime is deliberately **not**
used: its CUDA path is x86-64-only (GB10 is aarch64) and it is single-user by
design — wrong fit for concurrent agent sessions.

```bash
make up-muse-glimmer                                # NVFP4 + DFlash-2 (verified Spark cell)
make up-muse-glimmer ARGS="--checkpoint bf16"       # BF16 + BF16 assistant (image/video verified)
make up-muse-glimmer ARGS="--no-drafter"            # Standard decoding only
make up-muse-glimmer ARGS="--text-only"             # skip the vision tower
make verify-muse-glimmer                            # 4-stage gate: health, reasoning, tool call, image
```

**Image pin.** Default `lmsysorg/sglang:dev-muse-glimmer-15` — the
cookbook's verified image, built from branch commit `871b8b40` (arm64
manifest confirmed on Docker Hub). The final PR merge landed ~11 h *after*
the image was pushed, so if `verify` fails, rebuild from source at the merge
commit (cookbook Python path: `git fetch origin
pull/59492/head:muse-glimmer-1.5`) and re-pin via `--image` / `IMAGE`.
`verify` is the gate that Muse 1.5 support is included. Never use the
`qwen4` tag (predates Muse support); `latest`/nightly tags are built from
main, which does not carry the 1.5 model code yet.

**Defaults** mirror the cookbook's verified DGX Spark cells plus this repo's
stability pins: `meta-models/Muse-Glimmer-1.5-30B-NVFP4` (~17.4 GB QAD) with
the DFlash-2 drafter ON (`Muse-Glimmer-1.5-30B-NVFP4-assistant`, ~1.9 GB,
`--speculative-algorithm DFLASH --speculative-draft-model-quantization
modelopt_fp4 --speculative-draft-kv-cache-dtype bf16 --speculative-num-draft-tokens
16`; `--no-drafter` disables — the draft always keeps BF16 KV),
`--reasoning-parser muse --tool-call-parser muse`, `--kv-cache-dtype bf16`,
`--context-length 262144`, `--max-total-tokens 1048576` (a ceiling — pass `""`
to unpin), `--max-running-requests 16`, `--oom-score-adj -900`,
`--mem-fraction-static 0.80`.

**KV math.** ~13 KB/token across the 13 global attention layers (13 × 2 (K+V)
× 2 KV heads × 128 dim × 2 bytes) + ~82 MB/seq SWA window (39 × 2048) ⇒
~3.4 GB KV per 256K session, ~13+ GB for a 1M-token session. The model
supports 1M+; `--ctx 1048576` is a quiet-box experiment. The cookbook caps
DFlash-2 on Spark at `--ctx 65536` "to leave room for CUDA graph capture" —
if startup dies during graph capture at 256K, drop `--ctx` to 65536 first.

**Mem-fraction 0.80 assumes a DEDICATED node.** The vendor-verified Spark
cells are far more conservative (0.38–0.40 NVFP4, 0.65–0.75 BF16) — use those
for shared boxes. Mem-fraction is a fraction of memory *free at startup*:
beside qwen4 @ 0.75 (~92 GiB reserved) only ~30 GB is free, which cannot hold
19.3 GiB of weights + pool even at 0.4 — the script refuses < 12 GiB
headroom, but the cleanest answer is one model per Spark.

**Topology: replicas, not TP.** Two Sparks = two independent containers
(distinct `--port` values) behind sol's LiteLLM gateway. Do NOT TP=2: at
~19.3 GB of weights the model fits one Spark with room to spare — TP2 adds
cross-device sync overhead for zero capacity gain.

**Multimodal.** The vision tower loads by default; `--text-only` adds
`--language-model-only` (frees memory; SGLang then rejects image/video
requests). Honest caveat: the cookbook's verified matrix covers **NVFP4
text-only** — the image/video checks passed on the **BF16** checkpoint (incl.
DGX Spark). If `verify`'s image round-trip fails on NVFP4, retry with
`--checkpoint bf16`.

**NVFP4 KV is an opt-in experiment** (`--kv-dtype nvfp4`, loud warning):
needs Blackwell + `flashinfer-cubin`, the cookbook offers it B200-only, and
the Qwen4 NVFP4-KV crash/fallback precedent on SM121 (sglang #36806) means
verify-before-trust on GB10.

**Honest caveats.** No GB10 measurements exist yet for this stack — every
number here is vendor-verified (SGLang cookbook, image `871b8b40`) or
arithmetic, none re-measured in this repo. PR-era flags may shift: the merge
postdates the pinned image; rebuild from source at `fe4a794aaf70` if `verify`
fails. Change ONE knob per restart — unified memory is shared with the OS.
First start downloads ~19.3 GB (NVFP4 + drafter) and compiles kernels.

## Nemotron Cascade-3 30B-A3B on a single DGX Spark

NVIDIA's agentic-coding specialist (released 2026-12-18, OpenMDW-1.1): 30B
MoE with **~3B activated per token**, hybrid `NemotronHForCausalLM` — 52
layers = 23 Mamba + 23 MoE + 6 attention, 128 routed experts (6/token) + 1
shared, GQA 32Q/2KV, config context 1M. NVIDIA-reported: Terminal-Bench 2.1
**85.3**, SWE-Verified 75.7, NL2Repo 55.6, CyberGym 74.5 — it ties
Qwen4-35B-A3B on agentic coding (qwen4 leads DeepSWE 61.8 vs 55.4 and the
TB 4.x line) and is **not** a general reasoner (HLE-no-tools 15.4, below
every comparison model).

```bash
./recipes/deploy-cascade3.sh up             # BF16 defaults, multi-agent safe
./recipes/deploy-cascade3.sh up --dry-run   # print the docker command
make up-cascade3 ARGS="--ctx 1048576"       # 1M-context opt-in (dedicated box)
./recipes/deploy-cascade3.sh verify         # served name + tool-call + reasoning gate
```

**Engine: SGLang, not the card's vLLM command.** The card quick-starts
vLLM ≥ 0.25.1 (a `nano_v3` reasoning-parser plugin shipped in the
checkpoint's `scripts/` + the `qwen3_coder` tool parser). SGLang has been
native for `nemotron_h` since 2025-10 (actively maintained — a 2026-12-15
commit), both parsers are in-tree (`qwen3_coder` detector, `nemotron_3`
reasoning parser), and this repo's proven Spark stack (qwen4, the same
hybrid-Mamba family shape) already runs SGLang on both boxes. The card's
vLLM flags remain a documented fallback; its tested hardware is
H100/H200/GB200 — **not GB10**.

**Checkpoints: BF16 only for now.** `nvidia/Nemotron-Labs-Cascade-3-30B-A3B`
(~63 GB on disk). No vendor NVFP4/FP8 exists yet — all 16 community
quantizations at release are GGUF/MLX/oQ formats SGLang cannot load — so
`--checkpoint nvfp4` is refused with the math. SGLang ships
`nemotron_h_nvfp4_layout.py` (engine side ready): re-enable when NVIDIA
publishes, gated on `verify` (the Qwen4 NVFP4-KV precedent, sglang #36806,
says verify-before-trust on SM121 regardless). **No MTP weights** ship in
the checkpoint (no `mtp_hybrid_override_pattern` in config.json) → no
speculative decoding; the 3B-active design is the speed lever instead.

**Memory (arithmetic from the published config, not measured).** Attention
KV is cheap — only 6 attention layers × 2 KV heads × head_dim 128 ≈ 6
KB/token, so a 1M-token context ≈ 6 GB. Mamba state is per-sequence
(~25–50 MB × `--max-running-requests`). Defaults: memfrac 0.75, ctx 524288,
pool pinned 1048576 (soern determinism), 16-sequence cap. It does **not**
fit beside qwen4 @ 0.75 (~92 GB reserved) on one Spark: dedicate a node, or
replace qwen4 (peers on agentic coding — Cascade-3 is cheaper per token at
3B active; qwen4 keeps DeepSWE/TB4.x and the Apache license).

**Sampling & harnesses.** Card defaults: temperature 1.0, top_p 0.95, top_k
disabled; thinking mode is on via the chat template. NVIDIA evaluated with
mini-swe-agent, Claude Code, OpenCode and OpenHands — any OpenAI-compatible
client works with model `nemotron-cascade-3`.

**Honest caveats.** The model is ~1 day old at this writing: zero GB10
measurements exist, NVIDIA publishes no long-context scores (the 1M config
limit is unproven — `--ctx` above the 524288 default warns), and the
technical report is still "soon". The pinned image (Dec-15 nightly
`2e64d25d`) misses the Dec-15 "Precompile Mamba2 prefill kernels" perf
commit (#51984, `4852556f6`) by ~1.7 h — core `nemotron_h` support is
unaffected, but without it Mamba2 prefill kernels JIT-compile on demand
(recurring prefill stalls on variable-length prompts). lmsysorg's cu13
nightlies **stopped at this pin** (rolling `dev-cu13` = identical digest,
checked 2026-12-19), so the fix means a source build at >= `4852556f6` or
the next published tag; related open bug #54201 (prefill CUDA-graph replay).
The card recommends a float32 Mamba state cache; this recipe defaults to
bf16 (repo precedent, lighter) with `--ssm-dtype float32` one flag away.
Change ONE knob per restart. First start downloads ~63 GB and compiles
Mamba2 kernels.

## NemoChonk Nano (Mistral 5 Nano Preview) on a DGX Spark

`mistralai/NemoChonk-Nano-95B-A7B-Preview` (2026-12-17): 95.2B total / 6.7B
active MoE, **native MXFP4** checkpoint (routed experts MXFP4, dense layers
MXFP8), Gated-DeltaProduct linear attention interleaved with sparse MQA, 512
experts (top-10) + 1 shared, **built-in 3-token MTP head**, 1M-token config
context, multimodal (text + image in), n4-v6 Tekken tokenizer (~262k vocab)
with Mistral's consolidated `params.json`/`tekken.json` layout.
Vendor-reported benchmarks (Artificial Analysis, max effort) put it well
above this repo's other agentic options: Intelligence Index **35.6**
(Inkling 2 Small 30.7, Qwen4-35B-A3B 24.7), Terminal-Bench 4.1 **32.8**
(Qwen4 21.2, Cascade-3 18.5), Cyber Index 64.4.

**Engine: MiaAI-Lab `nemochonk-engine`** — a bare-metal C++17/CUDA-13 engine
built FROM SCRATCH for this model (tag `v1.04` pin = `394dcc02a` — the last
tag field-verified on the GB10 fleet; `v1.1` = `36b3cf2c8` is available via
`ENGINE_REF` but **gate-blocked on GB10 field hardware**: three identical GDP
parity-suite crashes (gdp_kernels.cu:4895, illegal memory access) on luna
(driver 580.196.11) on 2027-01-01, including after a verified clean rebuild;
the author verified v1.1 on their own machine and #126's reporter ran 297/297
on main, so this may be machine/driver-specific — logs preserved for an
upstream report; the repo was
renamed to `MiaAI-Lab/NemoChonk-Engine` on 2026-12-30 — old URL archived as
tag `archive/nano-v1.04`, and the new repo also covers NemoChonk Flash
422B-A24B on TP=2/TP=4 + RTX PRO 6000), compiled locally as an
`sm_121a` fatbin. No docker, no vLLM/SGLang. Why not the frameworks: SGLang
has no merged support (PRs #59290/#59465/#60501 open as of 2026-12-22);
upstream vLLM merged the model (#75326) and Spark support (#75682), and
recipes.vllm.ai carries a tested GB10 cell — but vLLM's CUDA 13.2 wheels
need **R595+** drivers for their GB10 MoE kernels (failure: `CUDA error: the
provided PTX was compiled with an unsupported toolchain`, sm120) and DGX OS
ships R580, so that route is not viable on these boxes; this repo's earlier
vLLM-based recipe was removed for exactly that reason. The engine's local
SASS build has **no R595 wall** (R580+ suffices — the CUDA 13 floor). The
v1.04→v1.1 launch contract is unchanged (`start.sh` byte-identical,
`config.sh` additive only). The author's GB10 cell (self-reported, not
re-measured here) — same cell re-benchmarked v1.04→v1.1 (ctx 524288 × slots
8, thinking on): decode ×1 **76.4 tok/s** (+12.6% aggregate median), ×8
**307.3 tok/s aggregate**; prefill **4,852–5,334 tok/s** 4K→256K (+47.4%
median); **86.79 GiB resident** strict Track A / **81.00 GiB Track B** (the
5.95 GiB BF16 shadows collapse to 0.02 under Track B, which `start.sh`
enables on compute_cap 12.1; lossless MXFP8 weights 55.18 GiB + shared
paged-FP8 KV+Idx pool 4.19M tokens = 23.20 GiB); cold start 17m10s full
(~79–83 s restart reported on GB10 with a smaller pool); 33/33 kernel
suites, v1.1 adds suites 62–70I (0 register spills) + GPU-free `make
test-host`. v1.1 also fixed a **paged-KV promotion cap** race (Suite 70A —
matters when growing the pool past the verified cell), draft-finalize
races, and a `thinking_budget` early-break. Untagged on `main` since the
tag (2026-12-31 community PRs: structured-output fix #110, X-API-key fix
#99, prompt logprobs #114, `NC_GRAPH_CACHE_MAX` #116, `NC_SPARK_ATTIC`
#117 — watch for a v1.2 re-tag; `ENGINE_REF` accepts a SHA). `up` runs
their test suites as a gate before launch; `verify` is the four-stage gate
(health + served name, reasoning completion with per-request min_p,
sampler-enforced tool-call round-trip, soft image stage).

**Prereqs the recipe preflights:** `nvcc` CUDA ≥13 on the Spark (DGX OS often
ships the runtime only), driver ≥R580, ≤15 GiB already in use on the GPU
(~87 GiB resident — one engine per Spark, full stop), ~70 GiB disk (their
downloader has a low-RAM guard; `start.sh` auto-downloads the ~59 GiB
checkpoint when incomplete). Keyless bind by default — set `API_KEY` in the
environment before exposing beyond localhost.

**Concurrency & context (the agentic-session math):** slots cap how many
sessions run at once (default 8 = the verified aggregate cell; `--slots` to
32, partial-spec drafting caps at 28); the shared paged KV pool caps total
context tokens across sessions — **pool = slots × ctx tokens at 5,940 B/token
(528 B FP8 sparse-MQA KV + 132 B FP8 DSA indexer, 9 layers), 256 tokens/page
at 1.4502 MiB/page**: 6.29M tokens = 34.8 GiB at the 768K default (the 512K
verified cell: 4.19M = 23.20 GiB — eight 512K sessions, or many shorter; COW
prefix sharing fits shorter sessions without extra pages). `--ctx 1048576` is kernel-verified (the engine README lists
Nano TP=1 ctx "up to 1M") but above the 768K default envelope — pair it
with slots so the pool stays inside budget: **4 slots × 1M = 23.2 GiB (the
old 512K-cell pool — less memory than the 768K default, concurrency 8→4);
6 slots × 1M = 34.8 GiB (same as the 768K default, ~20 GiB headroom left);
8 slots × 1M = 46.4 GiB → ~9 GiB headroom, below the 12 GiB OS floor —
don't.** Gate the first 1M run with a long needle (the engine's own
verification used 858K, on TP=2) and watch `pool` + `free -g` under load; a
full 1M prefill is ~3.5 min TTFT at v1.1 speeds. Prefix caching is ON by
default (v1.04, `NC_DIRECT_PREFIX_CACHE=1`) and OpenAI usage reports
`prompt_tokens_details.cached_tokens` natively — LiteLLM cache-read counting
works with **no flag**; the Anthropic-compatible `/v1/messages` endpoint
reports `cache_read_input_tokens`. v1.03/v1.04 also add sampler-enforced
`tool_choice` (invalid tool JSON → HTTP 502), OpenAI `stop` sequences, and
**thinking-off direct answers** (`reasoning_effort: "none"`). Topology: one
Spark = one instance; **two Sparks = two replicas behind LiteLLM**. (The
engine repo now ships a Nano **TP=2 preview** — `start-nano-tp2.sh`, 1M × 16
slots, 10.49M-token pool at 58.01 GiB/rank, ~91–93 GiB resident/rank, 858K
needle verified — but its changelog section is "Unreleased" and it needs
ConnectX-7 RDMA + NFSv4.2 between the boxes: preview-grade, not this
recipe's topology.)

**Sampling:** temperature 1.0, top_p 1.0, **min_p 0.005 per request** (raw
JSON field; OpenAI SDKs use `extra_body={"min_p": 0.005}`). `reasoning_effort`
∈ low / high (default) / max — plus "none" since v1.04. Server-side knobs
via `--env`: `NC_DEFAULT_REASONING_EFFORT`, `NC_THINKING_BUDGET`,
`NC_DEFAULT_MAX_TOKENS`, `NC_MAX_OUTPUT_TOKENS`. MTP=3 on by default
(measured faster than 4 on GB10); `--mtp-steps 0` disables it (and the
PCA-256 draft-head sidecar).

**Community alternatives** (none vendor-verified for this repo):
- **tonyd2wild/Mistral5-NemoChonk-Nano-DGX-Spark** — Mistral's vLLM fork +
  SM121 patches; the only public route with a 1,048,575-token prompt pass on
  one Spark; E32 online-INT4 variant: 71.5 tok/s 1-user / 90.8 aggregate
  4-user (MTP3), 5.1–5.4M-token KV pool at GMU 0.75, passes 523K needles —
  but E32 trades quality (94.53% top-1 agreement vs stock; KL 0.02775), and
  it needs `--mm-encoder-attn-backend TORCH_SDPA` on driver R580. Stock
  weights on GB10: 29.3 tok/s 1-user, 51.2 aggregate 4-user.
- **sojufx** NVFP4 repack (~66.2 GB) — explicitly NOT bit-exact vs stock.
- **llama.cpp**: arch + MTP PRs merged, official `ggml-org` MXFP4 GGUF
  (~59.9 GB) — but "not run on a Spark yet"; unverified on GB10.
- **Ecosystem growth since this recipe was written** (2026-12-29→31, none
  re-measured or audited here): **chonk.cpp** (401★ — single-GPU CUDA &
  Vulkan sparse-MoE, 95B–754B GGUF), **seppia** (1,377★ — bare-metal
  C++20/CUDA for Qwen4-35B + NemoChonk Nano), **extensa** (445★ — local-AI
  engine/coding stack), **vLLM-Moet** (601★ — bare-metal Blackwell stacks),
  and a refreshed **sojufx NVFP4** Spark repo claiming ~91 tok/s. The engine
  pin stays the only path this recipe vouches for.

**Caveats:** v1.1 is gate-blocked on GB10 field hardware (2027-01-01: repeated
GDP-suite kernel faults on luna, driver 580.196.11; run-test.log preserved for
an upstream report) — the default pin is v1.04 until an upstream fix or a v1.2
re-tag. v1.1 is also days old (~154 stars as of 2027-01-01); the GB10
numbers above are the author's self-reported sparkDash/kernel-suite
measurements, not re-measured here; from-scratch CUDA with no community
audit yet; 17-minute cold starts are normal (quantization + W2 repack). This
recipe has not been exercised against live hardware from this repo — the
gates are the test suite at `up` and `verify` after. License: Mistral 5
Ecosystem Open-Weight License (modified MIT; MaaS businesses or >$1B-revenue
orgs need a separate agreement); engine code Apache-2.0.

## Google Colab GPU runtime (cloud — the first non-Spark recipe)

`recipes/deploy-colab.sh` rents an ephemeral **Google Colab GPU** and serves an
open-weight model on it with vLLM (OpenAI-compatible API) — headless, from the
terminal, via the official `google-colab-cli`. Model and GPU are configurable;
everything credential-shaped stays on the host machine (the CLI's OAuth token
cache / ADC / OAuth client config file) — the repo holds commands, never
secrets.

```bash
make up-colab                                          # G4 (RTX PRO 6000, 96 GB) + Qwen/Qwen3-32B
make up-colab ARGS="--gpu H100 --ctx 65536"
make up-colab ARGS="--gpu L4 --model Qwen/Qwen3-8B --forward"  # + SSH tunnel to :8000
make verify-colab                                      # 4-stage gate: GPU, served name, completion, billing
make down-colab                                        # stop the session — halts billing
```

**One-time host setup** (none of it lives in the repo):

1. `uv tool install google-colab-cli` (Linux/macOS only).
2. Auth — pick one: the CLI's OAuth2 browser flow on first use (token caches
   host-side); or ADC — `gcloud auth application-default login --scopes=openid,https://www.googleapis.com/auth/cloud-platform,https://www.googleapis.com/auth/userinfo.email,https://www.googleapis.com/auth/colaboratory`
   plus `export COLAB_AUTH=*** or
   `export COLAB_OAUTH_CONFIG=/path/to/public-client.json`.
3. An ed25519 or ecdsa SSH key in `~/.ssh` — Colab's SSH bridge rejects
   ssh-rsa — or `export COLAB_SSH_KEY=/path/to/key`.

**The plan math.** Google AI Ultra 5x ($99.99/mo) bundles 2,000 Colab compute
units/mo (90-day rollover, FIFO) + $40/mo Google Cloud credits; AI Pro
($19.99) bundles 200; standalone Colab Pro+ ($49.99) 500. Burn rates
(community-measured, Flavio Copes 2026-12; Google adjusts them over time):

| GPU (Colab name) | VRAM | CU/hr | hours per 2,000 CU |
|---|---|---|---|
| T4 | 16 GB | ~1.5–2.0 | ~1,000–1,300 |
| L4 | 24 GB | ~3.0–4.8 | ~415–665 |
| G4 = RTX PRO 6000 | 96 GB | ~9–11 | ~180–220 |
| A100 | 40/80 GB | ~10.5–15 | ~130–190 |
| H100 | 80 GB | ~18 | ~110 |

**Caveats that bite:** 24 h max session, and idle VMs keep billing until the
cap or `down` (background execution survives closing the laptop — that is a
billing feature, not a free lunch); `/content` is ephemeral, so a recycled VM
re-downloads weights (`--drive-cache` keeps the HF cache on Google Drive
across sessions); G4/H100 come from a shared pool — a peak-demand
`FAILED_PRECONDITION` from `colab new` is normal, retry or pick another GPU;
google-colab-cli 0.8.1 lists T4/L4/G4/H100/A100 only — H200 appears in some
Colab UIs but not the CLI yet (unknown `--gpu` values pass through with a
warning; the CLI/API is authoritative); Colab's ToS bans reselling API access
or hosting public endpoints from these VMs even on paid tiers — private use
only.

**Provenance:** the command sequence follows the official google-colab-cli
README (v0.8.1, 2026-12) and the Colab v1beta API docs (runtimes.create /
`--proxy-mode` bridge). Not yet exercised against a live runtime at commit
time — the first `up` is the verification, and `verify` is the gate.

## Contributing recipes

Deployment scripts for AI models that go on the DGX Sparks belong in this repo — as long as they contain no private or sensitive data (no credentials, hosts with real IPs/accounts, internal paths or logs). New recipes: **one file in `recipes/` per model** with a shared CLI interface (`up`/`down`/`status`/`verify`/`diag`/`pool` + `--dry-run` + `--wait`, env overrides for port/memfrac/ctx/image), wire it into the `Makefile` the same way `deploy-inkling.sh` is, and add a `tests/` smoke check.

## Quick start

```bash
scp recipes/deploy-inkling.sh adam@sol.local:~/
ssh adam@sol.local 'chmod +x ~/deploy-inkling.sh && ~/deploy-inkling.sh up --profile agents --dry-run'
```

**Profiles:** `default` (262K @ 0.45), `long` (475K @ 0.55), `max` (1M @ 0.68),
`agents` (360K @ 0.85, graph bs 16, cap 8, DSpark on). See `./deploy-inkling.sh --help`.

## Overlay profile (knapcio's SGLang speed overlays)

```bash
./deploy-inkling.sh up --overlay              # DSpark + the overlay stack (pinned image, page 128, packed KV)
./deploy-inkling.sh up --overlay --dflash     # DFlash2 drafter + the same overlay stack (TP1)
./deploy-inkling.sh up --overlay --no-kv12s   # overlay stack, stock BF16 KV store
./deploy-inkling.sh up --overlay --no-dspark  # overlay stack without speculative decoding
```

`--overlay` mounts the [knapcio SGLang speed overlays](https://github.com/knapcio/Inkling-2-Mini-1x-DGX-Spark)
(24 import-time packages, MIT) into the container and sets their env switches:
verify-width cap with dead-row expert skip, block verification, pico 12-bit BF16
GEMVs and certified greedy heads, GB10 MoE tile tables, packed 12-bit global KV
store, fused relative-bias prefill attention
with glue fusion / loop-bank hoist / sliding-window prologue / sink gate,
split-KV verify attention, NVFP4 scale codes, padding-row expert skip, and on the
DFlash2 profile, prefix-tail / snapshots / prompt-copy agent levers and drafter
byte cuts. Measured upstream (two Sparks): speedbench c1 40.6 → 55.8 tok/s
(DSpark) and → 73.4 tok/s (DFlash2), cold prefill +15-25 %, global KV pool
~2.1M (DSpark, 0.89) to ~2.4M (DFlash2, 0.88) tokens.

Notes:

- The overlay only supports single-node TP=1 (no `--role`/`--tp`). Multimodal
  is untested with the overlay — prefer `--text-only`. The image is pinned to
  knapcio's digest — the overlays refuse to load on a mismatched image (fail
  closed at start-up).
- `--memfrac` / `--graph-bs` / `--max-running-requests` / `--page` / `--image`
  (and `--no-kv12s`) override the overlay defaults (page 128, mem-fraction
  0.89, graph bs 48, max-running 48).
- The overlay code is not bundled in this repo. On first start it is fetched
  from knapcio's repository pinned by commit (`OVERLAY_COMMIT`, default
  `426bc928f...`) into `$CACHE/overlay`; override with `OVERLAY_DIR` / `git clone`.
- Under `--overlay`, `--dflash` requires the pinned incoai DFlash2 drafter
  (three files, sha256-checked) at `$CACHE/Inkling-2-Mini-DFlash2` — fetched
  automatically at start-up. Gate on a deterministic completion before
  trusting either profile in production.
- This path has **not** been re-measured in this repo; upstream numbers are
  from two Sparks' own runs. Tune on your hardware.

## DFlash 2 (optional, opt-in)

```bash
./deploy-inkling.sh up --dflash
```

Third-party drafter (`incoai/Inkling-2-Mini-DFlash2`, 0.5B BF16, Apache-2.0),
with an SGLang compatibility patch applied in-container at launch. Published
numbers are [H200-only](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2);
**not verified on GB10**. TP1 only. Gate on a deterministic completion before
trusting it in production. Requires outbound network at startup (draft model
download + patch fetch) and refuses to start below a 12 GiB headroom.

## Notes

- GB10 uses unified memory shared with the OS — bumping `--memfrac` and any
  other knob in the same restart is the documented path to an OOM-killed
  Spark. Change one value per restart and re-check `free -g`.
- `--kv-cache-dtype fp8_e4m3` is rejected by FA4 SM120 on this model — left
  as an explicit experiment, not a default.
