# LocalAI

Recipes for running open-weights models locally on commodity hardware (GB10 /
DGX Spark, Apple silicon). No credentials, no private data — recipes and
experiment notes only.

## recipes/

| Script | What it does |
|--------|--------------|
| `deploy-inkling.sh` | Serve Thinking Machines' Inkling-2-Mini (looped MoE) on a DGX Spark with SGLang: single-replica TP=1 topology, tuned page-size, MoE fusion, optional DSpark or DFlash 2 speculative decoding. |
| `deploy-lingsante.sh` | Research recipe for InclusionAI's LingSante-3.1-flash (560B MoE, 25B active, medical) on a 2× DGX Spark setup: refuses the vendor MXFP4 path that cannot fit, serves the one viable single-Spark profile (vcruz305 SAGE REXL3 1.51 bpw pack, ~106 GiB resident), and is honest about what is and is not proven. |
| `deploy-qwen4.sh` | Qwen4-35B-A3B (Qwen's hybrid GDN + QSA MoE, 1M context) on a DGX Spark via SGLang: the vendor DGX Spark cells (NVFP4+MTP default, optional FP8 official, optional BF16 max-fidelity; gated opt-in DFlash2), explicit `--max-running-requests`, honest caveats. |

## Makefile

The root `Makefile` is generated from a single pattern per verb — the shared
recipe CLI — so adding a recipe is one line in the `RECIPES` list (or nothing:
`recipes/deploy-<name>.sh` is all that's needed).

**Generic recipe targets** (one per recipe × verb — `up-<recipe>`,
`dry-run-<recipe>`, `status-<recipe>`, `verify-<recipe>`, `logs-<recipe>`,
`stop-<recipe>`, `diag-<recipe>`, `pool-<recipe>`). Recipes: `inkling`,
`lingsante`, `qwen4`.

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
**not in an SGLang release yet** — the supported path is the
`lmsysorg/sglang:qwen4` docker image (see the SGLang cookbook, Deployment
section). The recipe serves it on a single Spark, TP=1, using the vendor DGX
Spark cells.

```bash
./recipes/deploy-qwen4.sh up                   # NVFP4 + MTP (default; vendor DGX Spark cell)
./recipes/deploy-qwen4.sh up --checkpoint fp8  # FP8 + MTP (official checkpoint, more headroom)
./recipes/deploy-qwen4.sh up --checkpoint bf16 # BF16 + MTP (max fidelity, file-backed PLE offload)
./recipes/deploy-qwen4.sh up --speculative none  # no speculative decoding
./recipes/deploy-qwen4.sh up --speculative dflash2 --image <custom-build> --ack-dflash2-taps
                                                # DFlash2 — opt-in, requires custom SGLang build
./recipes/deploy-qwen4.sh up --ctx 1048576     # full 1M window (opt-in; OOMs under concurrency)
./recipes/deploy-qwen4.sh up --mtp-steps 2     # MTP-2 (NEXTN 2/1/3) under heavy concurrency
./recipes/deploy-qwen4.sh up --env SGLANG_FOO=1  # extra container env (repeatable)
./recipes/deploy-qwen4.sh up --dry-run
```

The default emits the vendor DGX Spark `nvfp4 × mtp` cell (RadixArk repo,
`--no-ple-offload-embedding`, mem-fraction 0.85, NEXTN 3/1/4, FP8 QSA indexer,
FP8 KV cache (`--kv-dtype fp8_e4m3`, experimental — see KV dtype below),
FlashInfer GDN, BF16 mamba state, `qwen4` parsers) plus four stability pins
the vendor cells leave unset: `--context-length 524288` (512K — the top of
the measured working range on one Spark; the full 1M window OOMs under
concurrent long sessions),
`--max-total-tokens 2097152` (fixed KV pool — a ceiling; the real cap is the
mem-fraction budget, since `mem-fraction-static` is a fraction of memory *free
at startup* and the auto-sized pool swings wildly with box state),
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
  `--no-ple-offload-embedding` + mem-fraction 0.85 (~18 GB left on a dedicated 128 GB box; the vendor cell is 0.65 and 0.75 is the safer shared-box default — 0.85 measured ~3.6 GB free under load on luna) — is the smallest footprint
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
  (`radixark/sglang-day0-qwen4` at `e5465283`) — **not** the published
  `lmsysorg/sglang:qwen4` image; on it, startup dies during CUDA graph capture.
  (2) the draft runs BF16 KV (target KV falls back to BF16, not FP4).
  (3) the acceptance numbers are at **~40K context**, not full 1M. The script
  refuses the default image unless `--ack-dflash2-taps` is passed with an
  explicit custom `--image`; the draft pulls `RadixArk/Qwen4-35B-A3B-Dflash2`
  at runtime. RadixArk's own serving command disables the radix cache and
  caps context at 40960 — on the published-image default the script keeps both
  defaults, and you should gate on a deterministic completion first.
- **Cache settings: radix cache ON (default).** The vendor DGX Spark cells do
  not set `--max-total-tokens` and only tight 32 GB/16 GB cells disable radix
  cache or cap context. This recipe pins `--max-total-tokens 2097152` (a
  ceiling) and defaults `--context-length` to 524288 (measured on a single
  Spark: 512K-token inputs dropped free memory to ~5.9 GiB and 1M was not
  reachable — dev.classmethod). The engine reports its actual KV pool at
  startup; check that line before trusting concurrent sessions, and adjust
  `--memfrac`/`--ctx`/`--max-total-tokens` if you need more.
- **KV dtype: `--kv-dtype fp8_e4m3` by default (FP8 KV) — experimental on GB10.**
  QSA KV is the per-token memory cost, so FP8 packs ~2× the tokens per GB vs
  BF16 — the cheapest route to a bigger pool. Two honest caveats: (1) the
  RadixArk NVFP4 checkpoint may already declare `kv_cache_quant_algo: FP8`, in
  which case `auto` was already FP8 and pinning `fp8_e4m3` is a no-op — compare
  the startup log's KV dtype + pool size before/after; (2) on SM121 the QSA
  FP8-KV FlashInfer/trtllm decode route is excluded (sglang #36806), so it may
  fall back to paged-attention — correct, but decode tok/s can drop. Fall back
  with `--kv-dtype bf16` (lossless) or `auto`, and gate on `verify` after
  switching. Do NOT use `nvfp4` for KV — the recipe refuses it: an open sglang
  bug crashes Qwen4-35B-A3B under `--kv-cache-dtype nvfp4` during decode graph
  capture. The model's "native NVFP4" is the routed-expert WEIGHTS, not KV.
- **`--max-running-requests`: explicit 16 (default).** SGLang resets it to 48
  when MTP is on and the flag is omitted. Drop toward 4 on tight boxes (the
  32 GB RTX 5090 MTP cell uses 4). **16 slots reflect only the slot cap, not
  a 16-session allowance** — the KV pool is the real limit; see below.

**Max concurrency.** The KV pool (printed as `max_total_num_tokens` after
startup) is the binding constraint — the slot cap only decides admission.
With the defaults (pool pinned 2,097,152, ctx 524288) the pool holds **~4
max-length 512K sessions**; typical agent sessions use far less, so more fit,
and 16 slots of short requests (8–32K) fit comfortably. The pin is a ceiling —
the real cap is the mem-fraction budget, so trust the engine's reported
`max_total_num_tokens` over the pin. Sessions beyond the pool get rejected or
queue; that is the pool doing its job, not a bug. The default mem-fraction 0.85
is sized for a DEDICATED Spark (sol); on a box carrying other load it measured
only ~3.6 GB free under load (luna), so drop to 0.75 or lower there — the 12
GiB-headroom guard is the floor, not a comfort guarantee. Not the KV dtype for
a bigger pool (nvfp4 KV crashes this model). A single `--ctx 1048576` session
is a quiet-box experiment: measured OOM territory under real concurrency.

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

**Headroom on a Spark.** The vendor cell leaves ~45 GiB to the OS. Raising
mem-fraction grows the KV pool fastest toward the OS floor — the default here
is 0.85 (~18 GB left on a 128 GB box), tuned for a DEDICATED Spark running only
this model (how sol runs it). That is aggressive: on a box carrying other load,
0.85 measured only ~3.6 GB free under load (luna, Model 109.4 GB / System
9.9 GB), so drop to 0.75 (~25 GB uncommitted) or the vendor 0.65 there. The
script refuses anything below 12 GiB headroom, but the guard is optimistic —
check `free -g` under load, not just the formula. The
`--max-running-requests 16` slot count is intentionally unchanged — raise
mem-fraction only to give the pool more room, not to buy more concurrent
full-context sessions.

`make test` runs the hermetic smoke checks (no GPU/docker). Recipe is **not
re-measured in this repo** — gate on a deterministic completion before
trusting in production.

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
