# LocalAI

Recipes for running open-weights models locally on commodity hardware (GB10 /
DGX Spark, Apple silicon). No credentials, no private data — recipes and
experiment notes only.

## recipes/

| Script | What it does |
|--------|--------------|
| `deploy-inkling.sh` | Serve Thinking Machines' Inkling-2-Mini (looped MoE) on a DGX Spark with SGLang: single-replica TP=1 topology, tuned page-size, MoE fusion, optional DSpark or DFlash 2 speculative decoding. |
| `deploy-lingsante.sh` | Research recipe for InclusionAI's LingSante-3.1-flash (560B MoE, 25B active, medical) on a 2× DGX Spark setup: refuses the vendor MXFP4 path that cannot fit, serves the one viable single-Spark profile (vcruz305 SAGE REXL3 1.51 bpw pack, ~106 GiB resident), and is honest about what is and is not proven. |
| `deploy-qwen4.sh` | Qwen4-35B-A3B (Qwen's hybrid GDN + QSA MoE, 1M context) on a DGX Spark via SGLang: vendor DGX Spark recipe (FP8 default, optional BF16 file-backed PLE offload, optional third-party NVFP4), MTP speculative decoding, honest caveats. |

## Makefile

The root `Makefile` wraps the recipe for the common commands — `make up`,
`make up-agents`, `make up-overlay`, `make up-dflash`, `make up-overlay-agents`,
`make dry-run`, `make status`, `make verify`, `make logs`, `make stop`,
`make test`. `ARGS` is forwarded, so:

```bash
make up-overlay-agents                      # the agents-like overlay+DFlash2 command (360K, 0.85, bs 16, cap 8)
make up-overlay ARGS="--wait 120"
```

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
./recipes/deploy-qwen4.sh up                   # FP8 + MTP (default)
./recipes/deploy-qwen4.sh up --checkpoint bf16 # BF16 + file-backed PLE offload
./recipes/deploy-qwen4.sh up --checkpoint nvfp4  # third-party NVFP4 checkpoint
./recipes/deploy-qwen4.sh up --speculative none  # no speculative decoding
./recipes/deploy-qwen4.sh up --dry-run
```

**Checkpoints** (separate repos, switch with `--checkpoint`):
- `fp8` (default): `Qwen/Qwen4-35B-A3B-FP8`, ~56 GiB incl. PLE — PLE stays in
  unified memory, mem-fraction 0.60.
- `bf16`: `Qwen/Qwen4-35B-A3B`, ~106 GiB incl. ~38 GiB PLE — file-backed PLE
  offload (`--ple-offload-backend file`, ~8 GiB resident-set cap) + mem-fraction
  0.70. Vendor-documented but **not re-measured in this repo**; prefer FP8.
- `nvfp4`: `RadixArk/Qwen4-35B-A3B-NVFP4` (third-party), ~44 GiB incl. PLE —
  `--no-ple-offload-embedding` + mem-fraction 0.65. Third-party, unverified here.

**Spec:** default MTP via NEXTN `3/1/4` (in-checkpoint head). SGLang resets
`--max-running-requests` to 48 with MTP when the flag is unset, so the recipe
always passes an explicit value (default 16; override with
`--max-running-requests`). `--speculative none` drops speculative decoding.
DFlash2 (`RadixArk/Qwen4-35B-A3B-Dflash2`, block_size=8) is documented in the
cookbook but deliberately not wired in — gate it on a deterministic completion
before trusting it.

**Guardrails:** mem-fraction leaves ≥12 GiB of unified memory to the OS and ambient
services or the script refuses to start. Change one knob per restart; unified
memory is shared with the OS. First start downloads ~56 GiB (FP8) / ~106 GiB
(BF16) and compiles kernels — allow 20–40 minutes cold.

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
