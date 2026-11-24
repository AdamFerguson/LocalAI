# LocalAI

Recipes for running open-weights models locally on commodity hardware (GB10 /
DGX Spark, Apple silicon). No credentials, no private data — recipes and
experiment notes only.

## recipes/

| Script | What it does |
|--------|--------------|
| `deploy-inkling.sh` | Serve Thinking Machines' Inkling-2-Mini (looped MoE) on a DGX Spark with SGLang: single-replica TP=1 topology, tuned page-size, MoE fusion, optional DSpark or DFlash 2 speculative decoding. |

## Contributing recipes

Deployment scripts for AI models that go on the DGX Sparks belong in this repo — as long as they contain no private or sensitive data (no credentials, hosts with real IPs/accounts, internal paths or logs).

## Quick start

```bash
scp recipes/deploy-inkling.sh adam@sol.local:~/
ssh adam@sol.local 'chmod +x ~/deploy-inkling.sh && ~/deploy-inkling.sh up --profile agents --dry-run'
```

**Profiles:** `default` (262K @ 0.45), `long` (475K @ 0.55), `max` (1M @ 0.68),
`agents` (360K @ 0.85, graph bs 16, cap 8, DSpark on). See `./deploy-inkling.sh --help`.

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
