# OpenShell — harness-agnostic sandbox setup

Run Claude Code, OpenAI Codex, Pi, and agy inside NVIDIA OpenShell's
kernel-enforced sandbox — one install, one image, one wrapper per machine.
Hermes is intentionally absent (see below).

**Contents:**

| File | Purpose |
|------|---------|
| `install.sh` | One-time per-machine setup (install, Docker Desktop fix, linger) |
| `build-image.sh` + `harnesses.Dockerfile` | Build the shared `harness-base:local` image |
| `setup-providers.sh` | Import + create provider profiles (credentials read from env) |
| `launch.sh` | The single per-harness entrypoint (`hbox`-style wrapper) |
| `providers/*.yaml` | Provider profiles. `openrouter.yaml` matches NVIDIA's tutorial; `anthropic.yaml`/`openai.yaml` follow the same pattern; `google-gemini.yaml` is an **unverified template for agy** |
| `README.md` | This file |

Hard constraints (from the OpenShell model — not fixable in this repo):
OpenShell enforces policy per-sandbox. The parts that **must** be per-harness
are the `binaries` allowlist (the real executable path, not a symlink) and
the provider name in `launch.sh`. Everything else — installer, gateway,
image, image toolchain, providers, scripts — is per-machine, once.

## Prerequisites

- **macOS** (Apple Silicon): Docker Desktop >= 4.x + Homebrew.
- **Linux** (Debian/Ubuntu, x86_64 or aarch64): Docker Engine >= 28.0 or Podman >= 5.x.
- Windows: not supported (WSL2+Docker and native Windows/MXC are experimental).

## Install (once per machine)

```bash
bash openshell/install.sh --write
# or, to see what it would do:
bash openshell/install.sh --dry-run
```

This runs NVIDIA's upstream installer, then verifies `openshell status`.

- On **macOS**: also applies the Docker Desktop `grpc_endpoint` fix
  (NVIDIA#3880): the supervisor container cannot reach the gateway on
  `127.0.0.1` under Docker Desktop, so the gateway must publish on
  `host.docker.internal:17670`. The `--write` flag appends
  `[openshell.drivers.docker] grpc_endpoint = ...` to
  `~/.config/openshell/gateway.toml` if it is missing. Then:
  `brew services restart openshell`.
- On **Linux**: enables `linger` for the user so the gateway service survives
  logout (`sudo loginctl enable-linger <user>`) and prints status/journal
  commands.

## Build the harness image (once per machine)

```bash
bash openshell/build-image.sh
bash openshell/build-image.sh --dry-run
```

Builds `harness-base:local` — a pinned Node/Python base with Claude Code,
Codex, and Pi installed (versions overridable via `CLAUDE_CODE_VERSION`,
`CODEX_VERSION`, `PI_VERSION` env vars or `--build-arg`s). Also pre-installs
`fd` and `ripgrep`, which Pi downloads at first use otherwise (blocked by the
default network policy), and sets `PI_CODING_AGENT_DIR=/tmp/pi-agent` (the
sandbox's only default writable path).

- **agy** is not installed in the image. There is no official agy container
  image and no documented in-image install path. To add it, append a layer to
  `harnesses.Dockerfile` (see the commented AGY section in that file), then
  update `providers/google-gemini.yaml` to the real binary path and re-run
  `build-image.sh`.
- **hermes** is not installed. Use NVIDIA NemoClaw instead (see below).

## Create providers (once per machine)

```bash
export ANTHROPIC_API_KEY=***   # shell env only; never committed
export OPENAI_API_KEY=***
export OPENROUTER_API_KEY=***
bash openshell/setup-providers.sh
```

Imports each profile and creates the provider. The key is stored by the
gateway and injected only at approved endpoints; agents never see the raw
credential.

- **Claude Code** — prefer `ANTHROPIC_API_KEY`. Subscription login leaves the
  token inside the sandbox where the agent can read it (same class of trust
  decision as mounting `~`). Use the API key path for anything besides your
  own machine.
- **Codex** — `OPENAI_API_KEY`.
- **Pi** — `OPENROUTER_API_KEY` (or another provider profile).

agy / hermes are skipped on purpose (see below).

## Launch a harness

```bash
bash openshell/launch.sh claude                  # non-interactive
bash openshell/launch.sh codex
bash openshell/launch.sh pi
bash openshell/launch.sh agy                     # custom, unverified

bash openshell/launch.sh --dry-run claude        # print the command
bash openshell/launch.sh --upload pi             # copy cwd -> /workspace first
bash openshell/launch.sh --name my-sandbox claude --prompt "fix the bug"
```

Notes:

- `--upload` cannot be combined with a trailing command in OpenShell, so
  `--upload` drops you into the sandbox shell; run `pi` / `claude` / `codex`
  / `agy` from there.
- Provider per harness: `claude -> anthropic`, `codex -> openai`,
  `pi -> openrouter`, `agy -> google` (custom).
- The sandbox starts empty; the upload flag is for sharing your project.
- Policy is per-agent and is the one place a per-harness tweak is unavoidable:
  the first run will deny unexpected requests; use `openshell logs <name>
  --source sandbox` to read the program/host/port, let the policy advisor
  propose a narrow rule (`openshell rule get <name> --status pending`,
  `openshell rule approve ...`), and do not widen the profile to wildcard
  hosts just to make the agent happy. `openshell-prover check --boundary
  base.yaml new.yaml` validates a proposed policy before applying it.

## hermes — use NemoClaw, not ad-hoc

There is no out-of-the-box OpenShell path for hermes. The supported route is
NVIDIA NemoClaw, which installs Hermes with OpenShell as a managed deployment:

- Docs: <https://docs.nvidia.com/nemoclaw/user-guide/hermes/get-started/quickstart>
- CLI: `nemohermes` (Hermes pre-selected)
- It manages the sandbox build, the inference provider, snapshots/backups,
  the gateway, and registration with OpenShell — materially more moving
  parts than the other harnesses.

The community reference for a raw build is
<https://github.com/TheAiSingularity/hermesclaw> (sandboxed Hermes + full
memory/gateway stack). Not covered by the scripts in this repo.

## agy — custom, unverified

`agy` (Antigravity CLI) is a Google binary with no official provider profile.
This repo ships a **template** (`providers/google-gemini.yaml`) based on the
official `openrouter.yaml` pattern. Verify:

- the endpoint hit (`generativelanguage.googleapis.com` when
  `modelProvider=gemini`; for Gemini Enterprise/ADC, likely
  `aiplatform.googleapis.com`), via the same `openshell logs` flow;
- the binary path in the sandbox (`--output ...` from `harnesses.Dockerfile`);
- the key style — `GEMINI_API_KEY` is the documented headless path
  (`modelProvider=gemini` in `~/.gemini/antigravity-cli/settings.json`).

Keyring sign-in and Google subscription login leave the session inside the
sandbox; prefer the API key path for anything you care about.

## Known gotchas

- **Docker Desktop (macOS)**: without the `grpc_endpoint` fix, the supervisor
  container can't reach the gateway. `install.sh --write` applies it.
- **policy paths**: allowlists must name the real executable, not the
  convenience symlink. Check with `openshell logs claude --source sandbox`.
- **/tmp**: Pi needs `PI_CODING_AGENT_DIR=/tmp/pi-agent` (sandbox-writable);
  Claude Code writes session/state files — same class, so point it at a
  sandbox-writable dir if it fails. Set `CLAUDECODE=...` / equivalent env in
  the sandbox command, not here.
- **macOS enforcement** happens inside Docker Desktop's Linux VM, not the host.
- **Windows** is out of scope: native Windows (MXC) is experimental; WSL2 is experimental.
- **Never commit credentials**. All scripts read keys from the environment;
  none persist them. `providers/*.yaml` carry names and hosts, never keys.

## Test

```bash
bash tests/smoke-openshell.sh
# or from the repo root:
make openshell-test
```

Hermetic (no openshell binary, no docker, no network) — syntax, dry-run
assertions, and `--dry-run` installs.
