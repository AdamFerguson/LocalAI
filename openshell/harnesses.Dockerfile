# harnesses.Dockerfile — one OCI image carrying the coding harnesses.
#
# Shared across Claude Code, OpenAI Codex, and Pi so a sandbox is created
# with the same image and only the command after `--` changes.
# Pinned versions: build with --build-arg or export
#   CLAUDE_CODE_VERSION / CODEX_VERSION / PI_VERSION
#
# agy (Antigravity CLI) is intentionally absent: there is no official agy
# container image and no documented in-image install path. If you want it,
# add a layer — e.g.
#   RUN curl -fsSL <official-install-url> | bash && mv agy /usr/local/bin/agy
# then update the binaries list in the agy provider profile to match.
#
# hermes is NOT installed here. Run it through NVIDIA NemoClaw (`nemohermes`)
# which packages Hermes with OpenShell as a managed deployment.
# See openshell/README.md.

FROM node:24-bookworm-slim

ARG CLAUDE_CODE_VERSION=latest
ARG CODEX_VERSION=latest
ARG PI_VERSION=latest

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
       bash ca-certificates fd-find git ripgrep python3 \
    && ln -s /usr/bin/fdfind /usr/local/bin/fd \
    && rm -rf /var/lib/apt/lists/*

# Pi needs fd/ripgrep (preinstalled above) and a writable settings dir.
# PI_CODING_AGENT_DIR=/tmp is the only path the sandbox's default filesystem
# policy lets the agent write — see the Pi tutorial provider profile.
RUN npm install -g --ignore-scripts \
      "@anthropic-ai/claude-code@${CLAUDE_CODE_VERSION}" \
      "@openai/codex@${CODEX_VERSION}" \
      "@earendil-works/pi-coding-agent@${PI_VERSION}"

# Non-root, non-writable home: anything the agent needs to write must go in
# writable env dirs (e.g. PI_CODING_AGENT_DIR), not under /home.
RUN mkdir -p /workspace && chown node:node /workspace \
    && mkdir -p /tmp/pi-agent && chown node:node /tmp/pi-agent

USER node
WORKDIR /workspace

ENV PI_CODING_AGENT_DIR=/tmp/pi-agent
ENV CI=1

CMD ["bash"]
