# Common commands for the LocalAI recipes.
#
# Generic recipe subcommands (one per recipe, per verb):
#   up-<recipe>          start the recipe's default profile
#   dry-run-<recipe>     print the container command without starting it
#   status-<recipe>      container status (name, running, readiness)
#   verify-<recipe>      fixed temperature-0 completion sanity check
#   logs-<recipe>        follow the server log
#   stop-<recipe>        stop and remove the container
#   diag-<recipe>        full picture: container, logs, pool
#   pool-<recipe>        print the engine-reported context / KV pool
# Recipes: inkling (measured defaults), lingsante, qwen4, nemotron-decision, muse-glimmer, cascade3, nemochonk-nano, nemochonk-engine, colab (Google Colab cloud GPU).
# ARGS is forwarded: make up-qwen4 ARGS="--wait 120"
#
# Inkling special profiles stay explicit below.

RECIPES := inkling lingsante qwen4 nemotron-decision muse-glimmer cascade3 nemochonk-nano nemochonk-engine colab

# ── generic lifecycle targets (pattern rules) ─────────────────────
.PHONY: up-% dry-run-% status-% verify-% logs-% stop-% diag-% pool-%

up-%:
	@./recipes/deploy-$*.sh up $(ARGS)

dry-run-%:
	@./recipes/deploy-$*.sh up --dry-run $(ARGS)

status-%:
	@./recipes/deploy-$*.sh status $(ARGS)

verify-%:
	@./recipes/deploy-$*.sh verify $(ARGS)

logs-%:
	@./recipes/deploy-$*.sh logs $(ARGS)

stop-%:
	@./recipes/deploy-$*.sh down $(ARGS)

diag-%:
	@./recipes/deploy-$*.sh diag $(ARGS)

pool-%:
	@./recipes/deploy-$*.sh pool $(ARGS)

# ── inkling special profiles (explicit, take precedence over patterns) ──
.PHONY: up up-agents up-overlay up-dflash up-overlay-agents dry-run status verify logs stop diag pool

up: ## start the tuned recipe (measured defaults)
	@./recipes/deploy-inkling.sh up $(ARGS)

up-agents: ## inkling: heavy multi-session (360K, 0.85, graph bs 16, cap 8)
	@./recipes/deploy-inkling.sh up --profile agents $(ARGS)

up-overlay: ## inkling: overlay profile (page 128, packed KV, DSpark)
	@./recipes/deploy-inkling.sh up --overlay $(ARGS)

up-dflash: ## inkling: overlay profile with the incoai DFlash2 drafter (opt-in)
	@./recipes/deploy-inkling.sh up --overlay --dflash $(ARGS)

up-overlay-agents: ## inkling: overlay + DFlash2 (360K, 0.85, graph bs 16, cap 8)
	@./recipes/deploy-inkling.sh up --overlay --dflash --ctx 360000 --graph-bs 16 --max-running-requests 8 $(ARGS)

# unsuffixed inkling aliases keep working
dry-run: dry-run-inkling
status: status-inkling
verify: verify-inkling
logs: logs-inkling
stop: stop-inkling
diag: diag-inkling
pool: pool-inkling

test: ## run the hermetic smoke suites (no GPU needed)
	bash tests/smoke.sh
	bash tests/smoke-lingsante.sh
	bash tests/smoke-qwen4.sh
	bash tests/smoke-nemotron-decision.sh
	bash tests/smoke-decision.sh
	bash tests/smoke-muse-glimmer.sh
	bash tests/smoke-cascade3.sh
	bash tests/smoke-nemochonk-nano.sh
	bash tests/smoke-colab.sh
	bash tests/smoke-nemochonk-engine.sh

help: ## list available targets
	@echo "Generic recipe targets (one per recipe: $(RECIPES)):"; \
	 echo "  make <verb>-<recipe>  — up, dry-run, status, verify, logs, stop, diag, pool"; \
	 echo "  ARGS=\"--wait 120\" forwards extra flags, e.g. make up-qwen4 ARGS=\"--wait 120\""; \
	 echo; \
	 echo "Inkling special profiles:"; \
	 echo "  make up / make up-agents / make up-overlay / make up-dflash / make up-overlay-agents"; \
	 echo; \
	 echo "Other: make test (hermetic smoke suites)"

.DEFAULT_GOAL := help
