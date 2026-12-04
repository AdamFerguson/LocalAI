# Common commands for the LocalAI recipes.
#
#   make up            start the tuned (measured-default) profile
#   make up-agents     tuned profile, heavy multi-session (360K, 0.85, graph bs 16, cap 8)
#   make up-overlay    overlay profile (page 128, packed KV, DSpark, static pools)
#   make up-dflash     overlay profile with the third-party DFlash2 drafter
#   make up-overlay-agents   overlay + DFlash2, agents-like (360K, 0.85, graph bs 16, cap 8)
#   make stop/logs/status/diag/verify/pool   lifecycle + health checks
#   make test          syntax + dry-run + fake-docker smoke tests (no GPU needed)
#
# ARGS is forwarded to the recipe:
#   make up-dflash ARGS="--wait 120"
RECIPE := recipes/deploy-inkling.sh

.PHONY: help up up-agents up-overlay up-dflash up-overlay-agents dry-run status verify logs stop diag pool test

help: ## list available targets
	@grep -E '^[a-zA-Z0-9_-]+:.*?## ' $(MAKEFILE_LIST) | sort | awk -F':.*## ' '{printf "  %-14s %s\n", $$1, $$2}'

up: ## start the tuned profile (measured defaults)
	@./$(RECIPE) up $(ARGS)

up-agents: ## tuned profile, agents (360K ctx, 0.85, graph bs 16, cap 8)
	@./$(RECIPE) up --profile agents $(ARGS)

up-overlay: ## overlay profile: page 128 + packed KV + target kernels, DSpark by default
	@./$(RECIPE) up --overlay $(ARGS)

up-dflash: ## overlay profile with the incoai DFlash2 drafter (opt-in, third-party)
	@./$(RECIPE) up --overlay --dflash $(ARGS)

up-overlay-agents: ## overlay + DFlash2, agents-like (360K, 0.85, graph bs 16, cap 8)
	@./$(RECIPE) up --overlay --dflash --ctx 360000 --graph-bs 16 --max-running-requests 8 $(ARGS)

dry-run: ## print the exact container command for the tuned profile (no start)
	@./$(RECIPE) up --dry-run $(ARGS)

status: ## container status (name, running, readiness)
	@./$(RECIPE) status

verify: ## fixed temperature-0 completion sanity check
	@./$(RECIPE) verify

logs: ## follow the server log
	@./$(RECIPE) logs

stop: ## stop and remove the container
	@./$(RECIPE) down

diag: ## full picture: container, logs, pool
	@./$(RECIPE) diag

pool: ## print the KV pool size (and single-session context)
	@./$(RECIPE) pool

test: ## run syntax + dry-run + fake-docker smoke tests
	bash tests/smoke.sh
	bash tests/smoke-lingsante.sh
	bash tests/smoke-qwen4.sh

.PHONY: help up-lingsante dry-run-lingsante status-lingsante verify-lingsante stop-lingsante logs-lingsante diag-lingsante pool-lingsante

LINGSANTE := recipes/deploy-lingsante.sh

up-lingsante: ## REXL3 single-Spark profile (see the script's header for why the vendor path refuses)
	@./$(LINGSANTE) up $(ARGS)

dry-run-lingsante: ## print the would-be container command for the REXL3 profile (no start)
	@./$(LINGSANTE) up --dry-run $(ARGS)

status-lingsante: ## container status (name, running, readiness)
	@./$(LINGSANTE) status

verify-lingsante: ## fixed temperature-0 completion sanity check
	@./$(LINGSANTE) verify

logs-lingsante: ## follow the server log
	@./$(LINGSANTE) logs

stop-lingsante: ## stop and remove the container
	@./$(LINGSANTE) down

diag-lingsante: ## full picture: container, logs, pool
	@./$(LINGSANTE) diag

pool-lingsante: ## print the engine-reported context / KV pool
	@./$(LINGSANTE) pool

# ── Qwen4-35B-A3B recipe ────────────────────────────────────────────────────

QWEN4 := recipes/deploy-qwen4.sh

.PHONY: up-qwen4 dry-run-qwen4 status-qwen4 verify-qwen4 stop-qwen4 logs-qwen4 diag-qwen4 pool-qwen4

up-qwen4: ## Qwen4-35B-A3B (NVFP4 + MTP) on a Spark — see the script's header
	@./$(QWEN4) up $(ARGS)

dry-run-qwen4: ## print the would-be container command for the Qwen4 profile (no start)
	@./$(QWEN4) up --dry-run $(ARGS)

status-qwen4: ## container status (name, running, readiness)
	@./$(QWEN4) status

verify-qwen4: ## fixed temperature-0 completion sanity check
	@./$(QWEN4) verify

stop-qwen4: ## stop and remove the container
	@./$(QWEN4) down

logs-qwen4: ## follow the server log
	@./$(QWEN4) logs

diag-qwen4: ## full picture: container, logs, pool
	@./$(QWEN4) diag

pool-qwen4: ## print the engine-reported context / KV pool
	@./$(QWEN4) pool

.DEFAULT_GOAL := help
