# Rust acquisition backend: developer and CI entry points.
#
# Everything here is hardware-free: no target opens a Spinnaker system, touches
# a camera or the camera network interface, or connects to DataJoint. No target
# binds port 8000 (the production Python server).

SHELL := /bin/bash
ROOT := $(dir $(abspath $(lastword $(MAKEFILE_LIST))))
REPO := $(abspath $(ROOT)/..)

.DEFAULT_GOAL := help
.PHONY: help build test check check-quick graph clippy doc ffmpeg loom-check \
        precommit precommit-selftest guards-selftest install-hooks clean

help: ## List the targets
	@grep -hE '^[a-z-]+:.*## ' $(MAKEFILE_LIST) | sed -E 's/:.*## /\t/' | sort | \
		awk -F'\t' '{printf "  %-20s %s\n", $$1, $$2}'

build: ## Build the workspace with default features (no SDK, no GPU, no FFmpeg)
	cd $(ROOT) && cargo build --workspace --locked

test: ## cargo test --workspace with default features
	cd $(ROOT) && cargo test --workspace --locked

check: ## Full workspace check (graph, stubs, tests, pre-commit self-test, feature builds)
	$(ROOT)ci/check.sh

check-quick: ## Workspace check without the feature builds
	$(ROOT)ci/check.sh --quick

graph: ## Verify the crate graph against plan §4.1
	python3 $(ROOT)ci/check_workspace_graph.py

clippy: ## cargo clippy on all targets
	cd $(ROOT) && cargo clippy --workspace --all-targets --locked

doc: ## Build the API documentation
	cd $(ROOT) && cargo doc --workspace --no-deps --locked

ffmpeg: ## Build and link-test the encoder against the system FFmpeg 4.4 (sources env.sh)
	cd $(ROOT) && source ./env.sh && \
		cargo build --locked -p encoder --features ffmpeg-nvenc && \
		cargo test --locked -p encoder --features ffmpeg-nvenc ffmpeg_link

loom-check: ## Type-check acquisition-core with --cfg loom (in target/loom)
	cd $(ROOT) && RUSTFLAGS="--cfg loom" CARGO_TARGET_DIR="$${CARGO_TARGET_DIR:-$(ROOT)target}/loom" \
		cargo check --locked -p acquisition-core --lib

precommit: ## Run the pre-commit check on the files staged in the git index
	cd $(REPO) && $(ROOT)ci/pre_commit_check.sh

precommit-selftest: ## Self-test of the pre-commit check (scratch repository)
	$(ROOT)ci/pre_commit_check_selftest.sh

guards-selftest: ## Self-test of the Python no-DataJoint / no-hardware guards (WP09)
	$(ROOT)ci/guards_selftest.sh

install-hooks: ## Install the pre-commit hook (integrator, after D19 approves local commits)
	@hook="$$(cd $(REPO) && git rev-parse --git-path hooks)/pre-commit"; \
	case "$$hook" in /*) ;; *) hook="$(REPO)/$$hook" ;; esac; \
	if [ -e "$$hook" ]; then echo "install-hooks: $$hook already exists; not overwriting" >&2; exit 1; fi; \
	printf '#!/usr/bin/env bash\nexec "$$(git rev-parse --show-toplevel)/rust_acquisition/ci/pre_commit_check.sh"\n' > "$$hook"; \
	chmod +x "$$hook"; echo "installed $$hook"

clean: ## Remove the cargo target directory
	cd $(ROOT) && cargo clean
