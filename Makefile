SHELL := /bin/bash
.DEFAULT_GOAL := help

DEV_IMAGE := blood-onnx-dev
TOOLS_IMAGE := blood-onnx-tools
DOCS_IMAGE := blood-onnx-docs
UID := $(shell id -u)
GID := $(shell id -g)
DEV_ARGS := --rm --init --user $(UID):$(GID) --cap-drop ALL \
	--security-opt no-new-privileges -e HOME=/tmp -e UV_CACHE_DIR=/tmp/uv-cache \
	-v "$(CURDIR):/work" -w /work
OFFLINE_RUN := docker run $(DEV_ARGS) --network none $(DEV_IMAGE)
OFFLINE_BLOOD := $(OFFLINE_RUN) bash -ec 'cp -R "$$BLOOD_PKG_CACHE" /tmp/blood-pkgs; \
	export BLOOD_PKG_CACHE=/tmp/blood-pkgs; exec blood --frozen "$$@"' blood
FORECASTER_DIR ?= $(abspath ../../market-range-forecaster/model)
export FORECASTER_DIR

.PHONY: help dev-tools dev-image pkg-lock blood-lock dep build generate author-build model-example format lint test test-forecaster sec

help: ## List supported operations
	@awk 'BEGIN {FS = ":.*## "}; /^[a-zA-Z0-9_.-]+:.*## / {printf "%-20s %s\n", $$1, $$2}' $(MAKEFILE_LIST)

dev-tools: ## Build the pinned native toolchain
	docker build --target tools -f Dockerfile.dev -t $(TOOLS_IMAGE) .

pkg-lock: dev-tools ## Regenerate the Python verification lockfile
	docker run $(DEV_ARGS) $(TOOLS_IMAGE) uv lock

blood-lock: dev-tools ## Regenerate the Blood dependency lockfile
	docker run $(DEV_ARGS) $(TOOLS_IMAGE) blood pkg lock

dev-image: ## Build the pinned toolchain and verification environment
	docker build --target dev -f Dockerfile.dev -t $(DEV_IMAGE) . >&2

dep: dev-image ## Install pinned development dependencies in the image

build: dev-image ## Build the native CLI
	mkdir -p .build
	$(OFFLINE_BLOOD) build onnx_runner.main -o .build/onnx-runner >&2

generate: dev-image ## Regenerate Blood bindings from the vendored ONNX schema
	mkdir -p .build
	$(OFFLINE_BLOOD) build schema_codegen.main -o .build/onnx-schema-codegen
	$(OFFLINE_RUN) .build/onnx-schema-codegen blood_onnx/schema/onnx-ml.proto blood_onnx/src/wire/onnx.pb.blood

author-build: dev-image ## Build the ONNX authoring example
	mkdir -p .build
	$(OFFLINE_BLOOD) build author_example.main -o .build/onnx-author-example

model-example: author-build ## Write the MatMul and Add example to .build/matmul-add.onnx
	$(OFFLINE_RUN) .build/onnx-author-example .build/matmul-add.onnx

format: dev-image ## Format the C shim and Python verification code
	$(OFFLINE_RUN) clang-format -i blood_onnx/native/runner.c
	$(OFFLINE_RUN) ruff check --select I --fix tests
	$(OFFLINE_RUN) ruff format tests

lint: dev-image ## Check source, shell, and workflows
	$(OFFLINE_BLOOD) check
	$(OFFLINE_BLOOD) lint
	$(OFFLINE_RUN) cmp LICENSE blood_onnx/LICENSE
	$(OFFLINE_RUN) shellcheck scripts/version.sh
	$(OFFLINE_RUN) shfmt -d scripts/version.sh
	$(OFFLINE_RUN) actionlint .github/workflows/*.yml
	$(OFFLINE_RUN) clang-format --dry-run --Werror blood_onnx/native/runner.c
	$(OFFLINE_RUN) clang -std=c11 -Wall -Wextra -Wpedantic -Werror -fsyntax-only blood_onnx/native/runner.c
	$(OFFLINE_RUN) ruff check tests
	$(OFFLINE_RUN) ruff format --check tests
	$(OFFLINE_RUN) mypy tests
	$(OFFLINE_RUN) node /opt/pyright/index.js --pythonpath /opt/test-venv/bin/python tests

test: build author-build ## Verify model authoring and cross-runtime inference
	$(OFFLINE_BLOOD) test blood_onnx/src/author_tests.blood --engine native
	$(OFFLINE_RUN) python -m pytest -v tests/test_runner.py tests/test_authoring.py

test-forecaster: build ## Compare an exported market model and its saved test inputs
	test -d "$$FORECASTER_DIR"
	docker run $(DEV_ARGS) --network none -v "$$FORECASTER_DIR:/forecaster:ro" \
		-e FORECASTER_DIR=/forecaster $(DEV_IMAGE) python -m pytest -vs tests/test_forecaster.py

sec: dev-image ## Scan for secrets and analyze the C shim
	$(OFFLINE_RUN) python scripts/security.py
	$(OFFLINE_RUN) clang --analyze -Werror -Xanalyzer -analyzer-output=text blood_onnx/native/runner.c

export MODEL INPUTS
.PHONY: inspect run

inspect: build ## List tensor names, types and shapes for MODEL=/absolute/path
	@set -euo pipefail; \
		model=$$(realpath -e -- "$${MODEL:?set MODEL}"); \
		test -f "$$model"; \
		docker run $(DEV_ARGS) --network none \
			-v "$$(dirname -- "$$model"):/model:ro" $(DEV_IMAGE) \
			.build/onnx-runner inspect "/model/$$(basename -- "$$model")"

run: build ## Run MODEL=/absolute/path with INPUTS=/absolute/path/to/inputs.json
	@set -euo pipefail; \
		model=$$(realpath -e -- "$${MODEL:?set MODEL}"); \
		inputs=$$(realpath -e -- "$${INPUTS:?set INPUTS}"); \
		test -f "$$model"; \
		test -f "$$inputs"; \
		docker run $(DEV_ARGS) --network none \
			-v "$$(dirname -- "$$model"):/model:ro" -v "$$inputs:/inputs.json:ro" \
			$(DEV_IMAGE) .build/onnx-runner run "/model/$$(basename -- "$$model")" /inputs.json

CUDA_TEST_IMAGE := nvidia/cuda:12.9.1-devel-ubuntu24.04@sha256:020bc241a628776338f4d4053fed4c38f6f7f3d7eb5919fecb8de313bb8ba47c
export ORT_CUDA_DIR
.PHONY: test-cuda

test-cuda: build ## Compare a CUDA-only run against Python CPU using ORT_CUDA_DIR=/path/to/runtime
	mkdir -p .build/gpu-parity
	$(OFFLINE_RUN) python tests/cuda_parity.py prepare .build/gpu-parity
	@set -euo pipefail; \
		ort=$$(realpath -e -- "$${ORT_CUDA_DIR:?set ORT_CUDA_DIR}"); \
		test -f "$$ort/lib/libonnxruntime_providers_cuda.so"; \
		docker run --rm --gpus all --init --user $(UID):$(GID) --network none \
			--cap-drop ALL --security-opt no-new-privileges -e HOME=/tmp \
			-e LD_LIBRARY_PATH=/ort/lib:/usr/local/cuda/lib64:/usr/local/nvidia/lib:/usr/local/nvidia/lib64 \
			-v "$(CURDIR)/.build:/work:ro" -v "$$ort/lib:/ort/lib:ro" -w /work \
			--entrypoint /work/onnx-runner $(CUDA_TEST_IMAGE) \
			run gpu-parity/matmul.onnx gpu-parity/inputs.json --cuda-only 0 \
			> .build/gpu-parity/output.json
	$(OFFLINE_RUN) python tests/cuda_parity.py verify .build/gpu-parity

export V RELEASE_TAG
.PHONY: docs-image docs-build docs-audit version check-release-tag

docs-image: ## Install frozen documentation dependencies
	docker build --target docs -f Dockerfile.dev -t $(DOCS_IMAGE) .

docs-build: docs-image ## Build Docusaurus, search and both agent indexes
	docker run $(DEV_ARGS) --network none $(DOCS_IMAGE) python3 scripts/build-docs.py

docs-audit: docs-image ## Audit the documentation dependency graph
	docker run $(DEV_ARGS) $(DOCS_IMAGE) bash -ec 'cd /opt/docs-deps; pnpm audit --audit-level high'

version: ## Read or update the canonical version with V=X.Y.Z
	@bash scripts/version.sh

check-release-tag: ## Check that the release tag matches the package manifest
	@bash scripts/version.sh --check-tag
