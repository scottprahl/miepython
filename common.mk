# Shared Makefile targets.  DO NOT EDIT: this file is identical in every repo.
#
# It comes from the repo-baseline skill.  Settings and targets for one repo go in
# its Makefile, which must set PACKAGE before including this file.  Anything
# assigned with ?= below can be set there too.

ifndef PACKAGE
$(error set PACKAGE before including common.mk)
endif

.DEFAULT_GOAL   := help

GITHUB_USER     ?= scottprahl
PY_VERSION      ?= 3.15
PY_OLDEST       ?= 3.11
JOBS            ?= 4
UV              ?= uv
# every uv command uses this interpreter, unless UV_PYTHON is already set
export UV_PYTHON ?= $(PY_VERSION)
RUN             := $(UV) run --extra dev
RUN_DOCS        := $(UV) run --extra docs
RUN_LITE        := $(UV) run --extra lite
# make predefines RM, so ?= would have no effect
RM              := rm -f
RMR             ?= rm -rf

DOCS_DIR        := docs
HTML_DIR        := $(DOCS_DIR)/_build/html
OUT_ROOT        := _site
OUT_DIR         := $(OUT_ROOT)/$(PACKAGE)
STAGE_DIR       := .lite_src
DOIT_DB         := .jupyterlite.doit.db
RCHECK_LOGS     := .rcheck
LITE_CONFIG     := $(PACKAGE)/jupyter_lite_config.json

# --- GitHub Pages deploy config ---
PAGES_BRANCH    := gh-pages
WORKTREE        := .gh-pages
REMOTE          := origin

# --- server config (override on CLI if needed) ---
HOST            ?= 127.0.0.1
PORT            ?= 8000

# --- what to test ---
PYTEST_OPTS     ?=
# physics checks are only run locally, by make physverify and make rcheck
PHYSVERIFY_TESTS := tests/test_physverify.py
TEST_ARGS       ?= tests --ignore=tests/test_all_notebooks.py --ignore=$(PHYSVERIFY_TESTS)
WHEEL_TEST_DEPS ?= pytest
# repeat the tests with each of these environment settings, for a package with a
# choice of backends.  To run just one: make test TEST_ENVS=NAME=1
TEST_ENVS       ?=
# environment setting for the coverage target only
COVERAGE_ENV    ?=
# notebooks to test at once; 0 runs them one at a time, for notebooks that share files
NOTE_JOBS       ?= 4
# notebooks for update-notebooks: all but those in .testignore, which may need
# hardware.  To refresh just one: make update-notebooks NOTEBOOKS=docs/name.ipynb
TESTIGNORE      := $(shell cat .testignore 2>/dev/null)
NOTEBOOKS       ?= $(filter-out $(wildcard $(TESTIGNORE) $(addprefix $(DOCS_DIR)/,$(TESTIGNORE))),\
                   $(wildcard $(DOCS_DIR)/*.ipynb))
# seconds allowed for each cell, the same as in test_all_notebooks.py
NB_TIMEOUT      ?= 600
# lowest coverage that is accepted; empty means use fail_under in pyproject.toml
COVERAGE_MIN    ?=
# pytest options for the coverage target only
COVERAGE_OPTS   ?=
# what the coverage badge in the README shows
BADGE_FILE      := .github/coverage.json

# --- what to lint ---
BLACK_TARGETS   ?= $(PACKAGE) tests docs .github/scripts
PYLINT_TARGETS  ?= $(PACKAGE)/*.py tests/*.py .github/scripts/*.py \
                   $(wildcard $(DOCS_DIR)/images/*.py)
YAML_TARGETS    ?= .github/workflows/*.yaml .readthedocs.yaml
RST_TARGETS     ?= README.rst CHANGELOG.rst $(DOCS_DIR)/index.rst $(DOCS_DIR)/changelog.rst
# pages that use automodapi or automodule; set to nothing if there are none
RST_API_TARGETS ?= $(DOCS_DIR)/$(PACKAGE).rst

# more checks for lint and rcheck, defined in the Makefile, such as pyrefly-check
EXTRA_LINTS     ?=

# --- hooks: names of targets in the Makefile ---
# extra checks for rcheck, checks to leave out, and a target to run before dist
# is built
EXTRA_RCHECKS   ?=
SKIP_RCHECKS    ?=
RCHECK_PREP     ?=

# --- other differences ---
# notebooks in docs/ to leave out of the JupyterLite site (names without spaces)
LITE_SKIP_NOTEBOOKS ?=
# target that uploads a different website, when gh-pages is not a JupyterLite site;
# lite-deploy then refuses to run, because it would replace that website
PAGES_TARGET    ?=
# the name on pypi.org, when it is not the name that is imported
DIST_NAME       ?= $(PACKAGE)
# more files and directories for realclean to remove
REALCLEAN_PATHS ?=

# files that notebooks may read, copied into the JupyterLite site when they exist
LITE_DIRS       := $(DOCS_DIR)/images $(DOCS_DIR)/data $(PACKAGE)/data $(PACKAGE)/examples

SPHINX_OPTS     := -T -E -b html -d $(DOCS_DIR)/_build/doctrees -D language=en

.PHONY: help
help:
	@echo "Build Targets:"
	@echo "  dist           - Build sdist+wheel locally"
	@echo "  html           - Build Sphinx HTML documentation"
	@echo "  lab            - Start jupyterlab"
	@echo "  readme         - Remake the images in the README"
	@echo "  update-notebooks - Format and re-execute notebooks in place"
	@echo "  venv           - Install or upgrade all dependencies"
	@echo ""
	@echo "Test Targets:"
	@echo "  black          - Reformat .py and .ipynb files in place"
	@echo "  lint           - Run all linters and formatting checks"
	@echo "  test           - Run pytest on python files"
	@echo "  coverage       - Run unit tests and report coverage"
	@echo "  badge          - Run coverage and update the badge in the README"
	@echo "  note-test      - Test all notebooks for errors"
	@echo "  physverify     - Compare results with independent physics (local only)"
	@echo ""
	@echo "Packaging Targets:"
	@echo "  citation       - Write version and today's date into citation files and changelog"
	@echo "  citation-check - Check that citation files and changelog match the version"
	@echo "  release-check  - Check that the version is newer than every release"
	@echo "  rcheck         - Run every release check in parallel"
	@echo "  black-check    - Check formatting with black"
	@echo "  dist-check     - Check dist/ with twine"
	@echo "  html-check     - Build docs, failing on any warning"
	@echo "  wheel-test-X.Y - Test the wheel in dist/ using python X.Y"
	@echo "  manifest-check - Validate MANIFEST"
	@echo "  notebook-check - Find text in notebooks that the documentation cannot show"
	@echo "  pylint-check   - Lint the package, tests, and scripts"
	@echo "  pyroma-check   - Validate overall packaging"
	@echo "  rst-check      - Validate all RST files"
	@echo "  ruff-check     - Lint all .py and .ipynb files"
	@echo "  yaml-check     - Validate YAML files"
	@echo ""
	@echo "JupyterLite Targets:"
	@echo "  lite           - Build JupyterLite site into $(OUT_DIR)"
	@echo "  lite-check     - Build site from existing dist/ and check it"
	@echo "  lite-serve     - Serve $(OUT_DIR) at http://$(HOST):$(PORT)"
	@echo "  lite-deploy    - $(if $(PAGES_TARGET),Not used here; run make $(PAGES_TARGET),Upload to github)"
	@echo ""
	@echo "Clean Targets:"
	@echo "  clean          - Remove build caches and docs output"
	@echo "  lite-clean     - Remove JupyterLite outputs"
	@echo "  realclean      - clean + remove .venv and uv.lock"
	@if grep -q '^## ' Makefile; then \
	  echo ""; echo "$(PACKAGE) Targets:"; sed -n 's/^## /  /p' Makefile; \
	fi

.PHONY: venv
venv:
	@$(UV) sync --upgrade --python $(PY_VERSION) --extra dev --extra docs --extra lite

.PHONY: dist
dist:
	$(RUN) python -m build

.PHONY: html
html:
	@mkdir -p "$(HTML_DIR)"
	$(RUN_DOCS) sphinx-build $(SPHINX_OPTS) "$(DOCS_DIR)" "$(HTML_DIR)"
	@command -v open >/dev/null 2>&1 && open "$(HTML_DIR)/index.html" || true

.PHONY: html-check
html-check:
	$(RUN_DOCS) sphinx-build $(SPHINX_OPTS) -W --keep-going "$(DOCS_DIR)" "$(HTML_DIR)"

.PHONY: lab
lab:
	@echo "==> Launching JupyterLab with uv-managed environment"
	$(RUN) python -m jupyter lab --ServerApp.root_dir="$(CURDIR)"

.PHONY: readme
readme:
	cd "$(DOCS_DIR)/images" && $(RUN) python make_readme_images.py

# run a command once, or once for each setting in TEST_ENVS
each_env = @set -e; for setting in $(or $(TEST_ENVS),""); do \
	    echo "$$setting $(1)"; env $$setting $(1); done

.PHONY: test
test:
	$(call each_env,$(RUN) pytest $(PYTEST_OPTS) $(TEST_ARGS))

.PHONY: coverage
coverage:
	@$(RM) .coverage
	$(call each_env,$(COVERAGE_ENV) $(RUN) pytest $(PYTEST_OPTS) $(COVERAGE_OPTS) $(TEST_ARGS) \
	    --cov --cov-append --cov-report= --cov-fail-under=0)
	@$(RUN) coverage html --fail-under=0
	$(RUN) coverage report $(addprefix --fail-under=,$(COVERAGE_MIN))
	@echo "HTML report in htmlcov/index.html"

# shields.io draws the coverage badge in the README from this file.  Commit it.
.PHONY: badge
badge: coverage
	@pct=$$($(RUN) coverage report --format=total --fail-under=0) && [ -n "$$pct" ] || exit 1; \
	if [ "$$pct" -ge 95 ]; then color=4c1; \
	elif [ "$$pct" -ge 80 ]; then color=yellow; \
	else color=red; fi; \
	printf '{"schemaVersion": 1, "label": "coverage", "message": "%s%%", "color": "%s"}\n' \
	    "$$pct" "$$color" > $(BADGE_FILE); \
	echo "Coverage badge is $$pct% in $(BADGE_FILE)"

.PHONY: note-test
note-test:
	$(RUN) pytest --verbose -n $(NOTE_JOBS) tests/test_all_notebooks.py

# Sphinx does not execute the notebooks, so the outputs saved in them are what
# readthedocs shows.  Run this after changing a printed value or a plot, then
# review and commit.  black runs first so that the outputs belong to the formatted
# source.  record_timing=False omits run times, which would change on every run.
# Notebooks that use random numbers need a seed to give the same plots every time.
.PHONY: update-notebooks
update-notebooks:
	$(RUN) black $(NOTEBOOKS)
	$(RUN) jupyter nbconvert --to notebook --execute --inplace \
	    --ExecutePreprocessor.timeout=$(NB_TIMEOUT) \
	    --ExecutePreprocessor.record_timing=False $(NOTEBOOKS)
	@echo "✅ Outputs refreshed; review with 'git diff --stat $(DOCS_DIR)'"

.PHONY: physverify
physverify:
	@test -f "$(PHYSVERIFY_TESTS)" || { echo "❌ $(PACKAGE) has no $(PHYSVERIFY_TESTS)"; exit 1; }
	$(RUN) physverify scan $(PACKAGE)
	$(call each_env,$(RUN) pytest $(PYTEST_OPTS) --verbose $(PHYSVERIFY_TESTS))

# test the built wheel, not the source tree, with the newest dependencies
wheel-test-%:
	$(call each_env,$(UV) run --isolated --no-project --python $* --with $$(ls dist/*.whl) \
	    $(addprefix --with ,$(WHEEL_TEST_DEPS)) pytest $(TEST_ARGS))

.PHONY: dist-check
dist-check:
	$(RUN) twine check --strict dist/*

.PHONY: black
black:
	$(RUN) black $(BLACK_TARGETS)

LINTS           := ruff-check black-check pylint-check rst-check yaml-check notebook-check $(EXTRA_LINTS)

.PHONY: lint
lint: $(LINTS)
	@echo "✅ Lint checks complete"

.PHONY: black-check
black-check:
	$(RUN) black --check $(BLACK_TARGETS)

.PHONY: pylint-check
pylint-check:
	@$(RUN) pylint $(PYLINT_TARGETS)

.PHONY: yaml-check
yaml-check:
	@$(RUN) yamllint $(YAML_TARGETS)

.PHONY: rst-check
rst-check:
	@$(RUN) rstcheck $(RST_TARGETS)
ifneq ($(strip $(RST_API_TARGETS)),)
	@$(RUN) rstcheck --ignore-directives automodapi,automodule,mermaid $(RST_API_TARGETS)
endif

.PHONY: notebook-check
notebook-check:
	@$(UV) run --no-project python .github/scripts/check_notebooks.py

.PHONY: ruff-check
ruff-check:
	$(RUN) ruff check

.PHONY: manifest-check
manifest-check:
	$(RUN) check-manifest

.PHONY: pyroma-check
pyroma-check:
	$(RUN) pyroma -d .

.PHONY: citation
citation:
	$(RUN) python .github/scripts/update_citation.py

.PHONY: citation-check
citation-check:
	$(RUN) python .github/scripts/update_citation.py --check

# standard library only, so --no-project avoids building an environment
.PHONY: release-check
release-check:
	@$(UV) run --no-project python .github/scripts/check_release.py

# Release checks.  The environment and dist/ are built once, then every check in
# RCHECKS runs in parallel.  Each writes to $(RCHECK_LOGS)/<check>.log, which is
# shown only on failure.  All checks run even if some fail.  To rerun one, use
# `make <check>`.
ALL_RCHECKS     := release-check $(LINTS) \
                   manifest-check pyroma-check dist-check \
                   badge note-test wheel-test-$(PY_OLDEST) wheel-test-$(PY_VERSION) \
                   html-check lite-check $(if $(wildcard $(PHYSVERIFY_TESTS)),physverify) \
                   $(EXTRA_RCHECKS)
RCHECKS         := $(filter-out $(SKIP_RCHECKS),$(ALL_RCHECKS))

.PHONY: rcheck
rcheck:
	@$(MAKE) --no-print-directory citation-check || { \
	  echo ""; \
	  echo "❌ Stopped: the version, changelog, and citation do not agree.  To fix this:"; \
	  echo "   1. Check that __version__ in $(PACKAGE)/__init__.py is the version to release"; \
	  echo "   2. Check that the top entry in CHANGELOG.rst is for that version"; \
	  echo "   3. Run 'make citation' to update CITATION.cff and README.rst"; \
	  echo "   4. Run 'make rcheck' again"; \
	  exit 1; }
	@$(MAKE) clean
	@$(MAKE) venv
ifneq ($(strip $(RCHECK_PREP)),)
	@$(MAKE) $(RCHECK_PREP)
endif
	@$(MAKE) dist
	@echo "==> Running checks, $(JOBS) at a time"
	@UV_NO_SYNC=1 $(MAKE) --no-print-directory -k -j$(JOBS) $(addprefix rcheck-,$(RCHECKS)) \
	    || { echo "❌ Release checks failed"; exit 1; }
	@echo "✅ Release checks complete"

rcheck-%:
	@mkdir -p $(RCHECK_LOGS); start=$$(date +%s); \
	if $(MAKE) --no-print-directory $* > $(RCHECK_LOGS)/$*.log 2>&1; then \
	  echo "✅ $* ($$(( $$(date +%s) - start ))s)"; \
	else \
	  echo "❌ $*"; sed 's/^/     /' $(RCHECK_LOGS)/$*.log; exit 1; \
	fi

.PHONY: run
run: lite lite-serve

.PHONY: lite
lite:
	@$(MAKE) lite-clean
	@$(MAKE) dist
	@$(MAKE) lite-build

.PHONY: lite-build
lite-build: $(LITE_CONFIG)
	@echo "==> Staging notebooks from docs -> $(STAGE_DIR)"
	@mkdir -p "$(STAGE_DIR)"
	cp "$(DOCS_DIR)"/*.ipynb "$(STAGE_DIR)"
ifneq ($(strip $(LITE_SKIP_NOTEBOOKS)),)
	$(RM) $(addprefix $(STAGE_DIR)/,$(LITE_SKIP_NOTEBOOKS))
endif
	$(RUN) python -m jupyter nbconvert --clear-output --inplace "$(STAGE_DIR)"/*.ipynb
	@for dir in $(LITE_DIRS); do if [ -d "$$dir" ]; then \
	  echo "cp -R $$dir"; mkdir -p "$(STAGE_DIR)/$$(basename $$dir)"; \
	  cp -R "$$dir/." "$(STAGE_DIR)/$$(basename $$dir)"; fi; done
	@$(RM) "$(STAGE_DIR)"/images/*.py
	@find "$(STAGE_DIR)" -name '__pycache__' -type d -prune -exec $(RMR) {} +

	@echo "==> Building JupyterLite"
	@$(RUN_LITE) jupyter lite build \
		--config="$(LITE_CONFIG)" \
		--contents="$(STAGE_DIR)" \
		--output-dir="$(OUT_DIR)"
	@touch "$(OUT_DIR)/.nojekyll"  # for github pages

.PHONY: lite-check
lite-check: lite-build
	test -f "$(OUT_DIR)/lab/index.html"
	test -n "$$(find "$(OUT_DIR)" -iname '$(DIST_NAME)-*.whl')"
	for f in "$(STAGE_DIR)"/*.ipynb; do test -f "$(OUT_DIR)/files/$$(basename "$$f")" || exit 1; done

.PHONY: lite-serve
lite-serve:
	@test -d "$(OUT_DIR)" || { echo "❌ run 'make lite' first"; exit 1; }
	@echo "Serving at"
	@echo "   http://$(HOST):$(PORT)/$(PACKAGE)/?disableCache=1"
	@echo ""
	$(RUN_LITE) python -m http.server -d "$(OUT_ROOT)" --bind $(HOST) $(PORT)

.PHONY: lite-deploy
lite-deploy:
	@test -z "$(PAGES_TARGET)" || { \
	  echo "❌ This would replace the website of $(PACKAGE). Run 'make $(PAGES_TARGET)' instead"; exit 1; }
	@echo "==> Sanity check"
	@test -d "$(OUT_DIR)" || { echo "❌ Run 'make lite' first"; exit 1; }

	@echo "==> Ensure $(PAGES_BRANCH) branch exists"
	@if ! git show-ref --verify --quiet refs/heads/$(PAGES_BRANCH); then \
	  CURRENT=$$(git branch --show-current); \
	  git switch --orphan $(PAGES_BRANCH); \
	  git commit --allow-empty -m "Initialize $(PAGES_BRANCH)"; \
	  git switch $$CURRENT; \
	fi

	@echo "==> Setup deployment worktree"
	@git worktree remove "$(WORKTREE)" --force 2>/dev/null || true
	@git worktree prune || true
	@$(RMR) "$(WORKTREE)"
	@git worktree add "$(WORKTREE)" "$(PAGES_BRANCH)"
	@git -C "$(WORKTREE)" pull "$(REMOTE)" "$(PAGES_BRANCH)" 2>/dev/null || true

	@echo "==> Deploy $(OUT_DIR) -> $(WORKTREE)"
	@rsync -a --delete --exclude ".git*" "$(OUT_DIR)/" "$(WORKTREE)/"
	@touch "$(WORKTREE)/.nojekyll"
	@date -u +"%Y-%m-%d %H:%M:%S UTC" > "$(WORKTREE)/.pages-ping"

	@echo "==> Commit & push"
	@cd "$(WORKTREE)" && \
	  git add -A && \
	  if git diff --quiet --cached; then \
	    echo "✅ No changes to deploy"; \
	  else \
	    git commit -m "Deploy $$(date -u +'%Y-%m-%d %H:%M:%S UTC')" && \
	    git push "$(REMOTE)" "$(PAGES_BRANCH)" && \
	    echo "✅ Deployed to https://$(GITHUB_USER).github.io/$(PACKAGE)/"; \
	  fi

.PHONY: lite-clean
lite-clean:
	@echo "==> Cleaning JupyterLite build artifacts"
	@$(RMR) "$(STAGE_DIR)"
	@$(RMR) "$(OUT_ROOT)"
	@$(RMR) "$(DOIT_DB)"
	@$(RMR) .cache dist $(DIST_NAME).egg-info

.PHONY: clean
clean: lite-clean
	@echo "==> Cleaning build artifacts"
	@find . -path ./.venv -prune -o -name '__pycache__' -type d -prune -exec $(RMR) {} +
	@find . -path ./.venv -prune -o -name '.ipynb_checkpoints' -type d -prune -exec $(RMR) {} +
	@find . -path ./.venv -prune -o -name '.pytest_cache' -type d -prune -exec $(RMR) {} +
	@find . -path ./.venv -prune -o -name '.DS_Store' -type f -exec $(RM) {} +
	@$(RMR) .ruff_cache htmlcov $(RCHECK_LOGS)
	@$(RM) .coverage
	@$(RMR) docs/api docs/_build docs/.jupyter

.PHONY: realclean
realclean: clean
	@echo "==> Deep cleaning: removing venv and deployment worktree"
	@git worktree remove "$(WORKTREE)" --force 2>/dev/null || true
	@git worktree prune || true
	$(RMR) "$(WORKTREE)"
	$(RMR) .venv .mypy_cache $(REALCLEAN_PATHS)
	@$(RM) uv.lock
