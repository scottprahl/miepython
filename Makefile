PACKAGE         := miepython

# the backend is chosen when miepython is imported, so the tests run once for each
TEST_ENVS       := MIEPYTHON_USE_JIT=0 MIEPYTHON_USE_JIT=1
# lets coverage see inside the numba functions
COVERAGE_ENV    := NUMBA_DISABLE_JIT=1
WHEEL_TEST_DEPS := pytest matplotlib

include common.mk

## speed          - Compare the speed of the two backends
.PHONY: speed
speed:
	-MIEPYTHON_USE_JIT=0 $(RUN) python tests/benchmark_efficiencies.py
	-MIEPYTHON_USE_JIT=1 $(RUN) python tests/benchmark_efficiencies.py
	-$(RUN) python tests/benchmark_efficiencies.py --compare
