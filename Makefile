.PHONY: help build build-cython build-rust build-gpu test test-fast bench-cpu data clean

PYTHON ?= python3

help:
	@echo "Faster Binomial Trees - Developer Targets"
	@echo "  make build        Build all Cython/C extensions and the Rust v14r CPU engine"
	@echo "  make build-cython Build all Cython/C extensions (v03..v14 + Step 2 PDE oracle)"
	@echo "  make build-rust   Build the Rust AVX2+FMA stacked CPU engine (v14r)"
	@echo "  make build-gpu    Build the CUDA FP64 stacked GPU engine (v16, requires nvcc)"
	@echo "  make test         Run the full unittest suite"
	@echo "  make bench-cpu    Run the paired Rust v14r vs Cython v14 CPU benchmark"
	@echo "  make data         Download raw ETF data and build processed Parquet chains"
	@echo "  make clean        Remove build intermediates, __pycache__, and generated C/HTML files"

build: build-cython build-rust

build-cython:
	$(PYTHON) scripts/build/build_cython.py --target all

build-rust:
	$(PYTHON) scripts/build/compile_v14r_rust_stacked.py

build-gpu:
	$(PYTHON) scripts/build/compile_v16_cuda_stacked.py

test:
	PYTHONPATH=.:engines $(PYTHON) -m unittest discover -s tests -v

bench-cpu:
	PYTHONPATH=.:engines $(PYTHON) scripts/benchmarks/benchmark_v14r_rust_stacked.py \
		--data-dir ../data/processed \
		--out ../results/v14r-rust-stacked-vs-v14-cython.json

data:
	$(PYTHON) scripts/data/prepare_18yr_datasets.py --download --raw-dir ../data/raw --out-dir ../data/processed
	$(PYTHON) scripts/data/prepare_benchmark.py
	$(PYTHON) scripts/data/compute_reference_prices.py

clean:
	rm -rf build
	find . -type d -name "__pycache__" -exec rm -rf {} +
	find . -type f \( -name "*.pyc" -o -name "*.c" -o -name "*.html" \) -delete
