PERFORMANCE_ITERATIONS ?= 100
# Local p95 budget; CI overrides it for slower shared runners.
POSTPROCESS_BUDGET_MS ?= 2.0

.PHONY: setup lint typecheck test coverage audit check crash-check benchmark performance icon icon-master app install release-check verify release clean

setup:
	sh scripts/bootstrap.sh

lint:
	uv run --frozen --group dev ruff check .
	uv run --frozen --group dev ruff format --check .

typecheck:
	uv run --frozen --group dev pyright

test:
	uv run --frozen python -m unittest discover -s tests

coverage:
	uv run --frozen --group dev coverage run -m unittest discover -s tests
	uv run --frozen --group dev coverage report

# Queries vulnerability databases, so it needs network access (CI runs it).
audit:
	mkdir -p build
	uv export --frozen --no-emit-project --no-dev --format requirements-txt -o build/requirements-audit.txt
	uv run --frozen --group dev pip-audit --disable-pip --require-hashes --progress-spinner off -r build/requirements-audit.txt

# Offline source gates: lint, types, and tests with the coverage floor.
check: lint typecheck coverage
	uv lock --check

crash-check:
	uv run --frozen python scripts/crash_feedback.py
	uv run --frozen python scripts/benchmark_postprocess.py --budget-ms $(POSTPROCESS_BUDGET_MS)

benchmark:
	uv run --frozen python scripts/benchmark_latency.py

performance:
	uv run --frozen python scripts/performance_audit.py --iterations $(PERFORMANCE_ITERATIONS)

icon:
	sh scripts/build_icon.sh

# Maintainer-only: rerun after editing the SVG (brew install librsvg).
icon-master:
	rsvg-convert -w 1024 -h 1024 assets/app-icon.svg -o assets/app-icon-1024.png
	shasum -a 256 assets/app-icon.svg | cut -d' ' -f1 > assets/app-icon-1024.svg.sha256

app: icon
	uv run --frozen --group build pyinstaller --clean --noconfirm VoxTerminal.spec
	# PyInstaller's intermediate copy of the bundle; only the .app is used.
	rm -rf "dist/Vox Terminal"
	sh scripts/sign_app.sh

install: app
	sh scripts/install_app.sh

release-check:
	sh scripts/verify_app.sh

verify: check app release-check

release: app release-check
	sh scripts/package_release.sh

clean:
	rm -rf build dist
