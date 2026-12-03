# AGENTS.md

This file provides guidance to AI coding assistants when working with code in this repository.

## Build System

### Prerequisites

Install build dependencies before compilation:

**Ubuntu:**
```bash
sudo apt-get -y update && sudo apt-get install -y libpci3 libpci-dev doxygen unzip cmake git libyaml-cpp-dev libnuma-dev
```

**CentOS/RHEL:**
```bash
sudo yum install -y cmake3 doxygen pciutils-devel rpm rpm-build git gcc-c++ yaml-cpp-devel yaml-cpp-static numactl-devel
```

**SLES:**
```bash
sudo zypper install -y cmake doxygen pciutils-devel libpci3 rpm git rpm-build gcc-c++ yaml-cpp-devel libnuma-devel
```

**Important:** CMake >= 3.25 is required. Ubuntu 22.04 and earlier ship with CMake 3.22; install from Kitware's APT repository first.

### ROCm Dependencies

Install ROCm stack, rocBLAS, and `amd-smi-lib`. The current `master` branch calls `find_package(amd_smi)` unconditionally, so `amd-smi-lib` is required for all supported ROCm versions.

### Building

Clone the repository with TransferBench submodule:
```bash
git clone --recurse-submodules https://github.com/ROCm/ROCmValidationSuite.git
cd ROCmValidationSuite
```

If already cloned without submodules:
```bash
git submodule update --init --recursive
```

Configure with CMake (adjust paths to your ROCm installation):
```bash
cmake -B ./build -DROCM_PATH=/opt/rocm -DCMAKE_INSTALL_PREFIX=/opt/rocm -DCPACK_PACKAGING_INSTALL_PREFIX=/opt/rocm
```

Build the binary:
```bash
make -C ./build -j $(nproc)
```

Build DEB or RPM package:
```bash
cd ./build
make package
```

**Note:** Use `-j $(nproc)` for parallel compilation with all CPU cores, or specify a number like `-j 8`.

**Note:** TransferBench CLI is OFF by default in local builds. Enable with `-DBUILD_TRANSFERBENCH_CLI=ON` if needed.

## Testing

### Running All Tests

Execute all tests via ctest:
```bash
cd ./build
ctest
```

### Running Specific Unit Tests

RVS uses Google Test framework. Test executables are in `./build/bintest/`; the `rvs` executable is in `./build/bin/`.

### Running RVS Modules

From the build directory:
```bash
cd ./build/bin
./rvs --help                           # List all options
./rvs -g                               # List supported GPUs
./rvs -c conf/gst_single.conf          # Run GST module with specific config
./rvs -m gst                           # Run GST module with platform-detected config
./rvs -r 3                             # Run level 3 tests (range 1-5, 5 = highest stress)
```

For installed packages:
```bash
cd /opt/rocm/bin
./rvs -c ../share/rocm-validation-suite/conf/MI300X/gst_single.conf  # GPU-specific config
./rvs -c ../share/rocm-validation-suite/conf/nv32/gst_single.conf    # Navi 32 config
```

**Important:** Always use GPU-specific configuration files when available (located in `/opt/rocm/share/rocm-validation-suite/conf/<GPU_NAME>/`).

## Architecture

RVS is a modular system validation and diagnostics tool for AMD GPUs in high-performance/AI/ML environments.

### Core Structure

- **11 validation modules** (`.so` libraries):
  - `babel.so` - BabelStream memory bandwidth benchmark
  - `gpup.so` - GPU properties query
  - `gst.so` - GPU stress test (GEMM workloads)
  - `iet.so` - Input EDPp test (power stress)
  - `mem.so` - Memory test (hard/soft errors)
  - `pbqt.so` - P2P benchmark and qualification
  - `pebb.so` - PCIe bandwidth benchmark
  - `peqt.so` - PCIe qualification
  - `pulse.so` - Pulse stress test (beta)
  - `rcqt.so` - ROCm configuration qualification
  - `tst.so` - Thermal stress test
- **Test-only module**: `testif.so` is built only when `RVS_BUILD_TESTS` is enabled and contains deliberately failing test-interface implementations. It is not a production validation module.

- **Common CLI interface**: Single `rvs` binary that loads and executes modules dynamically

- **Shared core library**: `rvslib` (consolidated internal libraries) provides common functionality for all modules

- **Configuration-driven execution**: Each module configured via YAML files specifying test parameters, target GPUs, and pass/fail criteria

- **TransferBench integration**: Vendored as git submodule under `external/TransferBench`; exposed through `pebb` and `pbqt` modules

### Module Directories

Each module has a directory named `<module>.so/` containing its implementation. For example:
- `gst.so/` contains GPU stress test implementation
- `babel.so/` contains BabelStream benchmark implementation

### Configuration Files

Located in `conf/` directory, with GPU-specific subdirectories:
- `conf/gst_single.conf` - Generic GST configuration
- `conf/MI300X/` - MI300X-specific configurations
- `conf/nv32/` - Navi 32-specific configurations

## Development Workflow

### Branch Naming

**AMD employees** must use these patterns in the shared repository:
- `users/[USERNAME]/<feature-or-bug-name>` (e.g., `users/cooldeveloper/my-feature`)
- `shared/<feature-or-bug-name>` (e.g., `shared/rvs-config-update`)

**External contributors** can use any branch name in personal forks.

Exceptions for automation: `bump-*`, `revert-*`, `dependabot/**/*`

### Pull Request Requirements

Pull requests should reference at least one GitHub issue in the PR description:
```markdown
Fixes https://github.com/ROCm/ROCmValidationSuite/issues/123
```

**All pull requests must:**
1. Pass security scans (enforced via CI)

2. Build successfully on target platforms

**Merge strategy:** Use "squash and merge" with the PR description as the commit message.

### Security Scanning

Security scans run automatically in CI via `.github/workflows/pr-security-scan.yml`. Run locally before pushing:

```bash
# Secrets detection (working tree only - faster for local dev)
gitleaks detect --source . --config .github/scan_tools_configs/gitleaks.toml \
  --redact --no-banner --no-git

# Unsafe Python patterns
bandit --recursive . --configfile .github/scan_tools_configs/bandit.yml

# GitHub Actions workflow vulnerabilities
zizmor --persona regular --config .github/scan_tools_configs/zizmor.yml .

# Dockerfile misconfigurations
trivy fs --config .github/scan_tools_configs/trivy.yml .
```

Configuration files are in `.github/scan_tools_configs/`.

## Updating CHANGELOG.md

CHANGELOG.md follows a version-based format tracking changes across RVS releases.

### Version Format

- Version header: `## RVS X.Y.Z` (e.g., `## RVS 1.8.0`)
- Current/upcoming version is always at the top of the file
- Sections per version: **Added**, **Changed**, **Removed**

### Entry Format

Use bullet points with brief descriptions:

```markdown
## RVS X.Y.Z

### Added

- Added int8 GST config for MI3XX products.
- Support for new platform: MI450X.
- Babel support for normal distribution–based data initialization.

### Changed

- Updated TransferBench to v1.71.02.
- Migrated SMI API usage from `rocm-smi` to `amd-smi`.

### Removed

- Deprecated modules **GM**, **SMQT**, and **PESM**.
- Unused **PERF** module (`perf.so`).
```

### Guidelines

- **Compare against the last release**, not against `main`
- **Change that has not shipped yet**: if the code being fixed/changed was added after the last release, do not add an entry — update or remove the existing entry instead
- **One entry per change**: search for existing entries first; extend them rather than duplicating
- **Consolidate by area**: group related changes in one entry
- **Internal-only changes** (refactors, unit tests, CI, agent docs) with no user-visible effect: no entry
- Keep entries concise - focus on user-visible changes
- For platform support: "Support for new platform: <GPU_NAME>"
- For configuration additions: "Added <test_type> config for <GPU_NAME>"
- For API/library changes: Note the migration path
- Use bold for module names being removed
- Include version numbers for updated dependencies (e.g., TransferBench v1.71.02)
- **Never edit released sections** - they are history

## Important Constraints

### Language and Build

- **C++20 required**: All code must compile with C++20 standard
- **CMake >= 3.25**: Older versions are not supported
- **Out-of-source builds enforced**: In-source builds are blocked by CMake configuration

### ROCm Version Dependencies

The SMI dependency on `master` is `amd-smi-lib` (`amd_smi` API) for all ROCm versions. Code that interfaces with SMI should use the `amd_smi` API.

### GPU Architecture Support

Modules include GPU-specific optimizations and configurations. When adding support for new GPUs:
1. Add device ID detection in `gpu_get_platform_name()`
2. Create GPU-specific configuration files in `conf/<GPU_NAME>/`
3. Update level-based test configurations (`-r` option) if applicable
4. Test with hardware-specific workloads

### TransferBench Integration

- TransferBench is a **git submodule** under `external/TransferBench`
- Do NOT modify TransferBench code in this repository
- Bugs in TransferBench belong in [ROCm/TransferBench](https://github.com/ROCm/TransferBench)
- RVS exposes TransferBench functionality via `pebb` and `pbqt` modules

## Code Quality Boundaries

### Security & Reliability
- **Never hardcode credentials** in test files or source code
- **Never commit system-specific values** (IP addresses, hostnames, PCI addresses)
- **Always report security issues** to AMD security team following responsible disclosure process in SECURITY.md
- Use configuration files for environment-specific values

### Comments & Code Style
- **Never add comments that explain what code does** - comments are only for why (non-obvious intent, trade-offs, constraints)
- **Never reference issue/PR numbers in code comments** - that context belongs in git history
- **Never add review feedback comments** ("changed per review", "moved to fix X") - code should stand alone
- **Never apply band-aid fixes** - if a cleaner refactor improves maintainability, do the refactor

### Error Handling
- Validate input at system boundaries (user input, configuration files, external APIs)
- Trust internal code and framework guarantees
- Handle GPU failures gracefully with descriptive error messages
- Use appropriate error codes and logging levels

## Do Not

### Security & Credentials
- **Never commit credentials or SSH keys** to the repository
- **Never hardcode GPU-specific values** in test code (device IDs, BDF addresses)
- **Always report security issues** to the user immediately, even if unrelated to current task

### Code Quality
- **Never add unnecessary error handling** for scenarios that cannot happen
- **Never create helpers or abstractions** for one-time operations
- **Never design for hypothetical future requirements** - solve the current task with minimum complexity
- **Never add backwards-compatibility hacks** (renaming unused vars, re-exporting types, `// removed` comments) - delete unused code completely

## Quick Reference

| Task | Command |
|------|---------|
| Build from scratch | `cmake -B ./build -DROCM_PATH=/opt/rocm && make -C ./build -j $(nproc)` |
| Run all tests | `cd ./build && ctest` |
| List GPUs | `./build/bin/rvs -g` |
| Run module | `./build/bin/rvs -m <module_name>` |
| Run level tests | `./build/bin/rvs -r <1-5>` |
| Security scan | `gitleaks detect --source . --config .github/scan_tools_configs/gitleaks.toml --no-git --no-banner` |
| Create package | `cd ./build && make package` |
