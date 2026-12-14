# Changelog for ROCm Validation Suite (RVS)

Full documentation for RVS is available at [ROCmValidationSuite.Readme](https://github.com/ROCm/ROCmValidationSuite).

## RVS 1.8.0

### Added

- Pulse test supported with 6 patterns.
- Added int8 GST config for MI3XX products.
- Added ERROR and SKIPPED action results alongside PASS and FAIL.
- Publish complete signed nightly and release packages to the public repos.
- copy a public RC build to stable-staging by build number.

### Changed

- `-m` and `-c` accept comma-separated lists of modules and config files.
- MI250X IET stress allows a 1% power tolerance.

### Resolved issues

- IET invalid power value and false pass on GPU partitions without power reporting.
- IET and pulse MCM die type mismatch when `device` or `device_index` selects a subset.
- MEM reported PASS even when tests detected memory errors. Each test now logs a PASS, FAIL or ERROR result line with the GPU ID and error count, and each GPU logs a summary. All enabled tests still run, and the action result is FAIL if any test detected errors.
- MEM error details are logged at ERROR level with hex values, and every miscompare is counted.
- A HIP failure in MEM marks the test as ERROR instead of aborting RVS.
- MEM no longer reruns tests 5, 8 and 9 after errors, which could hide the first failure; `num_iter` now only sets the stress test iteration count.
- MEM memory size is now 64-bit. Before, sizes of 4 GiB or more were truncated when the memory was allocated, and the stress test (Test 11) used a 32-bit size.
- MEM Test 7 (read check) and Test 9 now check every block of the memory under test (set by `mem_blocks`). Before, they checked one 1 MiB region only. These tests can take longer.
- MEM no longer processes blocks twice when `mem_blocks` is more than 128 (the default is 256). The second pass made the read-modify-write tests report false errors. `mem_blocks` now sets only the amount of memory to test. A value of 0 now tests all free memory. Before, it launched no work.
- MEM error totals are 64-bit, so a large error count cannot wrap to 0.
- MEM `thrds_per_blk` has no effect. Tests 1 to 10 use one thread per 1 MiB block, as they did in practice.

## RVS 1.7.0

### Added

- Level-based test configurations (`-r` 1–5) for Radeon platforms: nv21, nv31, nv32, gfx1200, gfx1201, RX9060, RX9070, RX9070GRE, R9600D.
- PCI device ID auto-detection for Radeon GPUs in `gpu_get_platform_name()`.
- Support for GEMM bandwidth.
- GEMM consistency check support.
- New read kernel in Babel for gfx1250.
- Compile RVS for gfx1250-strict when the compiler supports that offload arch.

### Changed
- Update fp32 and fp64 targets for MI300X, MI300X-HF and MI325X.
- Updated TransferBench to v1.71.02. The bundled CLI is built for gfx1250-strict when the compiler supports that target.

### Removed

- Deprecated modules **GM**, **SMQT**, and **PESM** (deprecated since Nov 2024). GPU listing (`-g` / `--listGpus`) no longer depends on PESM.
- Unused **PERF** module (`perf.so`).
- Residual **EDP** sources (`edp.so`; product path removed earlier). 

## RVS 1.6.0

### Added

- Test-level configurations for MI350P-450W and MI350P-600W.
- Support for new platform: MI450X.
- Support for Babel sustained bandwidth mode.
- Support for test duration selection using the `-t` option.
- Added iterations-based GST ramp-up support.

### Changed

- Updated and improved user-guide.
- Updated Babel JSON schema.
- Updated TransferBench to v1.69.00.

## RVS 1.5.0

### Added

- Bundled TransferBench as a git submodule under `external/TransferBench` and ship the TransferBench CLI in the same DEB/RPM as `rvs`. The CLI is provided for compatibility with existing TransferBench-based workflows; new work should use RVS (via the `pebb`/`pbqt` modules) or the TransferBench API directly. Opt out of the CLI build with `-DBUILD_TRANSFERBENCH_CLI=OFF`.
- Added the pulse stressor module (`pulse.so`) for GPU power pulse stress testing.
- Added support for MI350X QPX mode.
- Added support for the MXFP8 data type.
- Added iterations-based GST hot run support.

### Changed

- Updated Babel output to report throughput instead of execution time.

## RVS 1.4.0

### Added

- TransferBench support to PEBB and PBQT.
- IET power stress test for MI250X.
- Babel support for normal distribution–based data initialization.
- Configurable Non-Temporal support in Babel.
- Support for action selection using the `-s` option.
- Support for module-based test execution using the `-m` option.
- Support for time‑duration based Babel test execution.
- MI350P configs for GST, IET and babel tests.

## RVS 1.3.0 for ROCm 7.2

### Added

- Babel subtest configurability

## RVS 1.3.0 for ROCm 7.1.1

### Added

- Support for different test levels with `-r` option for MI3XXX.
- Set compute type for DGEMM operations in MI350X and MI355X.

## RVS 1.3.0 for ROCm 7.1.0

### Added

- Added test summary and system overview.
- NPS2/DPX partition mode support for MI350X and MI355X.
- Support for Azure Linux and Alibaba Linux.
- Individual subtest configurability in Babel.

## RVS 1.2.0 for ROCm 7.0.2

### Added

- Support for Amazon Linux.

### Changed

- Update gst conf. files for MI350X and MI355X.
- Change GEMM execution method during ramp-up.

## RVS 1.2.0 for ROCm 7.0.1

### Added

- Support for new platform: RX9060

## RVS 1.2.0 for ROCm 7.0.0

### Added

- Support for new platforms: MI350X and MI355X.
- Introduced rotating buffer mechanism for GEMM operations.
- Support for read and write tests in Babel.
- Support for new platforms: RX9070 and RX9070GRE.

### Changed

- Migrated SMI API usage from `rocm-smi` to `amd-smi`.
- Updated FP8 GEMM operations to use hipBLASLt instead of rocBLAS.

## RVS 1.1.0 for ROCm 6.4.2

### Added

- NPS2/DPX and NPS4/CPX partition modes support for MI300X.

## RVS 1.1.0 for ROCm 6.4.0

### Added

- Configuration files for MI210.
- Support for OCP fp8 datatype.
- Support for new platform MI308X-HF.
- GPU index based cli. execution.

### Changed

- json logging with updated schema.
- Updated babel conf. files for MI308X and MI308X-HF.

## RVS 1.1.0 for ROCm 6.3.0

### Added

- Support for hipBLASLT blas library and option to select blas library in conf. file.
- Added Babel, thermal and performance benchmark test for MI308X.
- Support for new platform MI325X.

### Changed

- Babel parameters made runtime configurable.

## RVS 1.0.0 for ROCm 6.2.0

### Added

- Gemm self-check and accuracy-check support for checking consistency & accuracy of gemm output.
- Trignometric float & random integer matrix data initialization support.
- IET (power) stress test for MI300A.
- IET (power transition) test for MI300X.

### Changed

- Updated GST performance benchmark test for better numbers.

## RVS 1.0.0 for ROCm 6.1.0

### Added

- Support data types (BF16 and FP8) based GEMM operations in GPU Stress Test (GST) module.
- Babel test for MI300X.

### Changed

- Updated pebb & pbqt logs to include PCI BDF.

## RVS 1.0.0 for ROCm 6.0.0

### Added

- Support for Mariner OS
- Support for gfx941 & gfx942
- Navi31 and Navi32 specific configurations
- GST stress test support for MI300X

## RVS 1.0.0 for ROCm 5.7.0

### Added

- Introduced new RVS interface APIs enabling test execution from external components.
- Added new `device_index` property for conf. file.

### Changed

- Moved all static internal libraries to a single public shared library (rvslib).
- Use HIP stream callback mechanism for gemm operations completion (instead of polling).

### Removed

- yaml-cpp source download and build removed from RVS cmake build.

### Optimized

- In GST and IET modules, use of callback mechanism instead of polling for HIP stream reduced the CPU utilization %.

