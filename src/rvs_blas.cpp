/********************************************************************************
 *
 * Copyright (c) 2018-2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * MIT LICENSE:
 * Permission is hereby granted, free of charge, to any person obtaining a copy of
 * this software and associated documentation files (the "Software"), to deal in
 * the Software without restriction, including without limitation the rights to
 * use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies
 * of the Software, and to permit persons to whom the Software is furnished to do
 * so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in all
 * copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 *
 *******************************************************************************/
#include "include/rvs_blas.h"
#include "include/rvsloglp.h"

#include <time.h>
#include <cassert>
#include <cstring>
#include <iostream>
#include <cmath>
#include <random>
#include <thread>
#include <atomic>
#include <algorithm>

#include <mxDataGenerator/PreSwizzle.hpp>

#if(defined(RVS_ROCBLAS_VERSION_FLAT) && (RVS_ROCBLAS_VERSION_FLAT >= 3001000 && RVS_ROCBLAS_VERSION_FLAT < 5000000))
  #define RVS_ROCBLAS_HAS_F8_DATATYPES 1
#endif

/* ============================================================================================ */
// Random number generator
using rvsblas_rng_t = std::mt19937;

// Random number generator
rvsblas_rng_t rvsblas_seed(69069); // A fixed seed to start at

// This records the main thread ID at startup
std::thread::id rvsblas_main_thread_id = std::this_thread::get_id();

// Rewrites compact [mn][kblocks] scales in place into the padded gfx950 layout
// expected by HIPBLASLT_MATMUL_MATRIX_SCALE_BLK32_UE8M0_32_8_EXT; buf must hold
// DGen::preSwizzleScalesGFX950PaddedSize(mn, kblocks) bytes.
static void preswizzle_scales_gfx950(uint8_t* buf, size_t mn, size_t kblocks)
{
  std::vector<uint8_t> compact(buf, buf + mn * kblocks);
  auto swizzled = DGen::preSwizzleScalesGFX950(compact, {mn, kblocks});
  std::memcpy(buf, swizzled.data(), swizzled.size());
}

// {slow, fast} dimensions of the natural scale buffer written by generateMXInput;
// the K-block index is the fast one when isMatrixA == isTranspose.
static std::pair<size_t, size_t> mx_scale_dims(size_t mn, size_t kblocks, bool is_matrix_a, bool is_transpose)
{
  if(is_matrix_a == is_transpose)
    return {mn, kblocks};
  return {kblocks, mn};
}

// Rewrites natural scales in place into the gfx1250 layout read by its block-scaled
// kernels with HIPBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0; buf must hold
// DGen::preSwizzleScalesGFX1250PaddedSize(slow, fast, mx_block) bytes.
static void preswizzle_scales_gfx1250(uint8_t* buf, size_t slow, size_t fast, size_t mx_block)
{
  std::vector<uint8_t> natural(buf, buf + slow * fast);
  auto swizzled = DGen::preSwizzleScalesGFX1250(natural, slow, fast, mx_block);
  std::memcpy(buf, swizzled.data(), swizzled.size());
}

// For the main thread, we use g_rocblas_seed; for other threads, we start with a different seed but
// deterministically based on the thread id's hash function.
inline rvsblas_rng_t get_seed()
{
  auto tid = std::this_thread::get_id();
  return tid == rvsblas_main_thread_id ? rvsblas_seed
    : rvsblas_rng_t(std::hash<std::thread::id>{}(tid));
}

// For the main thread, we use g_rvsblas_seed; for other threads, we start with a different seed but
// deterministically based on the thread id's hash function.
thread_local rvsblas_rng_t rvsblas_t_rng = get_seed();

thread_local int rvsblas_t_rand_idx;

// length to allow use as bitmask to wraparound
#define RANDLEN 1024
#define RANDWIN 256
#define RANDBUF RANDLEN + RANDWIN
static thread_local int    rvsblas_t_rand_init = 0;
static thread_local float  rvsblas_t_rand_f_array[RANDBUF];
static thread_local double rvsblas_t_rand_d_array[RANDBUF];

/* ============================================================================================ */

#define RANDOM_CT               320000
#define RANDOM_DIV_CT           0.1234

/**
 * @brief class constructor
 * @param _gpu_device_index the gpu that will run the GEMM
 * @param _m matrix A rows
 * @param _n matrix B cols
 * @param _k matrix A/B cols/rows respectively
 * @param transA matrix A transpose operation type
 * @param transB matrix B transpose operation type
 * @param alpha scalar for matrix A*B
 * @param beta scalar for matrix C
 * @param lda leading dimension for matrix A
 * @param ldb leading dimension for matrix B
 * @param ldc leading dimension for matrix C
 * @param _ops_type type of BLAS operation to test with
 */
rvs_blas::rvs_blas(int _gpu_device_index, int _m, int _n, int _k, std::string _matrix_init, int transA, int transB,
    float alpha , float beta, int lda, int ldb, int ldc, int ldd,
    std::string _ops_type, std::string _data_type, std::string _gemm_mode, int _batch_size,
    uint64_t _stride_a, uint64_t _stride_b, uint64_t _stride_c, uint64_t _stride_d,
    std::string _blas_source, std::string _compute_type, std::string _out_data_type,
    std::string _scale_a, std::string _scale_b, uint32_t rotating, uint64_t _hot_calls)
  : gpu_device_index(_gpu_device_index)
  , ops_type(_ops_type)
  , data_type(_data_type)
  , out_data_type(_out_data_type)
  , m(_m), n(_n), k(_k)
  , size_a(0), size_b(0), size_c(0), size_d(0)
  , total_rotating_size(0)
  , matrix_init(_matrix_init)
  , da(nullptr), db(nullptr), dc(nullptr), dd(nullptr)
  , ha(nullptr), hb(nullptr), hc(nullptr)
  , dsa(nullptr), dsb(nullptr)
  , hsa(nullptr), hsb(nullptr)
  , hco(nullptr), hpo(nullptr)
  , hout(nullptr), hdout(nullptr)
  , hip_stream(nullptr)
  , hiprand_generator(nullptr)
  , blas_handle(nullptr)
  , is_handle_init(false)
  , is_error(false)
  , check_count(1)
  , matrix_seed(0)
  , crc_ref(0)
  , last_crc(0)
  , accumulated_crc(0xFFFFFFFFu)
  , crc_ref_valid(false)
  , hcrc_buf(nullptr)
  , hcrc_buf_bytes(0)
  , ref_buf(nullptr)
  , ref_buf_bytes(0)
  , crc_total_bytes(0)
  , gemm_mode(_gemm_mode)
  , batch_size(_batch_size)
  , stride_a(_stride_a), stride_b(_stride_b), stride_c(_stride_c), stride_d(_stride_d)
  , blas_source(_blas_source)
  , compute_type(_compute_type)
  , hbl_handle(nullptr)
  , hbl_layout_a(nullptr), hbl_layout_b(nullptr)
  , hbl_layout_c(nullptr), hbl_layout_d(nullptr)
  , block_count(1)
  , hbl_scale_a(_scale_a)
  , hbl_scale_b(_scale_b)
  , hbl_scale_a_size(0)
  , hbl_scale_b_size(0)
  , hbl_workspace(nullptr)
  , hot_calls(_hot_calls)
{

  if (blas_source == "rocblas") {

    // Matrix a & b transpose
    transa = (transA == 0) ? rocblas_operation_none : rocblas_operation_transpose;
    transb = (transB == 0) ? rocblas_operation_none : rocblas_operation_transpose;

    // minimum leading dimensions
    rocblas_int min_lda = transA == rocblas_operation_none ? m : k;
    rocblas_int min_ldb = transB == rocblas_operation_none ? k : n;
    rocblas_int min_ldc = m;
    rocblas_int min_ldd = m;

    // setting actual leading dimensions
    blas_lda_offset = (lda < min_lda) ? min_lda : lda;
    blas_ldb_offset = (ldb < min_ldb) ? min_ldb : ldb;
    blas_ldc_offset = (ldc < min_ldc) ? min_ldc : ldc;
    blas_ldd_offset = (ldd < min_ldd) ? min_ldd : ldd;

    // Setting matrix a, b & c sizes
    size_a = (transa == rocblas_operation_none) ? size_t(k) * blas_lda_offset : size_t(m) * blas_lda_offset;
    size_b = (transb == rocblas_operation_none) ? size_t(n) * blas_ldb_offset : size_t(k) * blas_ldb_offset;
    size_c = size_t(n) * blas_ldc_offset;

    // gemm based on data type, size of output matrix d.
    if (!data_type.empty()) {
      size_d = size_t(n) * blas_ldd_offset;
    }

    if(gemm_mode == "strided_batched") {

      if(stride_a == 0)
        stride_a = (transA == rocblas_operation_none) ? blas_lda_offset * k : blas_lda_offset * m;

      if(stride_b == 0)
        stride_b = (transB == rocblas_operation_none) ? blas_ldb_offset * n : blas_ldb_offset * k;

      if(stride_c == 0)
        stride_c = blas_ldc_offset * n;

      if(stride_d == 0)
        stride_d = blas_ldd_offset * n;

      size_a = (batch_size == 0) ? size_a : size_a + stride_a * (batch_size - 1);
      size_b = (batch_size == 0) ? size_b : size_b + stride_b * (batch_size - 1);
      size_c = (batch_size == 0) ? size_c : size_c + stride_c * (batch_size - 1);

      if (!data_type.empty()) {
        size_d = (batch_size == 0) ? size_d : size_d + stride_d * (batch_size - 1);
      }
    }

    size_t in_bytes = sizeof(float);
    size_t out_bytes = sizeof(float);
    if (ops_type == "dgemm") {
      in_bytes = out_bytes = sizeof(double);
    } else if (ops_type == "hgemm") {
      in_bytes = out_bytes = sizeof(rocblas_half);
    } else if (ops_type != "sgemm" && !data_type.empty()) {
      hipDataType in_type = datatype_to_hip_datatype(data_type);
      if (in_type != RVS_BLAS_HIP_DATATYPE_INVALID)
        in_bytes = get_hipdatatype_size(in_type);
      if (!out_data_type.empty()) {
        hipDataType out_type = datatype_to_hip_datatype(out_data_type);
        if (out_type != RVS_BLAS_HIP_DATATYPE_INVALID)
          out_bytes = get_hipdatatype_size(out_type);
      } else {
        out_bytes = in_bytes;
      }
    }

    // C is the output when D is not a separate buffer.
    size_t out_elems = (size_d != 0) ? size_d : size_c;
    uint64_t size_c_bytes = (beta == 0) ? 0 : size_c * out_bytes;
    total_rotating_size = size_a * in_bytes + size_b * in_bytes
        + size_c_bytes + out_elems * out_bytes;
  }
  else if (blas_source == "hipblaslt") {

    // Matrix a & b transpose
    hbl_trans_a = (transA == 0) ? HIPBLAS_OP_N  : HIPBLAS_OP_T;
    hbl_trans_b = (transB == 0) ? HIPBLAS_OP_N : HIPBLAS_OP_T;

    // minimum leading dimensions
    int64_t min_lda = (hbl_trans_a == HIPBLAS_OP_N) ? m : k;
    int64_t min_ldb = (hbl_trans_b == HIPBLAS_OP_N) ? k : n;
    int64_t min_ldc = m;
    int64_t min_ldd = m;

    hbl_row_a = (hbl_trans_a == HIPBLAS_OP_N) ? m : k;
    hbl_col_a = (hbl_trans_a == HIPBLAS_OP_N) ? k : m;

    hbl_row_b = (hbl_trans_b == HIPBLAS_OP_N) ? k : n;
    hbl_col_b = (hbl_trans_b == HIPBLAS_OP_N) ? n : k;

    // setting actual leading dimensions
    hbl_lda_offset = ((int64_t)lda < min_lda) ? min_lda : (int64_t)lda;
    hbl_ldb_offset = ((int64_t)ldb < min_ldb) ? min_ldb : (int64_t)ldb;
    hbl_ldc_offset = ((int64_t)ldc < min_ldc) ? min_ldc : (int64_t)ldc;
    hbl_ldd_offset = ((int64_t)ldd < min_ldd) ? min_ldd : (int64_t)ldd;

    // Setting matrix a, b & c sizes
    size_a = (hbl_trans_a == HIPBLAS_OP_N) ? size_t(k) * hbl_lda_offset : size_t(m) * hbl_lda_offset;
    size_b = (hbl_trans_b == HIPBLAS_OP_N) ? size_t(n) * hbl_ldb_offset : size_t(k) * hbl_ldb_offset;
    size_c = size_t(n) * hbl_ldc_offset;

    // gemm based on data type, size of output matrix d.
    if (!data_type.empty()) {
      size_d = size_t(n) * hbl_ldd_offset;
    }

    if(hbl_scale_a == "block")
      hbl_scale_a_size = (m * k) / (hbl_scale_a_block_row * hbl_scale_a_block_col);

    if(hbl_scale_b == "block")
      hbl_scale_b_size = (k * n) / (hbl_scale_b_block_row * hbl_scale_b_block_col);

    // Get hip data type
    hbl_datatype = datatype_to_hip_datatype(data_type);
    if(RVS_BLAS_HIP_DATATYPE_INVALID == hbl_datatype) {
      is_error = true;
      std::cout << "\n Invalid data-type !!!" << "\n";
      return;
    }

    // output hip data type
    if (!out_data_type.empty()) {

      hbl_out_datatype = datatype_to_hip_datatype(out_data_type);
      if(RVS_BLAS_HIP_DATATYPE_INVALID == hbl_out_datatype) {
        is_error = true;
        std::cout << "\n Invalid output data-type !!!" << "\n";
        return;
      }
    }
    else {
      hbl_out_datatype = hbl_datatype;
    }

    // Get hipblas compute type
    hbl_computetype = computetype_to_hipblas_computetype(compute_type);
    if(RVS_BLAS_HIPBLAS_COMPUTETYPE_INVALID == hbl_computetype) {
      is_error = true;
      std::cout << "\n Invalid compute-type !!!" << "\n";
      return;
    }

    // Get the GPU gfx arch.
    hipDeviceProp_t props;
    if(hipGetDeviceProperties(&props, gpu_device_index) == hipSuccess) {
      std::string arch(props.gcnArchName);
      gfx_arch = arch.substr(0, arch.find(':'));
    }

    // The pre-swizzled scale layout, its padding and the hipBLASLt kernels that read it
    // are specific to each architecture.
    if(hbl_scale_a == "block_preswizzle" || hbl_scale_b == "block_preswizzle") {
      bool is_mx = (data_type == "fp4_r" || data_type == "fp6_e3m2_r" || data_type == "fp6_e2m3_r" ||
          data_type == "mxfp8_e4m3_r" || data_type == "mxfp8_e5m2_r");
      if(hbl_scale_a != hbl_scale_b || !is_mx || k % 32 != 0) {
        is_error = true;
        std::cout << "\n Invalid block_preswizzle config: needs scale_a and scale_b block_preswizzle, "
          << "an MX data type and k a multiple of 32 !!!" << "\n";
        return;
      }

      if(gfx_arch == "gfx950") {
        // hipBLASLt has gfx950 pre-swizzled scale kernels only for TN fp4 with bf16 output.
        if(data_type != "fp4_r" || out_data_type != "bf16_r" ||
            hbl_trans_a != HIPBLAS_OP_T || hbl_trans_b != HIPBLAS_OP_N) {
          is_error = true;
          std::cout << "\n Invalid block_preswizzle config: gfx950 needs fp4_r data, bf16_r output, "
            << "transa 1 and transb 0 !!!" << "\n";
          return;
        }
        hbl_scale_a_size = DGen::preSwizzleScalesGFX950PaddedSize(m, k / hbl_scale_a_block_row);
        hbl_scale_b_size = DGen::preSwizzleScalesGFX950PaddedSize(n, k / hbl_scale_b_block_col);
      }
      else if(gfx_arch == "gfx1250") {
        auto [slow_a, fast_a] = mx_scale_dims(m, k / hbl_scale_a_block_row, true, hbl_trans_a == HIPBLAS_OP_T);
        auto [slow_b, fast_b] = mx_scale_dims(n, k / hbl_scale_b_block_col, false, hbl_trans_b == HIPBLAS_OP_T);
        hbl_scale_a_size = DGen::preSwizzleScalesGFX1250PaddedSize(slow_a, fast_a, hbl_scale_a_block_row);
        hbl_scale_b_size = DGen::preSwizzleScalesGFX1250PaddedSize(slow_b, fast_b, hbl_scale_b_block_col);
      }
      else {
        is_error = true;
        std::cout << "\n Invalid block_preswizzle config: supported on gfx950 and gfx1250 only, found '"
          << gfx_arch << "' !!!" << "\n";
        return;
      }
    }

      uint64_t size_c_bytes = (beta == 0) ? 0 : size_c * get_hipdatatype_size(hbl_out_datatype);

      total_rotating_size
        = size_a * get_hipdatatype_size(hbl_datatype) + size_b * get_hipdatatype_size(hbl_datatype)
        + size_c_bytes + size_d * get_hipdatatype_size(hbl_out_datatype)
        + hbl_scale_a_size * get_hipdatatype_size(HIP_R_8U)
        + hbl_scale_b_size * get_hipdatatype_size(HIP_R_8U);

      block_count = std::max((uint64_t)1,
          std::min(hot_calls, (uint64_t)std::ceil((float)(rotating * 1024 * 1024) / total_rotating_size)));

  }
  else {
    is_error = true;
    std::cout << "\n Invalid blas source !!!" << "\n";
    return;
  }

  //setting alpha and beta val
  blas_alpha_val = alpha;
  blas_beta_val = beta;

  if (allocate_host_matrix_mem()) {
    if (!init_gpu_device())
      is_error = true;
  } else {
    is_error = true;
  }
}

/**
 * @brief class destructor
 */
rvs_blas::~rvs_blas() {
    release_host_matrix_mem();
    release_gpu_matrix_mem();
}

/**
 * @brief selects GPU device, allocates GPU memory, creates a rocBlas
 * handle and get a reference to the rocBlas's stream
 * @return true if everything went fine, otherwise false
 */
bool rvs_blas::init_gpu_device(void) {

  // select GPU device & allocate memory
  if (hipSetDevice(gpu_device_index) != hipSuccess) {
    // cannot select the given GPU device
    return false;
  }

  if (hipStreamCreate(&hip_stream) != hipSuccess) {
    std::cout << "\n hipStreamCreate() failed !!!" << "\n";
    return false;
  }

  if (!allocate_gpu_matrix_mem()) {
    std::cout << "\n allocate_gpu_matrix_mem() failed !!!" << "\n";
    return false;
  }

  if (blas_source == "rocblas") {

    // rocblas initialize
    rocblas_initialize();

    if (rocblas_create_handle(&blas_handle) != rocblas_status_success) {
      std::cout << "\n rocblas_create_handle() failed !!!" << "\n";
      return false;
    }

    if (rocblas_set_stream(blas_handle, hip_stream) != rocblas_status_success) {
      std::cout << "\n rocblas_set_stream() failed !!!" << "\n";
      return false;
    }
  }
  else if (blas_source == "hipblaslt") {

    // Create hipblaslt handle
    if(hipblasLtCreate(&hbl_handle) != HIPBLAS_STATUS_SUCCESS) {
      std::cout << "\n hipblasLtCreate() failed !!!" << "\n";
      return false;
    }

    // Create Matrix Layouts
    if(hipblasLtMatrixLayoutCreate(&hbl_layout_a, hbl_datatype, hbl_row_a, hbl_col_a, hbl_lda_offset) != HIPBLAS_STATUS_SUCCESS) {
      std::cout << "\nLayout_A hipblasLtMatrixLayoutCreate() failed !!!" << "\n";
      return false;
    }

    if(hipblasLtMatrixLayoutCreate(&hbl_layout_b, hbl_datatype, hbl_row_b, hbl_col_b, hbl_ldb_offset) != HIPBLAS_STATUS_SUCCESS) {
      std::cout << "\nLayout_B hipblasLtMatrixLayoutCreate() failed !!!" << "\n";
      return false;
    }

    if(hipblasLtMatrixLayoutCreate(&hbl_layout_c, hbl_out_datatype, m, n, hbl_ldc_offset) != HIPBLAS_STATUS_SUCCESS) {
      std::cout << "\nLayout_C hipblasLtMatrixLayoutCreate() failed !!!" << "\n";
      return false;
    }

    if(hipblasLtMatrixLayoutCreate(&hbl_layout_d, hbl_out_datatype, m, n, hbl_ldd_offset) != HIPBLAS_STATUS_SUCCESS) {
      std::cout << "\nLayout_D hipblasLtMatrixLayoutCreate() failed !!!" << "\n";
      return false;
    }

    hbl_matmul.resize(block_count);

    for(int i = 0; i < block_count; i++) {

      // Create Matrix Multiplication descriptor & set attributes
      if(hipblasLtMatmulDescCreate(&hbl_matmul[i], hbl_computetype, HIP_R_32F) != HIPBLAS_STATUS_SUCCESS) {
        std::cout << "\nhipblasLtMatmulDescCreate() failed !!!" << "\n";
        return false;
      }

      if(hipblasLtMatmulDescSetAttribute(hbl_matmul[i], HIPBLASLT_MATMUL_DESC_COMPUTE_INPUT_TYPE_A_EXT, &hbl_datatype, sizeof(void*)) != HIPBLAS_STATUS_SUCCESS) {
        std::cout << "\nhipblasLtMatmulDescSetAttribute() failed !!!" << "\n";
        return false;
      }

      if(hipblasLtMatmulDescSetAttribute(hbl_matmul[i], HIPBLASLT_MATMUL_DESC_COMPUTE_INPUT_TYPE_B_EXT, &hbl_datatype, sizeof(void*)) != HIPBLAS_STATUS_SUCCESS) {
        std::cout << "\nhipblasLtMatmulDescSetAttribute() failed !!!" << "\n";
        return false;
      }

      if(hipblasLtMatmulDescSetAttribute(hbl_matmul[i], HIPBLASLT_MATMUL_DESC_TRANSA, &hbl_trans_a, sizeof(int32_t)) != HIPBLAS_STATUS_SUCCESS) {
        std::cout << "\nhipblasLtMatmulDescSetAttribute() failed !!!" << "\n";
        return false;
      }

      if(hipblasLtMatmulDescSetAttribute(hbl_matmul[i], HIPBLASLT_MATMUL_DESC_TRANSB, &hbl_trans_b, sizeof(int32_t)) != HIPBLAS_STATUS_SUCCESS) {
        std::cout << "\nhipblasLtMatmulDescSetAttribute() failed !!!" << "\n";
        return false;
      }

      if(hbl_scale_a == "block" || hbl_scale_a == "block_preswizzle")
      {
        hipblasLtMatmulDescSetAttribute(hbl_matmul[i], HIPBLASLT_MATMUL_DESC_A_SCALE_POINTER, &dsa, sizeof(void*));

        auto mode = (hbl_scale_a == "block_preswizzle" && gfx_arch == "gfx950")
          ? HIPBLASLT_MATMUL_MATRIX_SCALE_BLK32_UE8M0_32_8_EXT : HIPBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0;
        hipblasLtMatmulDescSetAttribute(hbl_matmul[i], HIPBLASLT_MATMUL_DESC_A_SCALE_MODE, &mode, sizeof(uint32_t));
      }

      if(hbl_scale_b == "block" || hbl_scale_b == "block_preswizzle")
      {
        hipblasLtMatmulDescSetAttribute(hbl_matmul[i], HIPBLASLT_MATMUL_DESC_B_SCALE_POINTER, &dsb, sizeof(void*));

        auto mode = (hbl_scale_b == "block_preswizzle" && gfx_arch == "gfx950")
          ? HIPBLASLT_MATMUL_MATRIX_SCALE_BLK32_UE8M0_32_8_EXT : HIPBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0;
        hipblasLtMatmulDescSetAttribute(hbl_matmul[i], HIPBLASLT_MATMUL_DESC_B_SCALE_MODE, &mode, sizeof(uint32_t));
      }
    }

    // Request only 1 algorithm
    constexpr int request_algo_count = 1;
    int returned_algo_count = 0;

    // Set max. workspace size to 32MB
    constexpr size_t max_workspace_size = 32 * 1024 * 1024;

    hipblasLtMatmulPreference_t pref;

    if(hipblasLtMatmulPreferenceCreate(&pref) != HIPBLAS_STATUS_SUCCESS) {
      std::cout << "\nhipblasLtMatmulPreferenceCreate() failed !!!" << "\n";
      return false;
    }

    if(hipblasLtMatmulPreferenceSetAttribute(pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
          &max_workspace_size, sizeof(max_workspace_size)) != HIPBLAS_STATUS_SUCCESS) {
      std::cout << "\nhipblasLtMatmulPreferenceSetAttribute() failed !!!" << "\n";
      return false;
    }

    if(hipblasLtMatmulAlgoGetHeuristic(hbl_handle,
          hbl_matmul[0],
          hbl_layout_a,
          hbl_layout_b,
          hbl_layout_c,
          hbl_layout_d,
          pref,
          request_algo_count,
          &hbl_heuristic_result,
          &returned_algo_count) != HIPBLAS_STATUS_SUCCESS) {

      std::cout << "\nError in hipblasLtMatmulAlgoGetHeuristic() !!!" << "\n";
      hipblasLtMatmulPreferenceDestroy(pref);
      return false;
    }

    hipblasLtMatmulPreferenceDestroy(pref);

    if(returned_algo_count != request_algo_count) {
      std::cout << "\nIncorrect Heuristic algo. count !!!" << "\n";
      return false;
    }

    if(hbl_heuristic_result.workspaceSize) {
      // Allocate workspace for matrix multiplication
      (void)hipMalloc(&hbl_workspace, hbl_heuristic_result.workspaceSize);
    }
  }
  else {
    std::cout << "\n Invalid blas source type !!!" << "\n";
    return false;
  }

  if("hiprand" == matrix_init) {

    // Create hipRAND generator, assign stream.
    if(hiprandCreateGenerator(&hiprand_generator, HIPRAND_RNG_PSEUDO_DEFAULT) != HIPRAND_STATUS_SUCCESS) {
      std::cout << "\n hiprandCreateGenerator() failed !!!" << "\n";
      return false;
    }

    if(hiprandSetStream(hiprand_generator, hip_stream) != HIPRAND_STATUS_SUCCESS) {
      std::cout << "\n hiprandSetStream() failed !!!" << "\n";
      return false;
    }
  }

  is_handle_init = true;
  return true;
}

template <typename Ti, typename To>
bool rvs_blas::copy_data_to_gpu(void) {

  for(int i = 0; i < block_count; i++) {

    if (da) {
      void * da_p = (uint8_t *)da + (i * sizeof(Ti) * size_a);
      if (hipMemcpy(da_p, ha, sizeof(Ti) * size_a, hipMemcpyHostToDevice)
          != hipSuccess) {
        is_error = true;
        return false;
      }
    }

    if (db) {
      void * db_p = (uint8_t *)db + (i * sizeof(Ti) * size_b);
      if (hipMemcpy(db_p, hb, sizeof(Ti) * size_b, hipMemcpyHostToDevice)
          != hipSuccess) {
        is_error = true;
        return false;
      }
    }

    if (dc) {
      void * dc_p = (uint8_t *)dc + (i * sizeof(To) * size_c);
      if (hipMemcpy(dc_p, hc, sizeof(To) * size_c, hipMemcpyHostToDevice)
          != hipSuccess) {
        is_error = true;
        return false;
      }
    }

    if (dsa) {
      void * dsa_p = (uint8_t *)dsa + (i * sizeof(uint8_t) * hbl_scale_a_size);
      if (hipMemcpy(dsa_p, hsa, sizeof(uint8_t) * hbl_scale_a_size, hipMemcpyHostToDevice)
          != hipSuccess) {
        is_error = true;
        return false;
      }
    }

    if (dsb) {
      void * dsb_p = (uint8_t *)dsb + (i * sizeof(uint8_t) * hbl_scale_b_size);
      if (hipMemcpy(dsb_p, hsb, sizeof(uint8_t) * hbl_scale_b_size, hipMemcpyHostToDevice)
          != hipSuccess) {
        is_error = true;
        return false;
      }
    }
  }

  is_error = false;
  return true;
}

/**
 * @brief copy data matrix from host to gpu
 * @return true if everything went fine, otherwise false
 */
bool rvs_blas::copy_data_to_gpu(void) {

  if("hiprand" == matrix_init) {

    // hipRAND no need for allocation in host memory, so no host to device copy !
    return true;
  }

  if(ops_type == "sgemm") {
    return copy_data_to_gpu<float, float>();
  }

  if(ops_type == "dgemm") {
    return copy_data_to_gpu<double, double>();
  }

  if(ops_type == "hgemm") {
    return copy_data_to_gpu<rocblas_half, rocblas_half>();
  }

  if(data_type == "fp4_r" || data_type == "fp6_e3m2_r" || data_type == "fp6_e2m3_r" ||
      data_type == "mxfp8_e4m3_r" || data_type == "mxfp8_e5m2_r") {

    if (blas_source == "hipblaslt") {
      return copy_data_to_gpu<uint8_t, float>();
    }
  }

  if(data_type == "fp8_r") {
    if (blas_source == "rocblas") {
#if RVS_ROCBLAS_HAS_F8_DATATYPES
      return copy_data_to_gpu<rocblas_f8, rocblas_f8>();
#else
      return true;
#endif
    }
    else if (blas_source == "hipblaslt") {
      return copy_data_to_gpu<hipblaslt_f8, float>();
    }
  }

  if(data_type == "fp8_e4m3_r") {
    return copy_data_to_gpu<hipblaslt_f8, float>();
  }

  if(data_type == "fp8_e5m2_r") {
    return copy_data_to_gpu<hipblaslt_bf8, float>();
  }

  if(data_type == "fp16_r") {
    if (blas_source == "rocblas") {
      return copy_data_to_gpu<rocblas_half, rocblas_half>();
    }
    else if (blas_source == "hipblaslt") {
      return copy_data_to_gpu<hipblasLtHalf, hipblasLtHalf>();
    }
  }

  if(data_type == "bf16_r") {
    if (blas_source == "rocblas") {
      return copy_data_to_gpu<rocblas_bfloat16, rocblas_bfloat16>();
    }
    else if (blas_source == "hipblaslt") {
      return copy_data_to_gpu<hipblasLtBfloat16, hipblasLtBfloat16>();
    }
  }

  if(data_type == "i8_r") {
    return copy_data_to_gpu<int8_t, int8_t>();
  }

  if(data_type == "fp32_r") {
    return copy_data_to_gpu<float, float>();
  }

  if(data_type == "fp64_r") {
    return copy_data_to_gpu<double, double>();
  }

  is_error = false;
  return true;
}

template <typename Ti, typename To>
bool rvs_blas::allocate_gpu_matrix_mem(void) {

  if (hipMalloc(&da, size_a * sizeof(Ti) * block_count) != hipSuccess)
    return false;
  if (hipMalloc(&db, size_b * sizeof(Ti) * block_count) != hipSuccess)
    return false;
  if (hipMalloc(&dc, size_c * sizeof(To) * block_count) != hipSuccess)
    return false;

  if(size_d)
    if (hipMalloc(&dd, size_d * sizeof(To) * block_count) != hipSuccess)
      return false;

  if(hbl_scale_a_size != 0)
    if (hipMalloc(&dsa, hbl_scale_a_size * sizeof(uint8_t) * block_count) != hipSuccess)
      return false;

  if(hbl_scale_b_size != 0)
    if (hipMalloc(&dsb, hbl_scale_b_size * sizeof(uint8_t) * block_count) != hipSuccess)
      return false;

  return true;
}

/**
 * @brief allocates memory (for matrix multiplication) on the selected GPU
 * @return true if everything went fine, otherwise false
 */
bool rvs_blas::allocate_gpu_matrix_mem(void) {

  if(ops_type == "sgemm") {
    return allocate_gpu_matrix_mem<float, float>();
  }

  if(ops_type == "dgemm") {
    return allocate_gpu_matrix_mem<double, double>();
  }

  if(ops_type == "hgemm") {
    return allocate_gpu_matrix_mem<rocblas_half, rocblas_half>();
  }

  if(data_type == "fp4_r" || data_type == "fp6_e3m2_r" || data_type == "fp6_e2m3_r" ||
      data_type == "mxfp8_e4m3_r" || data_type == "mxfp8_e5m2_r") {

    if (blas_source == "hipblaslt") {
      return allocate_gpu_matrix_mem<uint8_t, float>();
    }
  }

  if(data_type == "fp8_r") {
    if (blas_source == "rocblas") {
#if RVS_ROCBLAS_HAS_F8_DATATYPES
      return allocate_gpu_matrix_mem<rocblas_f8, rocblas_f8>();
#else 
      return true;
#endif
    }
    else if (blas_source == "hipblaslt") {
      return allocate_gpu_matrix_mem<hipblaslt_f8, float>();
    }
  }

  if(data_type == "fp8_e4m3_r") {
    return allocate_gpu_matrix_mem<hipblaslt_f8, float>();
  }

  if(data_type == "fp8_e5m2_r") {
    return allocate_gpu_matrix_mem<hipblaslt_bf8, float>();
  }

  if(data_type == "fp16_r") {
    if (blas_source == "rocblas") {
      return allocate_gpu_matrix_mem<rocblas_half, rocblas_half>();
    }
    else if (blas_source == "hipblaslt") {
      return allocate_gpu_matrix_mem<hipblasLtHalf, hipblasLtHalf>();
    }
  }

  if(data_type == "bf16_r") {
    if (blas_source == "rocblas") {
      return allocate_gpu_matrix_mem<rocblas_bfloat16, rocblas_bfloat16>();
    }
    else if (blas_source == "hipblaslt") {
      return allocate_gpu_matrix_mem<hipblasLtBfloat16, hipblasLtBfloat16>();
    }
  }

  if(data_type == "i8_r") {
    return allocate_gpu_matrix_mem<int8_t, int8_t>();
  }

  if(data_type == "fp32_r") {
    return allocate_gpu_matrix_mem<float, float>();
  }

  if(data_type == "fp64_r") {
    return allocate_gpu_matrix_mem<double, double>();
  }

  return true;
}

/**
 * @brief gets steady clock time since epoch in microseconds
 */
double rvs_blas::get_time_us(void) {

  // Get steady clock now
  auto now = std::chrono::steady_clock::now();

  // Get duration since epoch in microseconds
  auto duration
    = std::chrono::duration_cast<std::chrono::microseconds>(now.time_since_epoch()).count();

  return (static_cast<double>(duration));
}

/**
 * Override the matrix generation seed so all GPU workers receive identical
 * input matrices (required for a valid cross-GPU CRC comparison).
 * Call this after construction but before generate_random_matrix_data().
 */
void rvs_blas::set_matrix_seed(uint64_t seed) {
  matrix_seed = seed;

  // hiprand path: re-seed the on-device generator.
  if (matrix_seed != 0 && hiprand_generator != nullptr) {
    if (hiprandSetPseudoRandomGeneratorSeed(hiprand_generator, matrix_seed)
        != HIPRAND_STATUS_SUCCESS) {
      std::cout << "\n hiprandSetPseudoRandomGeneratorSeed() failed !!!" << "\n";
    }
  }

  // "rand" path: rvsblas_t_rng is thread_local and seeded by thread-ID hash,
  // which differs across GPU worker threads.  Re-seed it here with the shared
  // matrix_seed so that every GPU generates an identical random matrix when
  // matrix_init == "rand".  Also clear the pre-filled cache used by
  // rvsblas_uniform_int_1_10() so it is rebuilt from the new seed.
  if (matrix_seed != 0) {
    rvsblas_t_rng.seed(static_cast<rvsblas_rng_t::result_type>(matrix_seed));
    rvsblas_t_rand_init = 0;   // force cache refill from the new seed
  }
}

/**
 * @brief releases GPU mem & destroys the rocBlas handle
 */
void rvs_blas::release_gpu_matrix_mem(void) {

  if (da)
    (void)hipFree(da);
  if (db)
    (void)hipFree(db);
  if (dc)
    (void)hipFree(dc);
  if (dd)
    (void)hipFree(dd);

  if (dsa)
    (void)hipFree(dsa);
  if (dsb)
    (void)hipFree(dsb);

  if (is_handle_init) {

    if(blas_handle)
      rocblas_destroy_handle(blas_handle);

    if(hiprand_generator)
      hiprandDestroyGenerator(hiprand_generator);

    (void)hipStreamDestroy(hip_stream);

    if(hbl_layout_a)
      hipblasLtMatrixLayoutDestroy(hbl_layout_a);
    if(hbl_layout_b)
      hipblasLtMatrixLayoutDestroy(hbl_layout_b);
    if(hbl_layout_c)
      hipblasLtMatrixLayoutDestroy(hbl_layout_c);
    if(hbl_layout_d)
      hipblasLtMatrixLayoutDestroy(hbl_layout_d);

    if(!hbl_matmul.empty()) {
      for(int i = 0; i < block_count; i++) {
        hipblasLtMatmulDescDestroy(hbl_matmul[i]);
      }
    }

    if(hbl_workspace)
      (void)hipFree(hbl_workspace);

    if(hbl_handle)
      hipblasLtDestroy(hbl_handle);
  }
}

/**
 * @brief allocate host matrix memory
 * @return true if everything went fine, otherwise false
 */
bool rvs_blas::allocate_host_matrix_mem(void) {

  if("hiprand" == matrix_init) {

    // hipRAND no need for allocation in host memory
    return true;
  }

  try {

    if(ops_type == "sgemm") {

      ha = new float[size_a];
      hb = new float[size_b];
      hc = new float[size_c];
    }

    if(ops_type == "dgemm") {

      ha = new double[size_a];
      hb = new double[size_b];
      hc = new double[size_c];
    }

    if(ops_type == "hgemm") {

      ha = new rocblas_half[size_a];
      hb = new rocblas_half[size_b];
      hc = new rocblas_half[size_c];
    }

    if(data_type == "fp4_r" || data_type == "fp6_e3m2_r" || data_type == "fp6_e2m3_r" ||
      data_type == "mxfp8_e4m3_r" || data_type == "mxfp8_e5m2_r") {

      if (blas_source == "hipblaslt") {
        ha = new uint8_t[size_a * block_count];
        hb = new uint8_t[size_b * block_count];
        hc = new float[size_c * block_count];

        if(hbl_scale_a_size != 0)
          hsa = new uint8_t[hbl_scale_a_size * block_count];

        if(hbl_scale_b_size != 0)
          hsb =  new uint8_t[hbl_scale_b_size * block_count];
      }
    }

    if(data_type == "fp8_r") {

      if (blas_source == "rocblas") {
#if RVS_ROCBLAS_HAS_F8_DATATYPES
        ha = new rocblas_f8[size_a];
        hb = new rocblas_f8[size_b];
        hc = new rocblas_f8[size_c];
#else
        ha = new unsigned char[size_a];
        hb = new unsigned char[size_b];
        hc = new unsigned char[size_c];
#endif
      }
      else if (blas_source == "hipblaslt") {
        ha = new hipblaslt_f8[size_a * block_count];
        hb = new hipblaslt_f8[size_b * block_count];
        hc = new float[size_c * block_count];
      }
    }

    if(data_type == "fp8_e4m3_r") {

      ha = new hipblaslt_f8[size_a * block_count];
      hb = new hipblaslt_f8[size_b * block_count];
      hc = new float[size_c * block_count];
    }

    if(data_type == "fp8_e5m2_r") {

      ha = new hipblaslt_bf8[size_a * block_count];
      hb = new hipblaslt_bf8[size_b * block_count];
      hc = new float[size_c * block_count];
    }

    if(data_type == "fp16_r") {

      if (blas_source == "rocblas") {
        ha = new rocblas_half[size_a];
        hb = new rocblas_half[size_b];
        hc = new rocblas_half[size_c];
      }
      else if (blas_source == "hipblaslt") {
        ha = new hipblasLtHalf[size_a * block_count];
        hb = new hipblasLtHalf[size_b * block_count];
        hc = new hipblasLtHalf[size_c * block_count];
      }
    }

    if(data_type == "bf16_r") {

      if (blas_source == "rocblas") {
        ha = new rocblas_bfloat16[size_a];
        hb = new rocblas_bfloat16[size_b];
        hc = new rocblas_bfloat16[size_c];
      }
      else if (blas_source == "hipblaslt") {
        ha = new hipblasLtBfloat16[size_a * block_count];
        hb = new hipblasLtBfloat16[size_b * block_count];
        hc = new hipblasLtBfloat16[size_c * block_count];
      }
    }

    if(data_type == "i8_r") {

      ha = new int8_t[size_a * block_count];
      hb = new int8_t[size_b * block_count];
      hc = new int8_t[size_c * block_count];
    }

    if(data_type == "fp32_r") {

      ha = new float[size_a * block_count];
      hb = new float[size_b * block_count];
      hc = new float[size_c * block_count];
    }

    if(data_type == "fp64_r") {

      ha = new double[size_a * block_count];
      hb = new double[size_b * block_count];
      hc = new double[size_c * block_count];
    }

    return true;
  } catch (std::bad_alloc&) {
    return false;
  }
}

/**
 * @brief releases the host matrix memory
 */
void rvs_blas::release_host_matrix_mem(void) {

  if (ha)
    ::operator delete[](ha);
  if (hb)
    ::operator delete[](hb);
  if (hc)
    ::operator delete[](hc);

  if (hsa)
    ::operator delete[](hsa);
  if (hsb)
    ::operator delete[](hsb);

  if (hpo)
    (void)hipHostFree(hpo);
  if (hco)
    (void)hipHostFree(hco);
  if(hout)
    (void)hipHostFree(hout);
  if(hdout)
    (void)hipHostFree(hdout);
  if(hcrc_buf)
    (void)hipHostFree(hcrc_buf);
  if(ref_buf)
    (void)hipHostFree(ref_buf);
}

/**
 * @brief checks whether all the gemm operations enqueued in the stream is completed
 * @return true if GPU finished with matrix multiplication, otherwise false
 */
bool rvs_blas::is_gemm_op_complete(void) {

  if (is_error)
    return false;

  if(hipStreamSynchronize(hip_stream) != hipSuccess) {
    std::cout << "hipStreamSynchronize() failed !!! for stream " << hip_stream << std::endl;
    return false;
  }

  return true;
}

/**
 * @brief performs the GEMM matrix multiplication operations
 * @return true if GPU was able to enqueue the GEMM operation, otherwise false
 */
bool rvs_blas::run_blas_gemm(uint64_t num_calls) {

  if (is_error)
    return false;

  /* GEMM call iterations loop */
  for(uint64_t i = 0; i < num_calls; i++) {

    if(blas_source == "rocblas") {

      if(ops_type == "sgemm") {

        float alpha = blas_alpha_val, beta = blas_beta_val;

        if(gemm_mode == "strided_batched") {

          if (rocblas_sgemm_strided_batched(blas_handle, transa, transb,
                rvs_blas::m, rvs_blas::n, rvs_blas::k,
                &alpha, (float *)da, blas_lda_offset, stride_a,
                (float *)db, blas_ldb_offset, stride_b, &beta,
                (float *)dc, blas_ldc_offset, stride_c, batch_size) != rocblas_status_success) {
            is_error = true;  // GPU cannot enqueue the gemm
            std::cout << "\nError in rocblas_sgemm_strided_batched() !!!" << "\n";
            return false;
          }
        }
        else {

          if (rocblas_sgemm(blas_handle, transa, transb,
                rvs_blas::m, rvs_blas::n, rvs_blas::k,
                &alpha, (float *)da, blas_lda_offset,
                (float *)db, blas_ldb_offset, &beta,
                (float *)dc, blas_ldc_offset) != rocblas_status_success) {
            is_error = true;  // GPU cannot enqueue the gemm
            std::cout << "\nError in rocblas_sgemm() !!!" << "\n";
            return false;
          }
        }
      }

      if(ops_type == "dgemm") {

        double alpha = blas_alpha_val, beta = blas_beta_val;

        if(gemm_mode == "strided_batched") {

          if (rocblas_dgemm_strided_batched(blas_handle, transa, transb,
                rvs_blas::m, rvs_blas::n, rvs_blas::k,
                &alpha, (double *)da, blas_lda_offset, stride_a,
                (double *)db, blas_ldb_offset, stride_b, &beta,
                (double *)dc, blas_ldc_offset, stride_c, batch_size) != rocblas_status_success) {
            is_error = true;  // GPU cannot enqueue the gemm
            std::cout << "\nError in rocblas_dgemm_strided_batched() !!!" << "\n";
            return false;
          }
        }
        else {
          if (rocblas_dgemm(blas_handle, transa, transb,
                rvs_blas::m, rvs_blas::n, rvs_blas::k,
                &alpha, (double *)da, blas_lda_offset,
                (double *)db, blas_ldb_offset, &beta,
                (double *)dc, blas_ldc_offset) != rocblas_status_success) {
            is_error = true;  // GPU cannot enqueue the gemm
            std::cout << "\nError in rocblas_dgemm() !!!" << "\n";
            return false;
          }
        }
      }

      if(ops_type == "hgemm") {

        _Float16 alpha = (float)blas_alpha_val;
        _Float16 beta = (float)blas_beta_val;

        if(gemm_mode == "strided_batched") {

          if (rocblas_hgemm_strided_batched(blas_handle, transa, transb,
                rvs_blas::m, rvs_blas::n, rvs_blas::k,
                &alpha, (rocblas_half *)da, blas_lda_offset, stride_a,
                (rocblas_half *)db, blas_ldb_offset, stride_b, &beta,
                (rocblas_half *)dc, blas_ldc_offset, stride_c, batch_size) != rocblas_status_success) {
            is_error = true;  // GPU cannot enqueue the gemm
            std::cout << "\nError in rocblas_hgemm_strided_batched() !!!" << "\n";
            return false;
          }
        }
        else {

          if (rocblas_hgemm(blas_handle, transa, transb,
                rvs_blas::m, rvs_blas::n, rvs_blas::k,
                &alpha, (rocblas_half *)da, blas_lda_offset,
                (rocblas_half *)db, blas_ldb_offset, &beta,
                (rocblas_half *)dc, blas_ldc_offset) != rocblas_status_success) {
            is_error = true;  // GPU cannot enqueue the gemm
            std::cout << "\nError in rocblas_hgemm() !!!" << "\n";
            return false;
          }
        }
      }

      if(data_type == "fp8_r") {
#if RVS_ROCBLAS_HAS_F8_DATATYPES
        rocblas_datatype a_type = rocblas_datatype_f8_r;
        rocblas_datatype b_type = rocblas_datatype_f8_r;
        rocblas_datatype c_type = rocblas_datatype_f8_r;
        rocblas_datatype d_type = rocblas_datatype_f8_r;

        rocblas_computetype compute_type = rocblas_compute_type_f32;
        rocblas_gemm_algo algo = rocblas_gemm_algo_standard;
        int32_t sol_index = 0;
        uint32_t flags = 0;

        rocblas_float alpha = (rocblas_float) blas_alpha_val;
        rocblas_float beta = (rocblas_float) blas_beta_val;

        if(gemm_mode == "strided_batched") {

          if (rocblas_gemm_strided_batched_ex3(blas_handle, transa, transb,
                rvs_blas::m, rvs_blas::n, rvs_blas::k, &alpha,
                da, a_type, blas_lda_offset, stride_a,
                db, b_type, blas_ldb_offset, stride_b, &beta,
                dc, c_type, blas_ldc_offset, stride_c,
                dd, d_type, blas_ldd_offset, stride_d, batch_size,
                compute_type, algo, sol_index, flags) != rocblas_status_success) {

            is_error = true;  // GPU cannot enqueue the gemm
            std::cout << "\nError in rocblas_gemm_strided_batched_ex3() !!! " << "\n";
            return false;
          }
        }
        else {

          if (rocblas_gemm_ex3(blas_handle, transa, transb,
                rvs_blas::m, rvs_blas::n, rvs_blas::k, &alpha,
                da, a_type, blas_lda_offset,
                db, b_type, blas_ldb_offset, &beta,
                dc, c_type, blas_ldc_offset,
                dd, d_type, blas_ldd_offset,
                compute_type, algo, sol_index, flags) != rocblas_status_success) {

            is_error = true;  // GPU cannot enqueue the gemm
            std::cout << "\nError in rocblas_gemm_ex3() !!! " << "\n";
            return false;
          }
        }
#else
        return true;
#endif
      }

      if(data_type == "fp16_r") {

        rocblas_datatype a_type = rocblas_datatype_f16_r;
        rocblas_datatype b_type = rocblas_datatype_f16_r;
        rocblas_datatype c_type = rocblas_datatype_f16_r;
        rocblas_datatype d_type = rocblas_datatype_f16_r;

        rocblas_datatype compute_type = rocblas_datatype_f32_r;
        rocblas_gemm_algo algo = rocblas_gemm_algo_standard;
        int32_t sol_index = 0;
        uint32_t flags = 0;

        rocblas_float alpha = (rocblas_float) blas_alpha_val;
        rocblas_float beta = (rocblas_float) blas_beta_val;

        if(gemm_mode == "strided_batched") {

          if (rocblas_gemm_strided_batched_ex(blas_handle, transa, transb,
                rvs_blas::m, rvs_blas::n, rvs_blas::k, &alpha,
                da, a_type, blas_lda_offset, stride_a,
                db, b_type, blas_ldb_offset, stride_b, &beta,
                dc, c_type, blas_ldc_offset, stride_c,
                dd, d_type, blas_ldd_offset, stride_d, batch_size,
                compute_type, algo, sol_index, flags) != rocblas_status_success) {

            is_error = true;  // GPU cannot enqueue the gemm
            std::cout << "\nError in rocblas_gemm_strided_batched_ex() !!!" << "\n";
            return false;
          }
        }
        else {

          if (rocblas_gemm_ex(blas_handle, transa, transb,
                rvs_blas::m, rvs_blas::n, rvs_blas::k, &alpha,
                da, a_type, blas_lda_offset,
                db, b_type, blas_ldb_offset, &beta,
                dc, c_type, blas_ldc_offset,
                dd, d_type, blas_ldd_offset,
                compute_type, algo, sol_index, flags) != rocblas_status_success) {

            is_error = true;  // GPU cannot enqueue the gemm
            std::cout << "\nError in rocblas_gemm_ex() !!!" << "\n";
            return false;
          }
        }
      }

      if(data_type == "bf16_r") {

        rocblas_datatype a_type = rocblas_datatype_bf16_r;
        rocblas_datatype b_type = rocblas_datatype_bf16_r;
        rocblas_datatype c_type = rocblas_datatype_bf16_r;
        rocblas_datatype d_type = rocblas_datatype_bf16_r;

        rocblas_datatype compute_type = rocblas_datatype_f32_r;
        rocblas_gemm_algo algo = rocblas_gemm_algo_standard;
        int32_t sol_index = 0;
        uint32_t flags = 0;

        rocblas_float alpha = (rocblas_float) blas_alpha_val;
        rocblas_float beta = (rocblas_float) blas_beta_val;

        if(gemm_mode == "strided_batched") {

          if (rocblas_gemm_strided_batched_ex(blas_handle, transa, transb,
                rvs_blas::m, rvs_blas::n, rvs_blas::k, &alpha,
                da, a_type, blas_lda_offset, stride_a,
                db, b_type, blas_ldb_offset, stride_b, &beta,
                dc, c_type, blas_ldc_offset, stride_c,
                dd, d_type, blas_ldd_offset, stride_d, batch_size,
                compute_type, algo, sol_index, flags) != rocblas_status_success) {

            is_error = true;  // GPU cannot enqueue the gemm
            std::cout << "\nError in rocblas_gemm_strided_batched_ex() !!!" << "\n";
            return false;
          }
        }
        else {

          if (rocblas_gemm_ex(blas_handle, transa, transb,
                rvs_blas::m, rvs_blas::n, rvs_blas::k, &alpha,
                da, a_type, blas_lda_offset,
                db, b_type, blas_ldb_offset, &beta,
                dc, c_type, blas_ldc_offset,
                dd, d_type, blas_ldd_offset,
                compute_type, algo, sol_index, flags) != rocblas_status_success) {

            is_error = true;  // GPU cannot enqueue the gemm
            std::cout << "\nError in rocblas_gemm_ex() !!!" << "\n";
            return false;
          }
        }
      }
    }
    else if(blas_source == "hipblaslt") {


      void * da_p = (uint8_t *)da + (i % block_count) * size_a * get_hipdatatype_size(hbl_datatype);
      void * db_p = (uint8_t *)db + (i % block_count) * size_b * get_hipdatatype_size(hbl_datatype);
      void * dc_p = (uint8_t *)dc + (i % block_count) * size_c * get_hipdatatype_size(hbl_out_datatype);
      void * dd_p = (uint8_t *)dd + (i % block_count) * size_d * get_hipdatatype_size(hbl_out_datatype);

      double alpha_d, beta_d;
      int32_t alpha_i, beta_i;
      float alpha_f, beta_f;
      const void *alpha_p, *beta_p;

      if (hbl_computetype == HIPBLAS_COMPUTE_64F) {
        alpha_d = blas_alpha_val;
        beta_d = blas_beta_val;
        alpha_p = &alpha_d;
        beta_p = &beta_d;
      } else if (hbl_computetype == HIPBLAS_COMPUTE_32I) {
        alpha_i = (int32_t)blas_alpha_val;
        beta_i = (int32_t)blas_beta_val;
        alpha_p = &alpha_i;
        beta_p = &beta_i;
      } else {
        alpha_f = blas_alpha_val;
        beta_f = blas_beta_val;
        alpha_p = &alpha_f;
        beta_p = &beta_f;
      }

      if (hipblasLtMatmul(hbl_handle, hbl_matmul[i % block_count],
            alpha_p, da_p, hbl_layout_a,
            db_p, hbl_layout_b, beta_p,
            dc_p, hbl_layout_c,
            dd_p, hbl_layout_d,
            &hbl_heuristic_result.algo, hbl_workspace, hbl_heuristic_result.workspaceSize,
            hip_stream) != HIPBLAS_STATUS_SUCCESS) {

        is_error = true;  // GPU cannot enqueue the gemm
        std::cout << "\nError in hipblasLtMatmul() !!!" << "\n";
        return false;
      }
    }
    else {
      return false;
    }
  }

  return true;
}

/**
 * @brief generate matrix random data
 * it should be called before rocBlas GEMM
 */
void rvs_blas::generate_random_matrix_data(void) {

  if (!is_error) {

    if("hiprand" == matrix_init) {

      if((ops_type == "dgemm") || (data_type == "fp64_r")) {

        if(hiprandGenerateUniformDouble(hiprand_generator, (double *)da, size_a) != HIPRAND_STATUS_SUCCESS) {
          std::cout << "\n hiprandGenerateUniformDouble() failed for matrix a !!!" << "\n";
          is_error = true;
          return;
        }

        if(hiprandGenerateUniformDouble(hiprand_generator, (double *)db, size_b) != HIPRAND_STATUS_SUCCESS) {
          std::cout << "\n hiprandGenerateUniformDouble() failed for matrix b !!!" << "\n";
          is_error = true;
          return;
        }

        if(hiprandGenerateUniformDouble(hiprand_generator, (double *)dc, size_c) != HIPRAND_STATUS_SUCCESS) {
          std::cout << "\n hiprandGenerateUniformDouble() failed for matrix c !!!" << "\n";
          is_error = true;
          return;
        }

        if(hipStreamSynchronize(hip_stream) != hipSuccess) {
          std::cout << "hipStreamSynchronize() failed !!! for stream " << hip_stream << std::endl;
          is_error = true;
          return;
        }
      }
      else if((ops_type == "sgemm") || (data_type == "fp32_r")) {

        if(hiprandGenerateUniform(hiprand_generator, (float *)da, size_a) != HIPRAND_STATUS_SUCCESS) {
          std::cout << "\n hiprandGenerateUniform() failed for matrix a !!!" << "\n";
          is_error = true;
          return;
        }

        if(hiprandGenerateUniform(hiprand_generator, (float *)db, size_b) != HIPRAND_STATUS_SUCCESS) {
          std::cout << "\n hiprandGenerateUniform() failed for matrix b !!!" << "\n";
          is_error = true;
          return;
        }

        if(hiprandGenerateUniform(hiprand_generator, (float *)dc, size_c) != HIPRAND_STATUS_SUCCESS) {
          std::cout << "\n hiprandGenerateUniform() failed for matrix c !!!" << "\n";
          is_error = true;
          return;
        }

        if(hipStreamSynchronize(hip_stream) != hipSuccess) {
          std::cout << "hipStreamSynchronize() failed !!! for stream " << hip_stream << std::endl;
          is_error = true;
          return;
        }
      }
    }
    else {

      size_t i;
      // Use the explicitly set seed when available (ensures identical matrices
      // across all GPU workers for cross-GPU CRC comparison); fall back to
      // time(NULL) for the original random-per-run behaviour.
      uint64_t nextr = (matrix_seed != 0) ? matrix_seed : (uint64_t) time(NULL);

      //SGEMM (float fp32_r)
      if((ops_type == "sgemm") || (data_type == "fp32_r")) {

        for (i = 0; i < size_a; ++i)
         ((float *) ha)[i] = fast_pseudo_rand(&nextr, i);

        for (i = 0; i < size_b; ++i)
          ((float *) hb)[i] = fast_pseudo_rand(&nextr, i);

        for (int i = 0; i < size_c; ++i)
          ((float *) hc)[i] = fast_pseudo_rand(&nextr, i);
      }

      //DGEMM (double fp64_r)
      if((ops_type == "dgemm") || (data_type == "fp64_r")) {

        for (i = 0; i < size_a; ++i)
          ((double *) ha)[i] = (double)fast_pseudo_rand(&nextr, i);

        for (i = 0; i < size_b; ++i)
          ((double *) hb)[i] = (double)fast_pseudo_rand(&nextr, i);

        for (int i = 0; i < size_c; ++i)
          ((double *) hc)[i] = (double)fast_pseudo_rand(&nextr, i);
      }

      //HGEMM (half-float fp16_r)
      if(ops_type == "hgemm") {

        for (i = 0; i < size_a; ++i)
          ((rocblas_half* )ha)[i] = fast_pseudo_rand(&nextr, i);

        for (i = 0; i < size_b; ++i)
          ((rocblas_half* )hb)[i] = fast_pseudo_rand(&nextr, i);

        for (int i = 0; i < size_c; ++i)
          ((rocblas_half* )hc)[i] = fast_pseudo_rand(&nextr, i);
      }

      // 8-bit floating point real (fp8_r) format
      if(data_type == "fp8_r") {

        if (blas_source == "rocblas") {
#if RVS_ROCBLAS_HAS_F8_DATATYPES
          for (i = 0; i < size_a; ++i)
            ((rocblas_f8* )ha)[i] = rocblas_f8(fast_pseudo_rand(&nextr, i));

          for (i = 0; i < size_b; ++i)
            ((rocblas_f8* )hb)[i] = rocblas_f8(fast_pseudo_rand(&nextr, i));

          for (i = 0; i < size_c; ++i)
            ((rocblas_f8* )hc)[i] = rocblas_f8(fast_pseudo_rand(&nextr, i));
#endif
        }
        else if (blas_source == "hipblaslt") {

          for (i = 0; i < size_a; ++i)
            ((hipblaslt_f8* )ha)[i] = hipblaslt_f8(fast_pseudo_rand(&nextr, i));

          for (i = 0; i < size_b; ++i)
            ((hipblaslt_f8* )hb)[i] = hipblaslt_f8(fast_pseudo_rand(&nextr, i));

          for (i = 0; i < size_c; ++i)
            ((float* )hc)[i] = float(fast_pseudo_rand(&nextr, i));
        }
      }

      if(data_type == "fp4_r" || data_type == "fp6_e3m2_r" || data_type == "fp6_e2m3_r" ||
          data_type == "mxfp8_e4m3_r" || data_type == "mxfp8_e5m2_r") {

        generateMXInput(hbl_datatype,
            ha,
            hsa,
            hbl_row_a,
            hbl_col_a,
            hbl_lda_offset,
            (hbl_trans_a == HIPBLAS_OP_T) ? true : false,
            hbl_scale_a_block_row,
            hbl_scale_a_block_col,
            true,
            matrix_init == "trig" ? "trig_float" : "hpl");

        generateMXInput(hbl_datatype,
            hb,
            hsb,
            hbl_row_b,
            hbl_col_b,
            hbl_ldb_offset,
            (hbl_trans_b == HIPBLAS_OP_T) ? true : false,
            hbl_scale_b_block_row,
            hbl_scale_b_block_col,
            false,
            matrix_init == "trig" ? "trig_float" : "hpl");

        if(hbl_scale_a == "block_preswizzle") {
          if(gfx_arch == "gfx950") {
            preswizzle_scales_gfx950(static_cast<uint8_t*>(hsa), m, k / hbl_scale_a_block_row);
            preswizzle_scales_gfx950(static_cast<uint8_t*>(hsb), n, k / hbl_scale_b_block_col);
          }
          else if(gfx_arch == "gfx1250") {
            auto [slow_a, fast_a] = mx_scale_dims(m, k / hbl_scale_a_block_row, true, hbl_trans_a == HIPBLAS_OP_T);
            auto [slow_b, fast_b] = mx_scale_dims(n, k / hbl_scale_b_block_col, false, hbl_trans_b == HIPBLAS_OP_T);
            preswizzle_scales_gfx1250(static_cast<uint8_t*>(hsa), slow_a, fast_a, hbl_scale_a_block_row);
            preswizzle_scales_gfx1250(static_cast<uint8_t*>(hsb), slow_b, fast_b, hbl_scale_b_block_col);
          }
        }
      }

      // 8-bit floating point real OCP E4M3 (fp8_e4m3_r) format
      if(data_type == "fp8_e4m3_r") {

        for (i = 0; i < size_a; ++i)
          ((hipblaslt_f8* )ha)[i] = hipblaslt_f8(fast_pseudo_rand(&nextr, i));

        for (i = 0; i < size_b; ++i)
          ((hipblaslt_f8* )hb)[i] = hipblaslt_f8(fast_pseudo_rand(&nextr, i));

        for (i = 0; i < size_c; ++i)
          ((float* )hc)[i] = float(fast_pseudo_rand(&nextr, i));
      }

      // 8-bit floating point real OCP E5M2 (fp8_e5m2_r) format
      if(data_type == "fp8_e5m2_r") {

        for (i = 0; i < size_a; ++i)
          ((hipblaslt_bf8* )ha)[i] = hipblaslt_bf8(fast_pseudo_rand(&nextr, i));

        for (i = 0; i < size_b; ++i)
          ((hipblaslt_bf8* )hb)[i] = hipblaslt_bf8(fast_pseudo_rand(&nextr, i));

        for (i = 0; i < size_c; ++i)
          ((float* )hc)[i] = float(fast_pseudo_rand(&nextr, i));
      }

      // 16-bit floating point real (fp16_r) format
      if(data_type == "fp16_r") {

        if (blas_source == "rocblas") {
          for (i = 0; i < size_a; ++i)
            ((rocblas_half* )ha)[i] = rocblas_half(fast_pseudo_rand(&nextr, i));

          for (i = 0; i < size_b; ++i)
            ((rocblas_half* )hb)[i] = rocblas_half(fast_pseudo_rand(&nextr, i));

          for (i = 0; i < size_c; ++i)
            ((rocblas_half* )hc)[i] = rocblas_half(fast_pseudo_rand(&nextr, i));
        }
        else if (blas_source == "hipblaslt") {
          for (i = 0; i < size_a; ++i)
            ((hipblasLtHalf* )ha)[i] = hipblasLtHalf(fast_pseudo_rand(&nextr, i));

          for (i = 0; i < size_b; ++i)
            ((hipblasLtHalf* )hb)[i] = hipblasLtHalf(fast_pseudo_rand(&nextr, i));

          for (i = 0; i < size_c; ++i)
            ((hipblasLtHalf* )hc)[i] = hipblasLtHalf(fast_pseudo_rand(&nextr, i));
        }
      }

      // 16-bit brain floating point real (bf16_r) format
      if(data_type == "bf16_r") {

        if (blas_source == "rocblas") {
          for (i = 0; i < size_a; ++i)
            ((rocblas_bfloat16* )ha)[i] = rocblas_bfloat16(fast_pseudo_rand(&nextr, i));

          for (i = 0; i < size_b; ++i)
            ((rocblas_bfloat16* )hb)[i] = rocblas_bfloat16(fast_pseudo_rand(&nextr, i));

          for (i = 0; i < size_c; ++i)
            ((rocblas_bfloat16* )hc)[i] = rocblas_bfloat16(fast_pseudo_rand(&nextr, i));
        }
        else if (blas_source == "hipblaslt") {

          for (i = 0; i < size_a; ++i)
            ((hipblasLtBfloat16* )ha)[i] = hipblasLtBfloat16(fast_pseudo_rand(&nextr, i));

          for (i = 0; i < size_b; ++i)
            ((hipblasLtBfloat16* )hb)[i] = hipblasLtBfloat16(fast_pseudo_rand(&nextr, i));

          for (i = 0; i < size_c; ++i)
            ((hipblasLtBfloat16* )hc)[i] = hipblasLtBfloat16(fast_pseudo_rand(&nextr, i));
        }
      }

      // 8-bit integer real (i8_r) format
      if(data_type == "i8_r") {

        for (i = 0; i < size_a; ++i)
          ((int8_t* )ha)[i] = int8_t(fast_pseudo_rand(&nextr, i));

        for (i = 0; i < size_b; ++i)
          ((int8_t* )hb)[i] = int8_t(fast_pseudo_rand(&nextr, i));

        for (i = 0; i < size_c; ++i)
          ((int8_t* )hc)[i] = int8_t(fast_pseudo_rand(&nextr, i));
      }
    }
  }
}

float rvsblas_uniform_int_1_10()
{
  if(!rvsblas_t_rand_init)
  {
    for(int i = 0; i < RANDBUF; i++)
    {
      rvsblas_t_rand_f_array[i]
        = (float)std::uniform_int_distribution<unsigned>(1, 10)(rvsblas_t_rng);
      rvsblas_t_rand_d_array[i] = (double)rvsblas_t_rand_f_array[i];
    }
    rvsblas_t_rand_init = 1;
  }
  rvsblas_t_rand_idx = (rvsblas_t_rand_idx + 1) & (RANDLEN - 1);
  return rvsblas_t_rand_f_array[rvsblas_t_rand_idx];
}

/**
 * @brief fast pseudo random generator 
 * @return floating point random number
 */
float rvs_blas::fast_pseudo_rand(uint64_t *nextr, size_t i) {

  if ("rand" == matrix_init) {

    if(("fp8_r" == data_type) && (blas_source == "rocblas")) {
      return (float)std::uniform_int_distribution<int>(1, 2)(rvsblas_t_rng);
    }
    else if (("fp16_r" == data_type) || ("hgemm" == ops_type))
    {
      return (float)std::uniform_int_distribution<int>(-2, 2)(rvsblas_t_rng);
    }
    else if("bf16_r" == data_type)
    {
      return (float)std::uniform_int_distribution<int>(-2, 2)(rvsblas_t_rng);
    }
    else if("i8_r" == data_type)
    {
      return (float)std::uniform_int_distribution<unsigned short>(1, 3)(rvsblas_t_rng);
    }
    else { /* sgemm (fp32), dgemm (fp64), fp8_e4m3_r, fp8_e5m2_r */
      return rvsblas_uniform_int_1_10();
    }
  }
  else if ("trig" == matrix_init) {
    return sin(static_cast<float>(i));
  }
  else {
    *nextr = *nextr * 1103515245 + 12345;
    return static_cast<float>(static_cast<uint32_t>
        ((*nextr / 65536) % RANDOM_CT)) / RANDOM_DIV_CT;
  }
}

/**
 * @brief HIP callback function
 * @param stream stream identifier
 * @param status status of stream operations
 * @param user_data user specified data
 * @return true if everything went fine, otherwise false
 */
void rvs_blas::hip_stream_callback (hipStream_t stream, hipError_t status, void *user_data) {

  bool error = false;

  if(nullptr == user_data)
  {
    return;
  }

  /* Call the registered callback function */
  rvs_blas *rvsblas = (rvs_blas *)user_data;

  if (hipSuccess == status) {
    error = true;
  }
  rvsblas->callback(error, rvsblas->user_data);
}

/**
 * @brief Set rvs blas callback
 * @param callback registered callback function
 * @param user_data user data
 * @return true if everything went fine, otherwise false
 */
bool rvs_blas::set_callback(rvsBlasCallback_t callback, void *user_data) {

  if(nullptr == callback) {
    return false;
  }

  this->callback = callback;
  this->user_data = user_data;

  /* Add callback to be called items in stream is completed */
  if(hipSuccess != hipStreamAddCallback (hip_stream, this->hip_stream_callback , (void *)this, 0)) {
    return false;
  }

  return true;
}

/**
 * Host(CPU) based Matrix multiplication -> C = alpha (A*B) + beta (C).
 * @param[in] alpha scalar for matrix A*B
 * @param[in] beta scalar for matrix C
 * @param[in] M matrix A rows
 * @param[in] N matrix B cols
 * @param[in] K matrix A/B cols/rows respectively
 * @param[in] A matrix A
 * @param[in] B matrix B
 * @param[in,out] C matrix C
 */
template <typename T>
void host_matrix_mul(T alpha,
    T        beta,
    int      M,
    int      N,
    int      K,
    const T* A,
    int      As1,
    int      As2,
    const T* B,
    int      Bs1,
    int      Bs2,
    T*       C,
    int      Cs1,
    int      Cs2)
{
  for(int i1 = 0; i1 < M; i1++)
  {
    for(int i2 = 0; i2 < N; i2++)
    {
      T t = 0.0;
      for(int i3 = 0; i3 < K; i3++)
      {
        t += A[i1 * As1 + i3 * As2] * B[i3 * Bs1 + i2 * Bs2];
      }
      C[i1 * Cs1 + i2 * Cs2] = beta * C[i1 * Cs1 + i2 * Cs2] + alpha * t;
    }
  }
}

/*! \brief F-norm utility function that computes the scale
  (largest absolute element in the column) and sum sqrt of the matric column */
  template <typename T>
void lapack_xlassq(int64_t n, T* X, int64_t incx, double& scale, double& sumsq) {

  if(n > 0)
  {
    double abs_X = 0.0;
    for(int64_t i = 0; i < n; i++)
    {
      abs_X = std::abs(X[i * incx]);

      if(abs_X > 0 || std::isnan(abs_X))
      {
        if(scale < abs_X)
        {
          sumsq = 1 + sumsq * std::sqrt(scale / abs_X);
          scale = abs_X;
        }
        else
        {
          sumsq = sumsq + std::sqrt(abs_X / scale);
        }
      }
    }
  }
}

/*! \brief F-norm utility function that acculatively computes
  the sum sqrt of the matrix from sum sqrt of the matric column */
template <typename T>
void lapack_xcombssq(T* ssq, T* colssq) {

  if(ssq[0] >= colssq[0])
  {
    if(ssq[0] != 0)
    {
      ssq[1] = ssq[1] + std::sqrt(colssq[0] / ssq[0]) * colssq[1];
    }
    else
    {
      ssq[1] = ssq[1] + colssq[1];
    }
  }
  else
  {
    ssq[1] = colssq[1] + std::sqrt(ssq[0] / colssq[0]) * ssq[1];
    ssq[0] = colssq[0];
  }
  return;
}

/*! \brief matrix norm function calculates the one norm,
  infinity norm or the frobenius norm of the matrix A */
template <typename T>
double calculate_norm(char norm_type, int64_t m, int64_t n, T* A, int64_t lda, double* work) {

  double value = 0.0;
  double sum   = 0.0;

  if(std::min(m, n) == 0)
    return value;

  int64_t a_offset = lda >= 0 ? 0 : lda * (1 - n); // e.g. vectors with negative inc
  if(norm_type == 'O' || norm_type == 'o' || norm_type == '1')
  {
    //Find the one norm of Matrix A.
    for(int64_t j = 0; j < n; j++)
    {
      sum = 0.0;
      for(int64_t i = 0; i < m; i++)
        sum = sum + std::abs(A[a_offset + i + j * lda]);

      if(value < sum || std::isnan(sum))
        value = sum;
    }
  }
  else if(norm_type == 'I' || norm_type == 'i')
  {
    //Find the infinity norm of Matrix A.
    for(int64_t j = 0; j < n; j++)
      for(int64_t i = 0; i < m; i++)
      {
        work[i] = work[i] + std::abs(A[a_offset + i + j * lda]);
      }
    for(int64_t i = 0; i < m; i++)
      if(value < work[i] || std::isnan(work[i]))
        value = work[i];
  }
  else if(norm_type == 'F' || norm_type == 'f')
  {
    //Find the Frobenius norm of Matrix A.
    //SSQ(1) is scale
    //SSQ(2) is sum-of-squares
    //For better accuracy, sum each column separately.
    std::vector<double> ssq(2);
    std::vector<double> colssq(2);

    ssq[0] = 0.0;
    ssq[1] = 1.0;
    for(int64_t j = 0; j < n; j++)
    {
      colssq[0] = 0.0;
      colssq[1] = 1.0;
      lapack_xlassq(m, A + a_offset + j * lda, 1, colssq[0], colssq[1]);
      lapack_xcombssq(ssq.data(), colssq.data());
    }
    value = ssq[0] * std::sqrt(ssq[1]);
  }

  return value;
}

/*! \brief Matrix utility function to create difference matrix from two matrices */
template <typename T>
void m_axpy_64(int64_t N, T* alpha, T* x, int64_t incx, T* y, int64_t incy) {

  int64_t x_offset = incx >= 0 ? 0 : incx * (1 - N);
  int64_t y_offset = incy >= 0 ? 0 : incy * (1 - N);
  for(int64_t i = 0; i < N; i++)
  {
    y[y_offset + i * incy] = (*alpha) * x[x_offset + i * incx] + y[y_offset + i * incy];
  }
}

/**
 * Get relative norm error for float/double data type matrices.
 * @param[in] norm_type matrix norm type to execute.
 * @param[in] M matrix rows
 * @param[in] N matrix columns
 * @param[in] Ida matrix leading dimension
 * @param[in] hA host memory matrix A
 * @param[in] hB host memory matrix B
 */
template <
    typename T,
    std::enable_if<(std::is_same<T, float>{} || std::is_same<T, double>{}),int>::type = 0>
double check_norm_error(char norm_type, int64_t M, int64_t N, int64_t lda, T* hA, T* hB) {

  // norm type can be 'O', 'I', 'F', 'o', 'i', 'f' for one, infinity or Frobenius norm
  // one norm is max column sum
  // infinity norm is max row sum
  // Frobenius is l2 norm of matrix entries

  std::vector<double> work(std::max(int64_t(1), M));
  int64_t             incx  = 1;
  double              alpha = -1.0;

  size_t size = M * size_t(N); // copying data so lda is M

  std::vector<double> hA_double(size);
  std::vector<double> hB_double(size);

  for(int64_t i = 0; i < N; i++)
  {
    int64_t src_col = i * int64_t(lda);
    int64_t dst_col = i * int64_t(M);
    for(int64_t j = 0; j < M; j++)
    {
      hA_double[size_t(dst_col + j)] = double(hA[src_col + j]);
      hB_double[size_t(dst_col + j)] = double(hB[src_col + j]);
    }
  }

  double a_norm = calculate_norm(norm_type, M, N, hA_double.data(), M, work.data());
  m_axpy_64(size, &alpha, hA_double.data(), incx, hB_double.data(), incx);
  double error = calculate_norm(norm_type, M, N, hB_double.data(), M, work.data()) / a_norm;

  return error;
}

/**
 * Get relative norm error for fp8 data type matrices.
 * @param[in] norm_type matrix norm type to execute.
 * @param[in] M matrix rows
 * @param[in] N matrix columns
 * @param[in] Ida matrix leading dimension
 * @param[in] hA host memory matrix A
 * @param[in] hB host memory matrix B
 */
template <
    typename T,
    std::enable_if<std::is_same<T, hipblaslt_f8>{}, int>::type = 0>
double check_norm_error(char norm_type, int64_t M, int64_t N, int64_t lda, T* hA, T* hB) {

  // norm type can be 'O', 'I', 'F', 'o', 'i', 'f' for one, infinity or Frobenius norm
  // one norm is max column sum
  // infinity norm is max row sum
  // Frobenius is l2 norm of matrix entries
  size_t size = M * size_t(N); // copying data so lda is M

  std::vector<double> hA_double(size);
  std::vector<double> hB_double(size);

  for(int64_t i = 0; i < N; i++)
  {
    int64_t src_col = i * int64_t(lda);
    int64_t dst_col = i * int64_t(M);
    for(int64_t j = 0; j < M; j++)
    {
      hA_double[size_t(dst_col + j)] = double(float(hA[src_col + j]));
      hB_double[size_t(dst_col + j)] = double(float(hB[src_col + j]));
    }
  }

  std::vector<double> work(std::max(int64_t(1), M));
  int64_t             incx  = 1;
  double              alpha = -1.0;

  double a_norm = calculate_norm(norm_type, M, N, hA_double.data(), M, work.data());
  m_axpy_64(size, &alpha, hA_double.data(), incx, hB_double.data(), incx);
  double error = calculate_norm(norm_type, M, N, hB_double.data(), M, work.data()) / a_norm;

  return error;
}

/**
 * Get relative norm error for bf16 data type matrices.
 * @param[in] norm_type matrix norm type to execute.
 * @param[in] M matrix rows
 * @param[in] N matrix columns
 * @param[in] Ida matrix leading dimension
 * @param[in] hA host memory matrix A
 * @param[in] hB host memory matrix B
 */
template <typename T,
         std::enable_if<(std::is_same<T, rocblas_bfloat16>{}), int>::type = 0>
double check_norm_error(char norm_type, int64_t M, int64_t N, int64_t lda, T* hA, T* hB) {

  size_t              size = N * (size_t)lda;
  std::vector<double> hA_double(size);
  std::vector<double> hB_double(size);

  for(int64_t i = 0; i < N; i++)
  {
    for(int64_t j = 0; j < M; j++)
    {
      size_t idx = j + i * (size_t)lda;

      // zero extend lower 16 bits of bfloat16 to convert to IEEE float/double
      hA_double[idx] = double(float((uint32_t)hA[idx].data << 16));
      hB_double[idx] = double(float((uint32_t)hB[idx].data << 16));
    }
  }

  return check_norm_error<double>(norm_type, M, N, lda, hA_double.data(), hB_double.data());
}

/**
 * Get relative norm error for fp16 (half) data type matrices.
 * @param[in] norm_type matrix norm type to execute.
 * @param[in] M matrix rows
 * @param[in] N matrix columns
 * @param[in] Ida matrix leading dimension
 * @param[in] hA host memory matrix A
 * @param[in] hB host memory matrix B
 */
template <typename T,
         std::enable_if<(std::is_same<T, rocblas_half>{}), int>::type = 0>
double check_norm_error(char norm_type, int64_t M, int64_t N, int64_t lda, T* hA, T* hB) {

  size_t              size = N * (size_t)lda;
  std::vector<double> hA_double(size);
  std::vector<double> hB_double(size);

  for(int64_t i = 0; i < N; i++)
  {
    for(int64_t j = 0; j < M; j++)
    {
      size_t idx       = j + i * (size_t)lda;
      hA_double[idx] = double(hA[idx]);
      hB_double[idx] = double(hB[idx]);
    }
  }

  return check_norm_error<double>(norm_type, M, N, lda, hA_double.data(), hB_double.data());
}

/**
 * Check gemm output for consistency (current output vs previous output).
 * @param[in] dout Device (GPU) matrix output.
 * @param[in] size No of elements in matrix output.
 * @param[out] error Relative F-norm self error.
 */
template <typename T>
bool rvs_blas::check_result_consistency(void * dout, size_t size, double &error) {

  /* Allocate host memory for current gemm output */
  if (!hco) {
    if (hipHostMalloc(&hco, size * sizeof(T), 0) != hipSuccess)
      return false;

    if (hipMemset(hco, 0, size * sizeof(T)) != hipSuccess)
      return false;
  }

  /* Copy current device gemm output to host memory */
  if (hipMemcpy(hco, dout, sizeof(T) * size, hipMemcpyDeviceToHost) != hipSuccess)
    return false;

  /* Allocate host memory for previous gemm output */
  if (!hpo) {
    if (hipHostMalloc(&hpo, size * sizeof(T), 0) != hipSuccess)
      return false;

    if (hipMemset(hpo, 0, size * sizeof(T)) != hipSuccess)
      return false;

    /* Copy current device gemm output to host memory */
    if (hipMemcpy(hpo, dout, sizeof(T) * size, hipMemcpyDeviceToHost) != hipSuccess)
      return false;

    /* Exit first iteration of self-check as there is no previous result yet ! */
    return true;
  }

  /* If error injection is enabled, insert error in gemm output */
  if(error_freq && error_count && check_count) {

    /* Insert error at set error frequency */
    if(check_count%error_freq == 0) {

      if(error_count <= size) {

        if (hipMemset(hco, 0,  sizeof(T) * error_count) != hipSuccess)
          return false;
      }
    }
  }

  /* Norm checking */

  T * fp = (T *)hpo;
  T * fc = (T *)hco;

  int64_t M = (int64_t)m;
  int64_t N = (int64_t)n;
  int64_t _ldc = (int64_t) blas_ldc_offset;

  /* Set norm error if any by checking current vs previous gemm outputs */
  error = std::abs(check_norm_error('F', M, N, _ldc, fp, fc));

  /* Copy current device gemm output to host previous gemm output memory */
  if (hipMemcpy(hpo, dout, sizeof(T) * size, hipMemcpyDeviceToHost) != hipSuccess)
    return false;

  return true;
}

/**
 * Check gemm output for accuracy (GPU output vs CPU output).
 * @param[in] dout Device (GPU) matrix output.
 * @param[in] size No of elements in matrix output.
 * @param[out] error Relative accuracy error.
 */
template <typename T>
bool rvs_blas::check_result_accuracy(void * dout, size_t size, double &error) {

  int a_stride_1 = 1,
      a_stride_2 = blas_lda_offset,
      b_stride_1 = 1,
      b_stride_2 = blas_ldb_offset;

  if(transa == rocblas_operation_transpose) {
    a_stride_1 = blas_lda_offset;
    a_stride_2 = 1;
  }

  if(transb == rocblas_operation_transpose) {
    b_stride_1 = blas_ldb_offset;
    b_stride_2 = 1;
  }

  /* Allocate host memory for host (CPU) gemm output */
  if(!hout) {
    if(hipHostMalloc(&hout, size * sizeof(T), 0) != hipSuccess)
      return false;

    if (hipMemset(hout, 0, size * sizeof(T)) != hipSuccess)
      return false;
  }

  /* Allocate host memory for device (GPU) gemm output */
  if(!hdout) {
    if(hipHostMalloc(&hdout, size * sizeof(T), 0) != hipSuccess)
      return false;

    if (hipMemset(hdout, 0, size * sizeof(T)) != hipSuccess)
      return false;
  }

  T * _ha;
  T * _hb;
  T * _hc;
  T alpha = (T) blas_alpha_val;
  T beta = (T) blas_beta_val;

  if (std::is_same<T, float>{}) {
    _ha = (T *)ha;
    _hb = (T *)hb;
    _hc = (T *)hc;
  }
  else {
    _ha = (T *)ha;
    _hb = (T *)hb;
    _hc = (T *)hc;
  }

  /* Copy Matrix C to host gemm output memory */
  if(hipMemcpy(hout, _hc, sizeof(T) * size, hipMemcpyHostToHost) != hipSuccess)
    return false;

  /* Host (CPU) based matrix multiplication */
  host_matrix_mul<T>(alpha,
      beta,
      m,
      n,
      k,
      _ha,
      a_stride_1,
      a_stride_2,
      _hb,
      b_stride_1,
      b_stride_2,
      (T *)hout,
      1,
      blas_ldc_offset);

  /* Copy device gemm output to host memory */
  if (hipMemcpy(hdout, dout, sizeof(T) * size, hipMemcpyDeviceToHost) != hipSuccess)
    return false;

  /* If error injection is enabled, insert error in gemm output */
  if(error_freq && error_count && check_count) {

    /* Insert error at set error frequency */
    if(check_count%error_freq == 0) {

      if(error_count <= size) {

        if (hipMemset(hdout, 0,  sizeof(T) * error_count) != hipSuccess)
          return false;
      }
    }
  }

  /* Calculate max. relative error */

  T max_relative_error = 0.0;

  for(size_t i = 0; i < size; i++)
  {
    T relative_error = (((T *)hout)[i] - ((T *)hdout)[i]) / ((T *)hout)[i];

    relative_error = relative_error > 0 ? relative_error : -relative_error;

    max_relative_error
      = relative_error < max_relative_error ? max_relative_error : relative_error;
  }

  T eps = std::numeric_limits<T>::epsilon();
  T tolerance = 10;

  /* Set error if max. relative error greater than tolerance level */
  if(max_relative_error > eps * tolerance)
  {
    error = max_relative_error;
  }

  return true;
}

/**
 * Validate gemm output for consistency and accuracy.
 * @param[in] self_check Enable self checking of gemm outputs (previous vs current).
 * @param[in] accu_check Enable accuracy checking of gemm outputs (GPU vs CPU).
 * @param[out] self_error Relative F-norm self error.
 * @param[out] accu_error Relative accuracy error.
 */
bool rvs_blas::validate_gemm(bool self_check, bool accu_check, double &self_error, double &accu_error) {

  /* Gemm output checked for consistency/repeatability
     by comparing current output with previous output */
  if(self_check) {

    if(ops_type == "sgemm") {
      check_result_consistency<float>(dc, size_c, self_error);
    }
    else if(ops_type == "dgemm") {
      check_result_consistency<double>(dc, size_c, self_error);
    }
    else if(data_type == "fp8_r") {
      check_result_consistency<hipblaslt_f8>(dd, size_d, self_error);
    }
    else if(data_type == "fp16_r") {
      check_result_consistency<rocblas_half>(dd, size_d, self_error);
    }
    else if(data_type == "bf16_r") {
      check_result_consistency<rocblas_bfloat16>(dd, size_d, self_error);
    }
    else {
      return false;
    }
  }

  /* Gemm output checked for accuracy/correctness by comparing
     host(CPU) output with device(GPU) output */
  if(accu_check) {

    if(ops_type == "sgemm") {
      check_result_accuracy<float>(dc, size_c, accu_error);
    }
    else if(ops_type == "dgemm") {
      check_result_accuracy<double>(dc, size_c, accu_error);
    }
    else {
      return false;
    }
  }

  /* Error injection is enabled */
  if(error_freq && error_count) {
    /* Increment the gemm check counter */
    check_count++;
  }

  return true;
}

// ---------------------------------------------------------------------------
// CRC-32/ISO-HDLC (polynomial 0xEDB88320, same as zlib/Ethernet/zip).
// Table is generated once and reused for all subsequent calls.
// ---------------------------------------------------------------------------
static uint32_t crc32_table[256];
static std::atomic<bool> crc32_table_ready{false};

static void crc32_init_table() {
  for (uint32_t i = 0; i < 256; ++i) {
    uint32_t crc = i;
    for (int j = 0; j < 8; ++j)
      crc = (crc >> 1) ^ (0xEDB88320u & -(crc & 1u));
    crc32_table[i] = crc;
  }
  // Release store: table entries are visible to all threads that
  // subsequently observe crc32_table_ready == true via an acquire load.
  crc32_table_ready.store(true, std::memory_order_release);
}

static uint32_t crc32_bytes(const void *buf, size_t len) {
  if (!crc32_table_ready.load(std::memory_order_acquire))
    crc32_init_table();
  const uint8_t *p = reinterpret_cast<const uint8_t *>(buf);
  uint32_t crc = 0xFFFFFFFFu;
  for (size_t i = 0; i < len; ++i)
    crc = (crc >> 8) ^ crc32_table[(crc ^ p[i]) & 0xFFu];
  return crc ^ 0xFFFFFFFFu;
}

/**
 * Compute CRC-32 over the GEMM output buffer and compare against the stored
 * reference.
 *
 * On the first call the CRC is captured as the reference and 0 is returned.
 * On every subsequent call:
 *   0  – CRC matches reference (output is consistent)
 *   1  – CRC mismatch (potential silent data corruption)
 *  -1  – internal error (GPU→host copy failed, or unsupported data type)
 */
int rvs_blas::compute_output_crc() {

  void  *dout       = nullptr;
  size_t elem_bytes = 0;
  size_t n_elems    = 0;

  // Select output buffer and per-element byte width.
  //
  // Rule:
  //   ops_type set (sgemm/dgemm/hgemm) → rocblas classic path, output→dc,
  //   Ti==To.
  //
  //   data_type set → output→dd (size_d > 0 because data_type is non-empty
  //   in both the rocblas and hipblaslt constructor paths).  The CRC element
  //   width is the type hipblaslt actually writes (hbl_out_datatype), which
  //   can be narrower than the float buffer those paths allocate:
  //     • rocblas :  To == Ti  (same type as input)
  //     • hipblaslt: width comes from out_data_type (fp8=1, fp16/bf16=2,
  //                  fp32=4). fp16/bf16/fp32/fp64/i8 default to Ti.
  //
  // Batched-mode note:
  //   strided_batched: size_d already covers all batches (adjusted in ctor).
  //   hipblaslt "batched" (pointer-array): size_d covers only one slice — the
  //   CRC will cover the first batch's output only.  This is a known
  //   limitation; use strided_batched for full-buffer CRC coverage.
  if (ops_type == "sgemm") {
    dout       = dc;
    elem_bytes = sizeof(float);      // Ti=To=float
    n_elems    = size_c;
  } else if (ops_type == "dgemm") {
    dout       = dc;
    elem_bytes = sizeof(double);     // Ti=To=double
    n_elems    = size_c;
  } else if (ops_type == "hgemm") {
    dout       = dc;
    elem_bytes = 2;                  // Ti=To=rocblas_half (16-bit)
    n_elems    = size_c;
  } else if (data_type == "fp16_r" || data_type == "bf16_r") {
    dout = dd;
    // hipblaslt allows promoting fp16/bf16 output to fp32 via out_data_type.
    // Use the actual output datatype size so the CRC covers the full buffer.
    if (hbl_out_datatype == HIP_R_32F) {
      elem_bytes = sizeof(float);
    } else {
      elem_bytes = 2;               // native fp16 / bf16 output (HIP_R_16F or HIP_R_16BF)
    }
    n_elems = size_d;
  } else if (data_type == "fp8_r") {
    // rocblas writes rocblas_f8 (1 byte). hipblaslt writes whatever
    // out_data_type selected — fp8_r is 1 byte, not the float width of the
    // allocated buffer.
    dout = dd;
    if (blas_source == "rocblas") {
      elem_bytes = 1u;
    } else if (hbl_out_datatype == HIP_R_8F_E4M3_FNUZ ||
               hbl_out_datatype == HIP_R_8F_E5M2_FNUZ ||
               hbl_out_datatype == HIP_R_8F_E4M3 ||
               hbl_out_datatype == HIP_R_8F_E5M2) {
      elem_bytes = 1u;
    } else if (hbl_out_datatype == HIP_R_16F || hbl_out_datatype == HIP_R_16BF) {
      elem_bytes = 2;
    } else if (hbl_out_datatype == HIP_R_32F) {
      elem_bytes = sizeof(float);
    } else {
      rvs::lp::Log("consistency-check: fp8_r requires out_data_type fp8_r, fp16_r, "
                   "bf16_r, or fp32_r — skipping this iteration (set out_data_type in config)",
                   rvs::logresults);
      return -1;
    }
    n_elems = size_d;
  } else if (data_type == "fp8_e4m3_r" || data_type == "fp8_e5m2_r") {
    // hipblaslt output width comes from out_data_type (bf16_r or fp32_r on
    // these configs). The device buffer is allocated as float, so assuming
    // 4 bytes here both over-reads and, with rotating block_count > 1,
    // lands the CRC past the bf16 slice the GEMM actually wrote.
    dout = dd;
    if (hbl_out_datatype == HIP_R_16F || hbl_out_datatype == HIP_R_16BF) {
      elem_bytes = 2;
    } else if (hbl_out_datatype == HIP_R_32F) {
      elem_bytes = sizeof(float);
    } else {
      rvs::lp::Log("consistency-check: fp8_e4m3/fp8_e5m2 requires out_data_type fp16_r, "
                   "bf16_r, or fp32_r — skipping this iteration (set out_data_type in config)",
                   rvs::logresults);
      return -1;
    }
    n_elems = size_d;
  } else if (data_type == "fp4_r"       ||
             data_type == "fp6_e3m2_r"  ||
             data_type == "fp6_e2m3_r"  ||
             data_type == "mxfp8_e4m3_r"||
             data_type == "mxfp8_e5m2_r") {
    // For fp4/fp6/mxfp8 hipblaslt GEMM the supported output types are
    // fp16_r (HIP_R_16F) or fp32_r (HIP_R_32F) depending on the hardware.
    // If out_data_type is left empty, hbl_out_datatype falls back to the
    // sub-byte input type, making the CRC byte-count wrong.
    // Guard: only proceed when the output type is a known full-byte format.
    if (hbl_out_datatype == HIP_R_16F || hbl_out_datatype == HIP_R_16BF) {
      elem_bytes = 2;               // fp16 / bf16 output
    } else if (hbl_out_datatype == HIP_R_32F) {
      elem_bytes = sizeof(float);   // fp32 output
    } else {
      rvs::lp::Log("consistency-check: fp4/fp6/mxfp8 requires out_data_type fp16_r, "
                   "bf16_r, or fp32_r — skipping this iteration (set out_data_type in config)",
                   rvs::logresults);
      return -1;
    }
    dout    = dd;
    n_elems = size_d;
  } else if (data_type == "i8_r") {
    // hipblaslt i8_r GEMM accumulates to int32 (4 bytes/element), not int8.
    // Use hbl_out_datatype to get the real output element size; if it is
    // HIP_R_8I (int8, 1 byte) the allocation would be under-sized and the
    // CRC would cover only a fraction of the actual output.
    dout       = dd;
    elem_bytes = (hbl_out_datatype == HIP_R_32I) ? sizeof(int32_t)
               : (hbl_out_datatype == HIP_R_32F) ? sizeof(float)
               : 1u;                 // rocblas i8_r: Ti=To=int8_t
    n_elems    = size_d;
  } else if (data_type == "fp32_r") {
    dout       = dd;
    elem_bytes = sizeof(float);      // Ti=To=float
    n_elems    = size_d;
  } else if (data_type == "fp64_r") {
    dout       = dd;
    elem_bytes = sizeof(double);     // Ti=To=double
    n_elems    = size_d;
  } else {
    return -1;
  }

  size_t total_bytes = n_elems * elem_bytes;
  if (total_bytes == 0 || dout == nullptr)
    return -1;

  // For rotating workloads (block_count > 1) the hipblaslt hot-call loop
  // cycles through block_count output slices using index (i % block_count).
  // After hot_calls iterations the last slice written is at index:
  //   (hot_calls - 1) % block_count
  // Advance dout to that slice so we CRC the actual output, not stale slice 0.
  // This only applies to dd-based paths; the rocblas classic path (dc) does
  // not rotate its output pointer and always writes to slice 0.
  if (block_count > 1 && dout == dd) {
    size_t last_block = (hot_calls > 0) ? (hot_calls - 1) % block_count : 0;
    dout = static_cast<uint8_t *>(dout) + last_block * total_bytes;
  }

  // (Re-)allocate the host scratch buffer when the output size changes.
  if (hcrc_buf == nullptr || hcrc_buf_bytes < total_bytes) {
    if (hcrc_buf)
      (void)hipHostFree(hcrc_buf);
    hcrc_buf       = nullptr;
    hcrc_buf_bytes = 0;

    if (hipHostMalloc(&hcrc_buf, total_bytes, 0) != hipSuccess)
      return -1;
    hcrc_buf_bytes = total_bytes;
  }

  // Copy the GPU output buffer to host.
  if (hipMemcpy(hcrc_buf, dout, total_bytes, hipMemcpyDeviceToHost) != hipSuccess)
    return -1;

  crc_total_bytes = total_bytes;

  uint32_t crc = crc32_bytes(hcrc_buf, total_bytes);
  last_crc = crc;   // always expose the latest value for cross-GPU comparison
  crc_per_iter.push_back(crc);  // record for normalized cross-GPU comparison

  // Chain this iteration's CRC into the run-level digest.
  // crc32_bytes() above performed an acquire load of crc32_table_ready, so
  // crc32_table entries are visible here without an additional fence.
  {
    const uint8_t *p = reinterpret_cast<const uint8_t *>(&crc);
    for (int j = 0; j < 4; ++j)
      accumulated_crc = (accumulated_crc >> 8) ^
                        crc32_table[(accumulated_crc ^ p[j]) & 0xFFu];
  }

  if (!crc_ref_valid) {
    // First call — store reference CRC and snapshot the output bytes for
    // magnitude analysis on future mismatches.
    crc_ref       = crc;
    crc_ref_valid = true;

    if (ref_buf == nullptr || ref_buf_bytes < total_bytes) {
      if (ref_buf)
        (void)hipHostFree(ref_buf);
      ref_buf       = nullptr;
      ref_buf_bytes = 0;
      if (hipHostMalloc(&ref_buf, total_bytes, 0) == hipSuccess)
        ref_buf_bytes = total_bytes;
    }
    if (ref_buf)
      std::memcpy(ref_buf, hcrc_buf, total_bytes);

    return 0;
  }

  return (crc != crc_ref) ? 1 : 0;
}

/**
 * Compute the run digest over only the first @p n recorded iterations.
 * Replicates the same CRC-of-CRCs chaining used by compute_output_crc() so
 * the result is comparable to get_run_crc_digest() when n == crc_per_iter.size().
 * Returns 0 when n == 0 or crc_per_iter is empty.
 */
uint32_t rvs_blas::compute_digest_for_n_iters(size_t n) const {
  if (n == 0 || crc_per_iter.empty())
    return 0;
  size_t count = std::min(n, crc_per_iter.size());
  uint32_t acc = 0xFFFFFFFFu;
  for (size_t i = 0; i < count; ++i) {
    const uint8_t *p = reinterpret_cast<const uint8_t *>(&crc_per_iter[i]);
    for (int j = 0; j < 4; ++j)
      acc = (acc >> 8) ^ crc32_table[(acc ^ p[j]) & 0xFFu];
  }
  return acc ^ 0xFFFFFFFFu;
}

/**
 * Compute the magnitude of a CRC mismatch between the current output
 * (hcrc_buf) and the iteration-1 reference snapshot (ref_buf).
 *
 * Both byte-level difference count and a relative Frobenius norm are returned
 * so callers can quickly triage whether a detected SDC event is a single
 * flipped bit or a large-scale computation error.
 *
 * Must only be called after compute_output_crc() has returned 1 (mismatch).
 */
void rvs_blas::compute_mismatch_magnitude(uint32_t &damaged_bytes,
                                           uint32_t &total_bytes_out,
                                           double   &fnorm) const {
  damaged_bytes    = 0;
  total_bytes_out  = 0;
  fnorm            = -1.0;

  if (!ref_buf || !hcrc_buf || crc_total_bytes == 0)
    return;

  const size_t nb = std::min(ref_buf_bytes, crc_total_bytes);

  // Byte-level difference count.
  const uint8_t *cur = reinterpret_cast<const uint8_t *>(hcrc_buf);
  const uint8_t *ref = reinterpret_cast<const uint8_t *>(ref_buf);
  uint32_t diff_count = 0;
  for (size_t i = 0; i < nb; ++i)
    if (cur[i] != ref[i])
      ++diff_count;

  damaged_bytes   = diff_count;
  total_bytes_out = static_cast<uint32_t>(nb);

  // Frobenius norm: ||current - ref||_F / ||ref||_F
  // Use the same element type as the output buffer.
  const int64_t M    = static_cast<int64_t>(m);
  const int64_t N    = static_cast<int64_t>(n);
  const int64_t lda  = static_cast<int64_t>(blas_ldc_offset);
  const size_t  n_elems = M * N;

  if (ops_type == "sgemm") {
    if (nb >= n_elems * sizeof(float))
      fnorm = std::abs(check_norm_error('F', M, N, lda,
                reinterpret_cast<float *>(ref_buf),
                reinterpret_cast<float *>(hcrc_buf)));
  } else if (ops_type == "dgemm") {
    if (nb >= n_elems * sizeof(double))
      fnorm = std::abs(check_norm_error('F', M, N, lda,
                reinterpret_cast<double *>(ref_buf),
                reinterpret_cast<double *>(hcrc_buf)));
  } else if (data_type == "fp32_r") {
    if (nb >= n_elems * sizeof(float))
      fnorm = std::abs(check_norm_error('F', M, N, lda,
                reinterpret_cast<float *>(ref_buf),
                reinterpret_cast<float *>(hcrc_buf)));
  } else if (data_type == "fp64_r") {
    if (nb >= n_elems * sizeof(double))
      fnorm = std::abs(check_norm_error('F', M, N, lda,
                reinterpret_cast<double *>(ref_buf),
                reinterpret_cast<double *>(hcrc_buf)));
  } else if (data_type == "fp16_r") {
    if (nb >= n_elems * 2u)
      fnorm = std::abs(check_norm_error('F', M, N, lda,
                reinterpret_cast<rocblas_half *>(ref_buf),
                reinterpret_cast<rocblas_half *>(hcrc_buf)));
  } else if (data_type == "bf16_r") {
    if (nb >= n_elems * 2u)
      fnorm = std::abs(check_norm_error('F', M, N, lda,
                reinterpret_cast<rocblas_bfloat16 *>(ref_buf),
                reinterpret_cast<rocblas_bfloat16 *>(hcrc_buf)));
  }
  // For fp8, fp4, fp6, i8, mxfp8 the output is already upcast to float/fp32
  // by hipblaslt; elem_bytes == sizeof(float) for those paths so we can
  // treat them as float32 for the norm as well.
  else if (data_type == "fp8_r"        || data_type == "fp8_e4m3_r" ||
           data_type == "fp8_e5m2_r"   || data_type == "fp4_r"      ||
           data_type == "fp6_e3m2_r"   || data_type == "fp6_e2m3_r" ||
           data_type == "mxfp8_e4m3_r" || data_type == "mxfp8_e5m2_r") {
    if (nb >= n_elems * sizeof(float))
      fnorm = std::abs(check_norm_error('F', M, N, lda,
                reinterpret_cast<float *>(ref_buf),
                reinterpret_cast<float *>(hcrc_buf)));
  }
  // hgemm: rocblas_half (2-byte) output on the dc path.
  else if (ops_type == "hgemm") {
    if (nb >= n_elems * 2u)
      fnorm = std::abs(check_norm_error('F', M, N, lda,
                reinterpret_cast<rocblas_half *>(ref_buf),
                reinterpret_cast<rocblas_half *>(hcrc_buf)));
  }
}

/**
 * Set gemm error stimulation parameters.
 * Note: This function is meant only for test purpose !!!
 * @param[in] _error_freq gemm calls per error injection.
 * @param[in] _error_count no. of errors injected in gemm result.
 */
void rvs_blas::set_gemm_error(uint64_t _error_freq, uint64_t _error_count) {

  error_freq = _error_freq;
  error_count = _error_count;
}

/**
 * @brief Compute the byte sizes of the ha, hb, hc host buffers as allocated
 *        by allocate_host_matrix_mem().  Mirrors that function's logic so the
 *        counts are always consistent.  Returns zeros for the "hiprand" path
 *        (host buffers are not allocated in that mode).
 */
static void s_host_matrix_byte_sizes(const std::string &ops_type,
                                     const std::string &data_type,
                                     const std::string &blas_source,
                                     const std::string &matrix_init,
                                     size_t size_a, size_t size_b, size_t size_c,
                                     uint64_t block_count,
                                     size_t &out_a, size_t &out_b, size_t &out_c)
{
  out_a = out_b = out_c = 0;

  if (matrix_init == "hiprand")
    return;

  if (ops_type == "sgemm") {
    out_a = sizeof(float) * size_a;
    out_b = sizeof(float) * size_b;
    out_c = sizeof(float) * size_c;
    return;
  }
  if (ops_type == "dgemm") {
    out_a = sizeof(double) * size_a;
    out_b = sizeof(double) * size_b;
    out_c = sizeof(double) * size_c;
    return;
  }
  if (ops_type == "hgemm") {
    out_a = sizeof(rocblas_half) * size_a;
    out_b = sizeof(rocblas_half) * size_b;
    out_c = sizeof(rocblas_half) * size_c;
    return;
  }
  if (data_type == "fp4_r"       || data_type == "fp6_e3m2_r"  ||
      data_type == "fp6_e2m3_r"  || data_type == "mxfp8_e4m3_r" ||
      data_type == "mxfp8_e5m2_r") {
    if (blas_source == "hipblaslt") {
      out_a = sizeof(uint8_t) * size_a * block_count;
      out_b = sizeof(uint8_t) * size_b * block_count;
      out_c = sizeof(float)   * size_c * block_count;
    }
    return;
  }
  if (data_type == "fp8_r") {
    if (blas_source == "rocblas") {
      // rocblas_f8 and unsigned char are both 1 byte.
      out_a = size_a;
      out_b = size_b;
      out_c = size_c;
    } else if (blas_source == "hipblaslt") {
      out_a = sizeof(hipblaslt_f8) * size_a * block_count;
      out_b = sizeof(hipblaslt_f8) * size_b * block_count;
      out_c = sizeof(float)        * size_c * block_count;
    }
    return;
  }
  if (data_type == "fp8_e4m3_r") {
    out_a = sizeof(hipblaslt_f8)  * size_a * block_count;
    out_b = sizeof(hipblaslt_f8)  * size_b * block_count;
    out_c = sizeof(float)         * size_c * block_count;
    return;
  }
  if (data_type == "fp8_e5m2_r") {
    out_a = sizeof(hipblaslt_bf8) * size_a * block_count;
    out_b = sizeof(hipblaslt_bf8) * size_b * block_count;
    out_c = sizeof(float)         * size_c * block_count;
    return;
  }
  if (data_type == "fp16_r") {
    if (blas_source == "rocblas") {
      out_a = sizeof(rocblas_half) * size_a;
      out_b = sizeof(rocblas_half) * size_b;
      out_c = sizeof(rocblas_half) * size_c;
    } else if (blas_source == "hipblaslt") {
      out_a = sizeof(hipblasLtHalf) * size_a * block_count;
      out_b = sizeof(hipblasLtHalf) * size_b * block_count;
      out_c = sizeof(hipblasLtHalf) * size_c * block_count;
    }
    return;
  }
  if (data_type == "bf16_r") {
    if (blas_source == "rocblas") {
      out_a = sizeof(rocblas_bfloat16) * size_a;
      out_b = sizeof(rocblas_bfloat16) * size_b;
      out_c = sizeof(rocblas_bfloat16) * size_c;
    } else if (blas_source == "hipblaslt") {
      out_a = sizeof(hipblasLtBfloat16) * size_a * block_count;
      out_b = sizeof(hipblasLtBfloat16) * size_b * block_count;
      out_c = sizeof(hipblasLtBfloat16) * size_c * block_count;
    }
    return;
  }
  if (data_type == "i8_r") {
    out_a = sizeof(int8_t) * size_a * block_count;
    out_b = sizeof(int8_t) * size_b * block_count;
    out_c = sizeof(int8_t) * size_c * block_count;
    return;
  }
  if (data_type == "fp32_r") {
    out_a = sizeof(float) * size_a * block_count;
    out_b = sizeof(float) * size_b * block_count;
    out_c = sizeof(float) * size_c * block_count;
    return;
  }
  if (data_type == "fp64_r") {
    out_a = sizeof(double) * size_a * block_count;
    out_b = sizeof(double) * size_b * block_count;
    out_c = sizeof(double) * size_c * block_count;
    return;
  }
}

void rvs_blas::get_host_matrix_bytes(std::vector<uint8_t> &a,
                                     std::vector<uint8_t> &b,
                                     std::vector<uint8_t> &c) const
{
  size_t bytes_a, bytes_b, bytes_c;
  s_host_matrix_byte_sizes(ops_type, data_type, blas_source, matrix_init,
                            size_a, size_b, size_c, block_count,
                            bytes_a, bytes_b, bytes_c);

  a.resize(bytes_a);
  b.resize(bytes_b);
  c.resize(bytes_c);

  if (bytes_a && ha) std::memcpy(a.data(), ha, bytes_a);
  if (bytes_b && hb) std::memcpy(b.data(), hb, bytes_b);
  if (bytes_c && hc) std::memcpy(c.data(), hc, bytes_c);
}

void rvs_blas::inject_host_matrix_data(const std::vector<uint8_t> &a,
                                       const std::vector<uint8_t> &b,
                                       const std::vector<uint8_t> &c)
{
  size_t bytes_a, bytes_b, bytes_c;
  s_host_matrix_byte_sizes(ops_type, data_type, blas_source, matrix_init,
                            size_a, size_b, size_c, block_count,
                            bytes_a, bytes_b, bytes_c);

  assert(a.size() == bytes_a && "inject_host_matrix_data: size_a mismatch");
  assert(b.size() == bytes_b && "inject_host_matrix_data: size_b mismatch");
  assert(c.size() == bytes_c && "inject_host_matrix_data: size_c mismatch");

  if (bytes_a && ha) std::memcpy(ha, a.data(), bytes_a);
  if (bytes_b && hb) std::memcpy(hb, b.data(), bytes_b);
  if (bytes_c && hc) std::memcpy(hc, c.data(), bytes_c);
}

void rvs_blas::get_host_matrix_input_crcs(uint32_t &crc_a,
                                          uint32_t &crc_b,
                                          uint32_t &crc_c) const
{
  size_t bytes_a, bytes_b, bytes_c;
  s_host_matrix_byte_sizes(ops_type, data_type, blas_source, matrix_init,
                            size_a, size_b, size_c, block_count,
                            bytes_a, bytes_b, bytes_c);

  crc_a = (bytes_a && ha) ? crc32_bytes(ha, bytes_a) : 0u;
  crc_b = (bytes_b && hb) ? crc32_bytes(hb, bytes_b) : 0u;
  crc_c = (bytes_c && hc) ? crc32_bytes(hc, bytes_c) : 0u;
}

void rvs_blas::get_host_scale_crcs(uint32_t &crc_sa, uint32_t &crc_sb) const
{
  size_t bytes_sa = hsa ? sizeof(uint8_t) * hbl_scale_a_size * block_count : 0u;
  size_t bytes_sb = hsb ? sizeof(uint8_t) * hbl_scale_b_size * block_count : 0u;
  crc_sa = (bytes_sa && hsa) ? crc32_bytes(hsa, bytes_sa) : 0u;
  crc_sb = (bytes_sb && hsb) ? crc32_bytes(hsb, bytes_sb) : 0u;
}

void rvs_blas::get_host_scale_bytes(std::vector<uint8_t> &sa,
                                    std::vector<uint8_t> &sb) const
{
  size_t bytes_sa = hsa ? sizeof(uint8_t) * hbl_scale_a_size * block_count : 0u;
  size_t bytes_sb = hsb ? sizeof(uint8_t) * hbl_scale_b_size * block_count : 0u;
  sa.resize(bytes_sa);
  sb.resize(bytes_sb);
  if (bytes_sa && hsa) std::memcpy(sa.data(), hsa, bytes_sa);
  if (bytes_sb && hsb) std::memcpy(sb.data(), hsb, bytes_sb);
}

void rvs_blas::inject_host_scale_data(const std::vector<uint8_t> &sa,
                                      const std::vector<uint8_t> &sb)
{
  size_t bytes_sa = hsa ? sizeof(uint8_t) * hbl_scale_a_size * block_count : 0u;
  size_t bytes_sb = hsb ? sizeof(uint8_t) * hbl_scale_b_size * block_count : 0u;
  assert(sa.size() == bytes_sa && "inject_host_scale_data: scale_a size mismatch");
  assert(sb.size() == bytes_sb && "inject_host_scale_data: scale_b size mismatch");
  if (bytes_sa && hsa) std::memcpy(hsa, sa.data(), bytes_sa);
  if (bytes_sb && hsb) std::memcpy(hsb, sb.data(), bytes_sb);
}

#include <mxDataGenerator/DataGenerator.hpp>

template <typename DT>
std::vector<uint8_t> unpackData(std::vector<uint8_t> const& dataBytes)
{
    // Only F4 and F6 need to unpack data.
    static_assert(
        std::is_same_v<
            DT,
            DGen::
                ocp_e2m1_mxfp4> || std::is_same_v<DT, DGen::ocp_e3m2_mxfp6> || std::is_same_v<DT, DGen::ocp_e2m3_mxfp6>);

    if constexpr(std::is_same_v<DT,
                                DGen::ocp_e3m2_mxfp6> || std::is_same_v<DT, DGen::ocp_e2m3_mxfp6>)
    {
        std::vector<uint8_t> unpackedDataBytes(dataBytes.size() * 8 / 6);
#pragma omp parallel for
        for(int i = 0; i < dataBytes.size(); i++)
        {
            int const f6_id = (i * 6) / 8;
            uint8_t   value = 0;
            switch(i % 4)
            {
            case 0:
                value = (dataBytes[f6_id] & 0x3F);
                break;
            case 1:
                value = ((dataBytes[f6_id] & 0xC0) >> 6) | ((dataBytes[f6_id + 1] & 0xF) << 2);
                break;
            case 2:
                value = ((dataBytes[f6_id] & 0xF0) >> 4) | ((dataBytes[f6_id + 1] & 0x3) << 4);
                break;
            case 3:
                value = ((dataBytes[f6_id] & 0xFC) >> 2);
                break;
            }
            unpackedDataBytes[i] = value;
        }
        return unpackedDataBytes;
    }
    else
    {
        std::vector<uint8_t> unpackedDataBytes(dataBytes.size() * 2);
#pragma omp parallel for
        for(int i = 0; i < dataBytes.size(); i++)
        {
            unpackedDataBytes[i * 2]     = (dataBytes[i] & 0x0F);
            unpackedDataBytes[i * 2 + 1] = (dataBytes[i] >> 4);
        }
        return unpackedDataBytes;
    }
}

template <typename DT>
void packData(std::vector<uint8_t> const& dataBytes, uint8_t* packedData)
{
    // Only F4 and F6 need to unpack data.
    static_assert(
        std::is_same_v<
            DT,
            DGen::
                ocp_e2m1_mxfp4> || std::is_same_v<DT, DGen::ocp_e3m2_mxfp6> || std::is_same_v<DT, DGen::ocp_e2m3_mxfp6>);

    if constexpr(std::is_same_v<DT,
                                DGen::ocp_e3m2_mxfp6> || std::is_same_v<DT, DGen::ocp_e2m3_mxfp6>)
    {
        auto const total = dataBytes.size() * 6 / 8;
#pragma omp parallel for
        for(int i = 0; i < total; i += 3)
        {
            auto const f8_id = i * 8 / 6;

            packedData[i] = (dataBytes[f8_id] & 0x3F);
            packedData[i] |= ((dataBytes[f8_id + 1] & 0x03) << 6);

            packedData[i + 1] = ((dataBytes[f8_id + 1] & 0xFC) >> 2);
            packedData[i + 1] |= ((dataBytes[f8_id + 2] & 0x03) << 6);

            packedData[i + 2] = ((dataBytes[f8_id + 2] & 0xFC) >> 6);
            packedData[i + 2] |= ((dataBytes[f8_id + 3] & 0x3F) << 2);
        }
    }
    else
    {
#pragma omp parallel for
        for(int i = 0; i < dataBytes.size() / 2; i++)
        {
            packedData[i] = (dataBytes[2 * i] & 0x0F);
            packedData[i] |= (dataBytes[2 * i + 1] << 4);
        }
    }
}

/**
 * @brief Align data with scale and return reference floats
 *
 * mxDataGenerator returns data and scale in which every consecutive
 * 32 data share a scale (i.e., data 0-31 use scale 0, data 32-63 use
 * scale 1, etc.). But when doing matrix multiplication with non-transpose
 * matrix A or transpose matrix B, the data and scale are accessed in a
 * different order (see the example in comment below). This function
 * re-arranges the data to let the data use the correct scale.
 * Note, the passed-in dataBytes will be changed due to the rearrangement.
 *
 * @return float values of generated MX type data aligned with scale
 */
template <typename DT>
std::vector<float> getAlignedFloat(std::vector<uint8_t>&       dataBytes,
                                   std::vector<uint8_t> const& scaleBytes,
                                   std::array<int, 2> const    sizes,
                                   int                         elementsPerMXBlock,
                                   bool                        isMatrixA)
{
    std::vector<float>   refFloat(sizes[0] * sizes[1], 0.0);
    std::vector<uint8_t> alignedDataBytes(dataBytes.size());

    if(isMatrixA) // non-transpose
    {
        int M = sizes[0];
        int K = sizes[1];

        // For example, assume matrix A is 128x128 and elementsPerMXBlock is 32.
        // Before aligned,
        //
        //  mk     m     k       scale ID
        //  0      0     0           0
        //  1      1     0           1     (data at index 1 use scale 1 not 0)
        //  2      2     0           2
        //            ...
        //  127   127    0          127
        //
        //  128    0     1           0
        //  129    1     1           1
        //            ...
        //  255   127    1          127
        //            ...
        //
        // To align data with scale,
        //
        //  mk     m     k       scale ID      data id
        //  0      0     0           0            0
        //  1      1     0           1           32
        //  2      2     0           2           64
        //            ...
        // 127    127    0          127        4064 (127 x 32)
        //
        // We move data at index 32 to index 1 (because the index 1
        // is using scale 1), data at index 64 to index 2, and so on.

#pragma omp parallel for
        for(size_t mk = 0; mk < M * K; ++mk)
        {
            auto m        = mk % M;
            auto k        = mk / M;
            auto scale_id = (k / elementsPerMXBlock) * M + m;

            auto data_id         = scale_id * elementsPerMXBlock + k % elementsPerMXBlock;
            alignedDataBytes[mk] = dataBytes[data_id];
            refFloat[mk]
                = DGen::toFloat<DT>(scaleBytes.data(), dataBytes.data(), scale_id, data_id);
        }
        std::swap(dataBytes, alignedDataBytes);
    }
    else // transpose matrixB
    {
        int N = sizes[0];
        int K = sizes[1];

#pragma omp parallel for
        for(size_t kn = 0; kn < K * N; ++kn)
        {
            auto k        = kn / N;
            auto n        = kn % N;
            auto scale_id = (k / elementsPerMXBlock) * N + n;

            auto data_id         = scale_id * elementsPerMXBlock + k % elementsPerMXBlock;
            alignedDataBytes[kn] = dataBytes[data_id];
            refFloat[kn]
                = DGen::toFloat<DT>(scaleBytes.data(), dataBytes.data(), scale_id, data_id);
        }
        std::swap(dataBytes, alignedDataBytes);
    }
    return refFloat;
}

template <typename T, typename DT>
std::vector<float> generateData(T                           dgen,
                                void*                       data,
                                void*                       scale,
                                std::vector<int>            sizes,
                                std::vector<int>            strides,
                                uint32_t                    seed,
                                DGen::DataGeneratorOptions& opt,
                                int                         elementsPerMXBlock,
                                bool                        isTranspose,
                                bool                        isMatrixA)
{
    dgen.setSeed(seed);
    dgen.generate({sizes.begin(), sizes.end()}, {strides.begin(), strides.end()}, opt);

    std::vector<uint8_t> dataBytes = dgen.getDataBytes();
    std::memcpy(data, dataBytes.data(), dataBytes.size() * sizeof(uint8_t));

    std::vector<uint8_t> scaleBytes = dgen.getScaleBytes();
    std::memcpy(scale, scaleBytes.data(), scaleBytes.size() * sizeof(uint8_t));

    if((isMatrixA && isTranspose) || (!isMatrixA && !isTranspose))
    {
        // For (1) transposed matrixA and (2) non-transposed matrixB,
        // return the reference float directly since they are aligned already.
        return dgen.getReferenceFloat();
    }

    // For types smaller than 8-bit, mxDataGenerator returns packed data (i.e., two FP4 will be
    // stored in a uint8_t), so unpacking the data is required before converting them to float
    if constexpr(std::is_same_v<DT,
                                DGen::ocp_e5m2_mxfp8> || std::is_same_v<DT, DGen::ocp_e4m3_mxfp8>)
    {
        auto ret = getAlignedFloat<DT>(
            dataBytes, scaleBytes, {sizes[0], sizes[1]}, elementsPerMXBlock, isMatrixA);
        std::memcpy(data, dataBytes.data(), dataBytes.size() * sizeof(uint8_t));
        return ret;
    }
    else if constexpr(std::is_same_v<
                          DT,
                          DGen::ocp_e3m2_mxfp6> || std::is_same_v<DT, DGen::ocp_e2m3_mxfp6>)
    {
        auto unpackedDataBytes = unpackData<DT>(dataBytes);
        auto ret               = getAlignedFloat<DT>(
            unpackedDataBytes, scaleBytes, {sizes[0], sizes[1]}, elementsPerMXBlock, isMatrixA);
        // GPU expects the data are packed
        packData<DT>(unpackedDataBytes, static_cast<uint8_t*>(data));
        return ret;
    }
    else if constexpr(std::is_same_v<DT, DGen::ocp_e2m1_mxfp4>)
    {
        auto unpackedDataBytes = unpackData<DT>(dataBytes);
        auto ret               = getAlignedFloat<DT>(
            unpackedDataBytes, scaleBytes, {sizes[0], sizes[1]}, elementsPerMXBlock, isMatrixA);
        // GPU expects the data are packed
        packData<DT>(unpackedDataBytes, static_cast<uint8_t*>(data));
        return ret;
    }
    else
    {
        throw std::runtime_error("Unsupported data types in MX data generation!");
    }
}

/**
 * @brief Generate random data for OCP (MX) F8/F6/F4 types
 *
 * The generated data consist of data part and scale part,
 * and the corresponding float values (combine data and scale)
 * will be returned.
 *
 * @return float values of generated MX type data
 */
std::vector<float> rvs_blas::generateMXInput(hipDataType            dataType,
                                   void*                  data,
                                   void*                  scale,
                                   int                    rowSize,
                                   int                    colSize,
                                   int                    stride,
                                   bool                   isTranspose,
                                   int const              scaleBlockRowSize,
                                   int const              scaleBlockColSize,
                                   bool                   isMatrixA,
                                   std::string_view const initMethod,
                                   float                  min_val,
                                   float                  max_val)
{
    using namespace DGen;

    DataGeneratorOptions opt;
    opt.min          = min_val;
    opt.max          = max_val;
    opt.blockScaling = scaleBlockRowSize * scaleBlockColSize;
    if(initMethod == "Bounded")
        opt.initMode = Bounded{};
    else
        opt.initMode = TrigonometricFromFloat{};

    const uint32_t seed = 1713573849;

    std::vector<int> sizes{rowSize, colSize};
    std::vector<int> strides;

    strides.push_back(1);
    strides.push_back(stride);

    auto const elementsPerMXBlock = scaleBlockRowSize * scaleBlockColSize;

    if(dataType == HIP_R_8F_E5M2)
    {
        DGen::DataGenerator<DGen::ocp_e5m2_mxfp8> dgen;
        return generateData<decltype(dgen), DGen::ocp_e5m2_mxfp8>(dgen,
                                                                  data,
                                                                  scale,
                                                                  sizes,
                                                                  strides,
                                                                  seed,
                                                                  opt,
                                                                  elementsPerMXBlock,
                                                                  isTranspose,
                                                                  isMatrixA);
    }
    else if(dataType == HIP_R_8F_E4M3)
    {
        DGen::DataGenerator<DGen::ocp_e4m3_mxfp8> dgen;
        return generateData<decltype(dgen), DGen::ocp_e4m3_mxfp8>(dgen,
                                                                  data,
                                                                  scale,
                                                                  sizes,
                                                                  strides,
                                                                  seed,
                                                                  opt,
                                                                  elementsPerMXBlock,
                                                                  isTranspose,
                                                                  isMatrixA);
    }
    else if(static_cast<hipDataType>(dataType) == HIP_R_6F_E2M3)
    {
        DGen::DataGenerator<DGen::ocp_e2m3_mxfp6> dgen;
        return generateData<decltype(dgen), DGen::ocp_e2m3_mxfp6>(dgen,
                                                                  data,
                                                                  scale,
                                                                  sizes,
                                                                  strides,
                                                                  seed,
                                                                  opt,
                                                                  elementsPerMXBlock,
                                                                  isTranspose,
                                                                  isMatrixA);
    }
    else if(static_cast<hipDataType>(dataType) == HIP_R_6F_E3M2)
    {
        DGen::DataGenerator<DGen::ocp_e3m2_mxfp6> dgen;
        return generateData<decltype(dgen), DGen::ocp_e3m2_mxfp6>(dgen,
                                                                  data,
                                                                  scale,
                                                                  sizes,
                                                                  strides,
                                                                  seed,
                                                                  opt,
                                                                  elementsPerMXBlock,
                                                                  isTranspose,
                                                                  isMatrixA);
    }
    else if(static_cast<hipDataType>(dataType) == HIP_R_4F_E2M1)
    {
        DGen::DataGenerator<DGen::ocp_e2m1_mxfp4> dgen;
        return generateData<decltype(dgen), DGen::ocp_e2m1_mxfp4>(dgen,
                                                                  data,
                                                                  scale,
                                                                  sizes,
                                                                  strides,
                                                                  seed,
                                                                  opt,
                                                                  elementsPerMXBlock,
                                                                  isTranspose,
                                                                  isMatrixA);
    }
    else
    {
        throw std::runtime_error("Unsupported data types in MX data generation!");
    }
}

