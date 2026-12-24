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

#include <unistd.h>
#include <string>
#include <iostream>
#include <chrono>
#include <memory>
#include <exception>

#include "include/rvs_module.h"
#include "include/rvsloglp.h"

#include "include/tst_worker.h"

#define MODULE_NAME                             "tst"
#define MAX_MS_TRAIN_GPU                        1000
#define MAX_MS_WAIT_BLAS_THREAD                 10000
#define SGEMM_DELAY_FREQ_DEV                    10

#define TST_RESULT_PASS_MESSAGE                 "TRUE"
#define TST_RESULT_FAIL_MESSAGE                 "FALSE"

#define TST_BLAS_FAILURE                        "BLAS setup failed!"
#define TST_SGEMM_FAILURE                       "GPU failed to run the SGEMMs!"

#define TST_JSON_TARGET_TEMP_KEY                  "target_temp"
#define TST_JSON_THROTTLE_TEMP_KEY                 "throttle_temp"

#define TST_TARGET_MESSAGE                      "target"
#define TST_DTYPE_MESSAGE                       "dtype"
#define TST_PWR_TARGET_ACHIEVED_MSG             "target achieved"
#define TST_PWR_RAMP_EXCEEDED_MSG               "ramp time exceeded"
#define TST_PASS_KEY                            "pass"

#define TST_JSON_LOG_GPU_ID_KEY                 "gpu_id"
#define TST_JSON_LOG_GPU_IDX_KEY                "gpu_index"
#define TST_MEM_ALLOC_ERROR                     1
#define TST_BLAS_ERROR                          2
#define TST_BLAS_MEMCPY_ERROR                   3
#define TST_BLAS_ITERATIONS                     25
#define TST_LOG_GFLOPS_INTERVAL_KEY             "GFLOPS"
#define TST_AVERAGE_EDGE_TEMP_KEY               "average edge temperature"
#define TST_AVERAGE_JUNCTION_TEMP_KEY               "average junction temperature"
#define TST_MAX_EDGE_TEMP_KEY                   "max edge temperature"
#define TST_MAX_JUNCTION_TEMP_KEY               "max junction temperature"

using std::string;

bool TSTWorker::bjson = false;

/**
 * @brief computes the difference (in milliseconds) between 2 points in time
 * @param t_end second point in time
 * @param t_start first point in time
 * @return time difference in milliseconds
 */
static uint64_t time_diff(
                std::chrono::time_point<std::chrono::system_clock> t_end,
                std::chrono::time_point<std::chrono::system_clock> t_start) {
    auto milliseconds = std::chrono::duration_cast<std::chrono::milliseconds>(
                            t_end - t_start);
    return milliseconds.count();
}


/**
 * @brief class default constructor
 */
TSTWorker::TSTWorker():endtest(false) {
}

TSTWorker::~TSTWorker() {
}

/**
 * @brief logs the Gflops computed over the last log_interval period
 * @param gflops_interval the Gflops that the GPU achieved
 */
void TSTWorker::log_interval_gflops(double gflops_interval) {
    string msg;
    msg = " GPU flops :" + std::to_string(gflops_interval);
    rvs::lp::Log(msg, rvs::logtrace);

}

/**
 * @brief Thread function to execute blas gemm operations for GPU workload.
 */
void TSTWorker::computeThread(void) {

    std::chrono::time_point<std::chrono::system_clock> tst_start_time, tst_end_time, iter_start_time;
    double timetakenforoneiteration;
    double gflops_interval;
    double duration;
    string msg;

    uint64_t size_a;
    uint64_t size_b;
    uint64_t size_c;

    duration = 0;

    if(matrix_size_a && matrix_size_b && matrix_size_c) {
        size_a = matrix_size_a;
        size_b = matrix_size_b;
        size_c = matrix_size_c;
    }
    else {
        size_a = matrix_size;
        size_b = matrix_size;
        size_c = matrix_size;
    }

    // setup rvsBlas
    gpu_blas = std::unique_ptr<rvs_blas>(new rvs_blas(gpu_device_index, size_a, size_b, size_c, matrix_init,
          tst_trans_a, tst_trans_b, tst_alpha_val, tst_beta_val, tst_lda_offset, tst_ldb_offset, tst_ldc_offset, tst_ldd_offset,
          tst_ops_type, tst_data_type, gemm_mode, batch_size, stride_a, stride_b, stride_c, stride_d, blas_source, compute_type,
          tst_out_data_type, "", "", 0, tst_hot_calls));

    bool blas_ready = !gpu_blas->error();
    if (blas_ready) {
        //Genreate random matrix data
        gpu_blas->generate_random_matrix_data();

        //Copy data to GPU
        blas_ready = gpu_blas->copy_data_to_gpu();
    }

    if (!blas_ready) {
        msg = "[" + action_name + "] " + MODULE_NAME + " " +
            std::to_string(gpu_id) + " " + TST_BLAS_FAILURE;
        rvs::lp::Log(msg, rvs::logerror);
        error = true;
        return;
    }

    tst_start_time = std::chrono::system_clock::now();

    //Hit the GPU with load to increase temperature
    while ( (duration < run_duration_ms) && (endtest == false) ){
        iter_start_time = std::chrono::system_clock::now();

        //call the gemm blas and wait for it to complete
        if(!gpu_blas->run_blas_gemm(tst_hot_calls) || !gpu_blas->is_gemm_op_complete()) {
          msg = "[" + action_name + "] " + MODULE_NAME + " " +
            std::to_string(gpu_id) + " " + " BLAS gemm operations failed !!! ";
          rvs::lp::Log(msg, rvs::logerror);
          error = true;
          break;
        }

        //get the end time
        tst_end_time = std::chrono::system_clock::now();
        //Duration in the call
        duration = time_diff(tst_end_time, tst_start_time);

        //Time taken by this iteration (hot calls gemms) in seconds
        timetakenforoneiteration = std::chrono::duration<double>(tst_end_time - iter_start_time).count();
        //calculating Gemm count
        gflops_interval = (gpu_blas->gemm_gflop_count() * tst_hot_calls)/timetakenforoneiteration;
        //Print the gflops interval
        log_interval_gflops(gflops_interval);
    }
}

static std::string temp_to_str(float temp, int width = 0) {
  char buff[32];
  snprintf(buff, sizeof(buff), "%*.1f", width, temp);
  return buff;
}

/**
 * @brief performs the Thermal Stress Test (TST) on 
 * the given GPU (attempts to sustain the target thermal).
 * @return true if test succeeded, false otherwise
 */
bool TSTWorker::do_thermal_stress(void) {

    std::chrono::time_point<std::chrono::system_clock> tst_start_time,
        end_time;
    uint64_t  total_time_ms;
    int64_t   temperature = 0;
    float     cur_edge_temperature = 0;
    float     max_edge_temperature = 0;
    float     cur_junction_temperature = 0;
    float     max_junction_temperature = 0;
    double    sum_edge_temperature = 0;
    double    sum_junction_temperature = 0;
    uint64_t  num_edge_samples = 0;
    uint64_t  num_junction_samples = 0;
    string    msg;
    rvs::action_result_t action_result;
    amdsmi_status_t smi_stat;
    auto desc = action_descriptor{action_name, MODULE_NAME, gpu_id}; 
    char gpuid_buff[12];

    snprintf(gpuid_buff, sizeof(gpuid_buff), "%5d", gpu_id);

    // Initiate blas workload thread
    std::thread t(&TSTWorker::computeThread, this);

    // Record ramp-up start time
    tst_start_time = std::chrono::system_clock::now();

    for (;;) {

        // Check if stop signal was received or the blas workload failed
        if (rvs::lp::Stopping() || error)
            break;

        // A failed read must not be reported as the previous sample
        cur_edge_temperature = 0;
        cur_junction_temperature = 0;

        // Get GPU's current edge temperature
        smi_stat = amdsmi_get_temp_metric(smi_device_handle, AMDSMI_TEMPERATURE_TYPE_EDGE,
                AMDSMI_TEMP_CURRENT, &temperature);
        if (smi_stat == AMDSMI_STATUS_SUCCESS) {
            cur_edge_temperature = static_cast<float>(temperature);
        }
        
        temperature = 0;
   
        // Get GPU's current junction temperature
        smi_stat = amdsmi_get_temp_metric(smi_device_handle, AMDSMI_TEMPERATURE_TYPE_JUNCTION ,
                AMDSMI_TEMP_CURRENT, &temperature);
        if (smi_stat == AMDSMI_STATUS_SUCCESS) {
            cur_junction_temperature = static_cast<float>(temperature);
        }

        // Edge temperature is not reported on some GPUs (e.g. MI355X)
        msg = "[" + action_name + "] " + "[GPU:: " + gpuid_buff + "] " + "Temperature(C) ";
        if (cur_edge_temperature > 0)
            msg += "edge " + temp_to_str(cur_edge_temperature, 5) + " ";
        msg += "junction " + temp_to_str(cur_junction_temperature, 5);
        rvs::lp::Log(msg, rvs::logresults);

        end_time = std::chrono::system_clock::now();

        total_time_ms = time_diff(end_time, tst_start_time);

        // The average covers the hold phase only; the ramp-up from idle would pull it down
        bool ramp_done = (total_time_ms >= ramp_interval);

        // Update edge temperature to max if it is valid
        if(cur_edge_temperature > 0) {
            // Max. of edge temperature
            max_edge_temperature = std::max(max_edge_temperature, cur_edge_temperature);
            if (ramp_done) {
                sum_edge_temperature += cur_edge_temperature;
                num_edge_samples++;
            }
        }

        // Update junction temperature to max if it is valid
        if(cur_junction_temperature > 0) {
            // Max. of junction temperature
            max_junction_temperature = std::max(max_junction_temperature, cur_junction_temperature);
            if (ramp_done) {
                sum_junction_temperature += cur_junction_temperature;
                num_junction_samples++;
            }
        }

        msg = "[" + action_name + "] " + MODULE_NAME + " " +
            std::to_string(gpu_id) + " " + " Total time in ms " + " " + std::to_string(total_time_ms) +
            " Run duration in ms " + " " + std::to_string(run_duration_ms);
        rvs::lp::Log(msg, rvs::logtrace);

        if (total_time_ms > run_duration_ms) {
            break;
        }

        // It doesnt make sense to read temperature continously so slowing down
        sleep(sample_interval);
    }

    // Stop the blas workload before the verdict, so that a blas failure
    // in the last sampling period is not reported as a thermal result
    endtest = true;

    if (true == t.joinable()) {

        try {
            t.join();
        }
        catch (std::exception& e) {
            std::cout << "Standard exception: " << e.what() << std::endl;
        }
    }

    // No verdict for a stopped or failed run
    if (rvs::lp::Stopping() || error)
        return result;

    // No edge sample means the sensor is absent (e.g. MI355X), not 0 C
    string max_edge_str = (max_edge_temperature > 0) ? temp_to_str(max_edge_temperature) : "N/A";
    string avg_edge_str = (num_edge_samples > 0) ?
        temp_to_str(sum_edge_temperature / num_edge_samples) : "N/A";

    msg = "[" + action_name + "] " + MODULE_NAME + " " + "GPU " +
        std::to_string(gpu_id) + " " + "max. edge temperature :" + " " + max_edge_str;
    rvs::lp::Log(msg, rvs::loginfo);

    msg = "[" + action_name + "] " + MODULE_NAME + " " + "GPU " +
        std::to_string(gpu_id) + " " + "max. junction temperature :" + " " + std::to_string(max_junction_temperature);
    rvs::lp::Log(msg, rvs::loginfo);

    // The verdict is based on the junction temperature
    if(max_junction_temperature <= 0) {
        msg = "[" + action_name + "] " + MODULE_NAME + " " + "GPU " +
            std::to_string(gpu_id) + " " + "Junction temperature could not be read";
        rvs::lp::Log(msg, rvs::logerror);
        error = true;
        return result;
    }

    string max_junction_str = temp_to_str(max_junction_temperature);
    string avg_junction_str = (num_junction_samples > 0) ?
        temp_to_str(sum_junction_temperature / num_junction_samples) : "N/A";

    temp_summary = "Temperature(C) ";
    if (max_edge_temperature > 0)
        temp_summary += "edge max " + temp_to_str(max_edge_temperature, 5) +
            " avg " + (num_edge_samples > 0 ?
            temp_to_str(sum_edge_temperature / num_edge_samples, 5) : string("  N/A")) + " ";
    temp_summary += "junction max " + temp_to_str(max_junction_temperature, 5) +
        " avg " + (num_junction_samples > 0 ?
        temp_to_str(sum_junction_temperature / num_junction_samples, 5) : string("  N/A"));

    //check whether we reached the target temperature or within the tolerance limit
    if(max_junction_temperature >= (target_temp - (target_temp * tolerance))) {
        msg = "[" + action_name + "] " + MODULE_NAME + " " + "GPU " +
            std::to_string(gpu_id) + " " + " Target temperature met :" + " " + std::to_string(max_junction_temperature);
        rvs::lp::Log(msg, rvs::loginfo);
        result = true;
    }
    else {
        msg = "[" + action_name + "] " + MODULE_NAME + " " + "GPU " +
            std::to_string(gpu_id) + " " + " Target temperature could not be met :" + " " + std::to_string(max_junction_temperature);
        rvs::lp::Log(msg, rvs::loginfo);
        result = false;
    }
    //check whether we reached the trottle temperature
    if(max_junction_temperature >= throttle_temp) {
        msg = "[" + action_name + "] " + MODULE_NAME + " " + "GPU " +
            std::to_string(gpu_id) + " " + " Thermal throttling condition met :" + " " + std::to_string(max_junction_temperature);
        rvs::lp::Log(msg, rvs::loginfo);
    }
    else {
        msg = "[" + action_name + "] " + MODULE_NAME + " " + "GPU " +
            std::to_string(gpu_id) + " " + " Thermal throttling condition could not be met :" + " " + std::to_string(max_junction_temperature);
        rvs::lp::Log(msg, rvs::loginfo);
    }
    if (bjson)
        log_to_json(desc, rvs::logresults,
           TST_JSON_THROTTLE_TEMP_KEY, std::to_string(throttle_temp), 
           TST_JSON_TARGET_TEMP_KEY, std::to_string(target_temp),
           TST_DTYPE_MESSAGE, tst_ops_type,
           TST_MAX_EDGE_TEMP_KEY, max_edge_str,
           TST_AVERAGE_EDGE_TEMP_KEY, avg_edge_str,
           TST_MAX_JUNCTION_TEMP_KEY, max_junction_str,
           TST_AVERAGE_JUNCTION_TEMP_KEY, avg_junction_str,
           "pass", result ? "true" : "false");
    action_result.state = rvs::actionstate::ACTION_RUNNING;
    action_result.status = (true == result) ? rvs::actionstatus::ACTION_SUCCESS : rvs::actionstatus::ACTION_FAILED;
    action_result.output = msg.c_str();
    action.action_callback(&action_result);

    msg = "[" + action_name + "] " + MODULE_NAME + " " +
        std::to_string(gpu_id) + " " + " End of worker thread " ;
    rvs::lp::Log(msg, rvs::loginfo);

    return result;
}

/**
 * @brief performs the TST test on the given GPU
 */
void TSTWorker::run() {
    string msg, err_description;

    // the worker is reused when the action count is greater than 1
    endtest = false;
    result = false;
    error = false;
    temp_summary.clear();

    msg = "[" + action_name + "] " + MODULE_NAME + " " +
            std::to_string(gpu_id) + " start " + std::to_string(throttle_temp);

    rvs::lp::Log(msg, rvs::loginfo);

    // no temperature can be read without the handle (logged by the action)
    if (smi_device_handle == nullptr) {
        error = true;
        return;
    }

    if (run_duration_ms < MAX_MS_TRAIN_GPU)
        run_duration_ms += MAX_MS_TRAIN_GPU;

    bool pass = do_thermal_stress();

    // check if stop signal was received or the test could not be completed
    if (rvs::lp::Stopping() || error)
         return;

    char gpuid_buff[12];
    snprintf(gpuid_buff, sizeof(gpuid_buff), "%5d", gpu_id);

    msg = "[" + action_name + "] "  +
               "[GPU:: " + gpuid_buff + "] " + TST_PASS_KEY + ": " +
               (pass ? TST_RESULT_PASS_MESSAGE : TST_RESULT_FAIL_MESSAGE);
    // TRUE is one character shorter than FALSE; pad so the temperatures line up
    msg += string(pass ? 2 : 1, ' ') + temp_summary;
    rvs::lp::Log(msg, rvs::logresults);

    sleep(5);
}

