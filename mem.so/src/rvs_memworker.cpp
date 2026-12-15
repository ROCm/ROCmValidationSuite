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
#include <memory>
#include <iostream>
#include <sys/time.h>
#include <mutex>
#include <algorithm>

#include "hip/hip_runtime.h"
#include "include/rvs_memworker.h"
#include "include/rvs_memtest.h"
#include "include/rvsloglp.h"

using std::string;

extern void allocate_small_mem(void);
bool MemWorker::bjson = false;
extern thread_local rvs_memdata   memdata;
 

MemWorker::MemWorker() {}
MemWorker::~MemWorker() {}

rvs_memtest_t rvs_memtests[]={
    {test0, (char*)" Test1   [Walking 1 bit]",		       	  1},
    {test1, (char*)" Test2   [Own address test]",		  1},
    {test2, (char*)" Test3   [Moving inversions, ones&zeros]",	  1},
    {test3, (char*)" Test4   [Moving inversions, 8 bit pat]",	  1},
    {test4, (char*)" Test5   [Moving inversions, random pattern]",1},
    {test5, (char*)" Test6   [Block move, 64 moves]",		  1},
    {test6, (char*)" Test7   [Moving inversions, 32 bit pat]",	  1},
    {test7, (char*)" Test8   [Random number sequence]",		  1},
    {test8, (char*)" Test9   [Modulo 20, random pattern]",	  1},
    {test9, (char*)" Test10  [Bit fade test]",			  0},
    {test10, (char*)"Test11  [Memory stress test]",		  1},
};

void MemWorker::init_tests(const std::vector<uint32_t>& exclude_list){
	// Reset every entry: the table is global and shared by all mem actions in a run.
	for (unsigned int i = 0; i < DIM(rvs_memtests); i++) {
		rvs_memtests[i].enabled =
			std::find(exclude_list.begin(), exclude_list.end(), i) == exclude_list.end();
	}
}
#if 0
void MemWorker::allocate_small_mem(void)
{
    //Initialize memory
    HIP_CHECK(hipMalloc((void**)&ptCntOfError, sizeof(unsigned int) )); 
    HIP_CHECK(hipMemset(ptCntOfError, 0, sizeof(unsigned int) )); 

    HIP_CHECK(hipMalloc((void**)&ptFailedAdress, sizeof(unsigned long) * MAX_ERR_RECORD_COUNT));
    HIP_CHECK(hipMemset(ptFailedAdress, 0, sizeof(unsigned long) * MAX_ERR_RECORD_COUNT));

    HIP_CHECK(hipMalloc((void**)&ptExpectedValue, sizeof(unsigned long) * MAX_ERR_RECORD_COUNT));
    HIP_CHECK(hipMemset(ptExpectedValue, 0, sizeof(unsigned long) * MAX_ERR_RECORD_COUNT));

    HIP_CHECK(hipMalloc((void**)&ptCurrentValue, sizeof(unsigned long) * MAX_ERR_RECORD_COUNT));
    HIP_CHECK(hipMemset(ptCurrentValue, 0, sizeof(unsigned long) * MAX_ERR_RECORD_COUNT));

}

void MemWorker::free_small_mem(void)
{
    //Initialize memory
    hipFree((void*)&ptCntOfError);

    hipFree((void*)ptFailedAdress);

    hipFree((void*)ptExpectedValue);

    hipFree((void*)ptCurrentValue);

}
#endif

void MemWorker::Initialization(void)
{
    memdata.threadsPerBlock = get_threads_per_block();
    memdata.blocks = get_num_mem_blocks();
    memdata.num_passes = get_num_passes();
    memdata.global_pattern = 0;
    memdata.global_pattern_long = 0;
    memdata.action_name = action_name;
    memdata.gpu_idx = gpu_id;
    memdata.num_iterations = num_iterations;
}
 
void MemWorker::log_test_result(unsigned int test_idx, int test_result, uint64_t num_errors,
                                const std::string& reason, const std::string& time_taken)
{
    std::string prefix = "[" + action_name + "] " + MODULE_NAME + " ";
    std::string gpu_tag = "[GPU:: " + std::to_string(gpu_id) + "]";
    std::string test_name = "Test " + std::to_string(test_idx + 1);
    std::string result_str;

    // Logged for both ERROR and FAIL. A test can count miscompares and then
    // throw; the result line is FAIL, and this line still records the HIP error.
    if (!reason.empty()) {
        rvs::lp::Log(prefix + gpu_tag + " " + test_name + " : HIP error: " + reason, rvs::logerror);
    }

    if (test_result == rvs::ACTION_RESULT_ERROR) {
        result_str = "ERROR";
    } else if (test_result == rvs::ACTION_RESULT_FAIL) {
        result_str = "FAIL";
    } else {
        result_str = "PASS";
    }

    rvs::lp::Log(prefix + test_name + " : " + result_str + " " + gpu_tag +
                 " memory errors: " + std::to_string(num_errors), rvs::logresults);

    if (bjson) {
        std::string tname{rvs_memtests[test_idx].desc};
        tname = tname.substr(tname.find('[')+1, tname.find(']') - tname.find('[')-1);
        std::string passed = test_result == rvs::ACTION_RESULT_PASS ? "true" : "false";
        log_to_json(rvs::logresults, "Test", tname, "Time Taken", time_taken,
                    "errors", std::to_string(num_errors), "pass", passed);
    }
}

void MemWorker::log_summary(unsigned int tests_run, unsigned int tests_passed,
                            unsigned int tests_failed, unsigned int tests_errored)
{
    std::string result_str = (result == rvs::ACTION_RESULT_FAIL) ? "FAIL" :
                             (result == rvs::ACTION_RESULT_ERROR) ? "ERROR" : "PASS";

    // A passing summary must not contain "fail": log parsers match it case-insensitively.
    std::string msg = "[" + action_name + "] " + MODULE_NAME + " [GPU:: " + std::to_string(gpu_id) +
                      "] Memory tests : " + result_str + " (tests run: " + std::to_string(tests_run) +
                      ", passed: " + std::to_string(tests_passed);
    if (tests_failed) {
        msg += ", FAIL: " + std::to_string(tests_failed);
    }
    if (tests_errored) {
        msg += ", ERROR: " + std::to_string(tests_errored);
    }
    msg += ")";
    rvs::lp::Log(msg, rvs::logresults);
}

void MemWorker::run_tests(char* ptr, unsigned int tot_num_blocks)
{
    struct timeval  t0, t1;
    unsigned int i;
    uint64_t err;
    unsigned int tests_run = 0;
    unsigned int tests_passed = 0;
    unsigned int tests_failed = 0;
    unsigned int tests_errored = 0;
    std::string msg;
    rvs::action_result_t action_result;

    for (i = 0; i < DIM(rvs_memtests); i++){
          if (!rvs_memtests[i].enabled)
            continue;
          gettimeofday(&t0, NULL);
          err = 0;
          std::string reason;
          int test_result = rvs::ACTION_RESULT_PASS;
          reset_recorded_errors();
          try {
              (void)hipGetLastError();
              clear_error_count();
              rvs_memtests[i].func(ptr, tot_num_blocks, &err);
          } catch (const std::exception& e) {
              reason = e.what();
              (void)hipGetLastError();
          }
          // Helpers such as move_inv_test keep their count in a local and
          // return it only at the end. error_checking has already added each
          // miscompare here, so a throw does not drop them.
          err = recorded_errors();
          gettimeofday(&t1, NULL);

          tests_run++;
          if (err) {
              test_result = rvs::ACTION_RESULT_FAIL;
              tests_failed++;
          } else if (!reason.empty()) {
              test_result = rvs::ACTION_RESULT_ERROR;
              tests_errored++;
          } else {
              tests_passed++;
          }
          std::string tdiff_str = std::to_string(TDIFF(t1, t0));
          log_test_result(i, test_result, err, reason, tdiff_str);

          msg = "[" + action_name + "] " + MODULE_NAME + " " +
                   std::to_string(gpu_id) + " To run memtest time taken: " +tdiff_str + " seconds with " + std::to_string(i) + " passes ";
          rvs::lp::Log(msg, rvs::loginfo);
     }//for

     msg = "[" + action_name + "] " + MODULE_NAME + " " +
                   std::to_string(gpu_id) + " " + " Memory tests : " + std::to_string(tests_run) + " tests complete \n";
     rvs::lp::Log(msg, rvs::loginfo);

     if (tests_failed) {
         result = rvs::ACTION_RESULT_FAIL;
     } else if (tests_errored) {
         result = rvs::ACTION_RESULT_ERROR;
     }
     log_summary(tests_run, tests_passed, tests_failed, tests_errored);

      action_result.state = rvs::actionstate::ACTION_RUNNING;
      action_result.status = (result == rvs::ACTION_RESULT_PASS) ?
          rvs::actionstatus::ACTION_SUCCESS : rvs::actionstatus::ACTION_FAILED;
      action_result.output = msg.c_str();
      action.action_callback(&action_result);
}

void MemWorker::release_memory(char* ptr)
{
    if (useMappedMemory) {
        if (mappedHostPtr) {
            (void)hipHostFree(mappedHostPtr);
        }
        mappedHostPtr = nullptr;
    } else if (ptr) {
        (void)hipFree(ptr);
    }

    free_small_mem();
}


/**
 * @brief selects the GPU and allocates the memory under test
 * @param ptr set to the device memory to test
 * @param tot_num_blocks set to the number of BLOCKSIZE blocks in ptr
 *
 * Throws on any HIP failure or when there is not enough free memory.
 */
void MemWorker::setup_memory(char*& ptr, unsigned int& tot_num_blocks) {
    unsigned long   totmem;
    hipDeviceProp_t props;
    string          err_description;
    string          msg;
    size_t          free;
    size_t          total;
    int             deviceId;
    bool info_jsonlogs = false;  

    // log MEM stress test - start message
    msg = "[" + action_name + "] " + MODULE_NAME + " " +
            std::to_string(gpu_id) + " "  + " Starting the Memory stress test "; 
    rvs::lp::Log(msg, rvs::loginfo);

    deviceId  = get_gpu_device_index();

    HIP_CHECK(hipGetDeviceProperties(&props, deviceId));

    totmem = props.totalGlobalMem;

    msg = "[" + action_name + "] " + MODULE_NAME + " " +
            std::to_string(gpu_id) + " " + "Total Global Memory" + " " +
            std::to_string(totmem); 
    rvs::lp::Log(msg, rvs::logtrace);

    //need to leave a little headroom or later calls will fail
    tot_num_blocks = totmem/BLOCKSIZE - MEM_NUM_SAVE_BLOCKS;

    if (max_num_blocks != 0){
	       tot_num_blocks = MIN(max_num_blocks + MEM_NUM_SAVE_BLOCKS, tot_num_blocks);
    }

    HIP_CHECK(hipSetDevice(deviceId));

    (void)hipDeviceSynchronize();

    HIP_CHECK(hipMemGetInfo(&free, &total));

    msg = "[" + action_name + "] " + MODULE_NAME + " " +
            std::to_string(gpu_id) + " " + "Total Memory from hipMemGetInfo " + " " +
            std::to_string(total) + " " + " Free Memory from hipMemGetInfo " + " " + 
            std::to_string(free);
    rvs::lp::Log(msg, rvs::logtrace);
    if (bjson && info_jsonlogs){
	void *json_node = json_node_create(std::string(MODULE_NAME),
      		action_name.c_str(), rvs::loginfo);
	if (json_node){
		rvs::lp::AddString(json_node, "gpu_id", std::to_string(gpu_id));

    uint16_t gpu_index = 0;
    rvs::gpulist::gpu2gpuindex(gpu_id, &gpu_index);
    rvs::lp::AddString(json_node, "gpu_index", std::to_string(gpu_index));

		rvs::lp::AddString(json_node,"Total Memory", std::to_string(total));
		rvs::lp::AddString(json_node,"Free Memory", std::to_string(free));
		rvs::lp::LogRecordFlush(json_node, rvs::loginfo);
	}
    } 
    allocate_small_mem();

    unsigned long free_blocks = free/BLOCKSIZE;
    free_blocks = (free_blocks > MEM_NUM_SAVE_BLOCKS) ? free_blocks - MEM_NUM_SAVE_BLOCKS : 0;
    tot_num_blocks = MIN(tot_num_blocks, free_blocks);

    msg = "[" + action_name + "] " + MODULE_NAME + " " +
            std::to_string(gpu_id) + " " + "Total Num of blocks " + " " +
            std::to_string(tot_num_blocks); 

    rvs::lp::Log(msg, rvs::logtrace);

    if (tot_num_blocks <= MEM_NUM_SAVE_BLOCKS){
        throw std::runtime_error("not enough free memory to run the tests: " +
                                 std::to_string(tot_num_blocks) + " blocks of " +
                                 std::to_string(BLOCKSIZE) + " bytes available");
    }
    // The reserve is taken twice: once from the free memory above, and once
    // here. When free memory is the limit, 2 * MEM_NUM_SAVE_BLOCKS (32 MiB)
    // stays unused. This was always the case, so it is kept unchanged.
    tot_num_blocks -= MEM_NUM_SAVE_BLOCKS ; //magic number 16 MB

    msg = "[" + action_name + "] " + MODULE_NAME + " " +
                        std::to_string(gpu_id) + " " + "Use mapped memory  " + " " +
                        std::to_string(useMappedMemory) + " Block Size: " +  std::to_string(BLOCKSIZE); 

    rvs::lp::Log(msg, rvs::loginfo);

    // 64-bit: 4096 blocks (4 GiB) or more does not fit in 32 bits.
    size_t alloc_size = static_cast<size_t>(tot_num_blocks) * BLOCKSIZE;

    msg = "[" + action_name + "] " + MODULE_NAME + " " +
                        std::to_string(gpu_id) + " " + "Memory to be allocated: " + std::to_string(alloc_size); 

    rvs::lp::Log(msg, rvs::loginfo);

    if(useMappedMemory == true) {
        //create HIP mapped memory
        HIP_CHECK(hipHostMalloc((void**)&mappedHostPtr, alloc_size, hipHostMallocWriteCombined | hipHostMallocMapped));

        HIP_CHECK(hipHostGetDevicePointer((void**)&ptr, mappedHostPtr, 0));
    } else {
        HIP_CHECK(hipMalloc((void**)&ptr, alloc_size));
    }

    msg = "[" + action_name + "] " + MODULE_NAME + " " + std::to_string(gpu_id) + " " + "Starting running tests " + " " + 
                  "Total Num of blocks " + std::to_string(tot_num_blocks);

    rvs::lp::Log(msg, rvs::logtrace);
}

/**
 * @brief performs the memory tests on the given GPU
 *
 * Every enabled test runs even if an earlier one fails. A setup failure
 * marks every enabled test as ERROR for this GPU.
 */
void MemWorker::run() {
    char*           ptr = nullptr;
    unsigned int    tot_num_blocks = 0;

    result = rvs::ACTION_RESULT_PASS;
    mappedHostPtr = nullptr;
    Initialization();

    try {
        setup_memory(ptr, tot_num_blocks);
    } catch (const std::exception& e) {
        unsigned int tests_errored = 0;

        rvs::lp::Log("[" + action_name + "] " + MODULE_NAME + " [GPU:: " + std::to_string(gpu_id) +
                     "] memory test setup error: " + e.what(), rvs::logerror);
        for (unsigned int i = 0; i < DIM(rvs_memtests); i++) {
            if (!rvs_memtests[i].enabled)
                continue;
            log_test_result(i, rvs::ACTION_RESULT_ERROR, 0, "", "0");
            tests_errored++;
        }
        result = rvs::ACTION_RESULT_ERROR;
        log_summary(0, 0, 0, tests_errored);
        release_memory(ptr);
        return;
    }

    run_tests(ptr, tot_num_blocks);
    release_memory(ptr);
}


template <typename... KVPairs>
void MemWorker::log_to_json(int log_level, KVPairs...  key_values ) {
	std::vector<std::string> kvlist{key_values...};
    if  (kvlist.size() == 0 || kvlist.size() %2 != 0){
	    return;
    }
    void *json_node = json_node_create(std::string(MODULE_NAME),
        action_name.c_str(), log_level);
    if (json_node) {
      rvs::lp::AddString(json_node, "gpu_id", std::to_string(gpu_id));

      uint16_t gpu_index = 0;
      rvs::gpulist::gpu2gpuindex(gpu_id, &gpu_index);
      rvs::lp::AddString(json_node, "gpu_index", std::to_string(gpu_index));

      for (int i =0; i< kvlist.size()-1; i +=2){
          rvs::lp::AddString(json_node, kvlist[i], kvlist[i+1]);
      }
      rvs::lp::LogRecordFlush(json_node, log_level);
    }
}

