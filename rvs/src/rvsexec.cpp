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

#include "include/rvsexec.h"

#include <algorithm>
#include <iostream>
#include <memory>
#include <string>
#include <fstream>
#include "yaml-cpp/yaml.h"

#include "include/rvsif0.h"
#include "include/rvsif1.h"
#include "include/rvsaction.h"
#include "include/rvsmodule.h"
#include "include/rvsliblogger.h"
#include "include/rvsoptions.h"
#include "include/rvstrace.h"
#include "include/gpu_util.h"
#include "include/rvs_util.h"

#define MODULE_NAME_CAPS "CLI"

using std::string;
using std::cout;
using std::endl;

//! Default constructor
rvs::exec::exec():app_callback(nullptr), user_param(0), num_times(1) {
}

//! Default destructor
rvs::exec::~exec() {
}


/**
 * @brief Main executor method.
 *
 * @return 0 if successful, non-zero otherwise
 *
 */
int rvs::exec::run() {
  int     sts = 0;
  string  val;
  string  path;

  options::has_option("pwd", &path);

  // check -h options
  if (rvs::options::has_option("-h", &val)) {
    do_help();
    return 0;
  }

  // check -v options
  logger::log_level(rvs::logerror);
  if (rvs::options::has_option("-ver", &val)) {
    do_version();
    return 0;
  }

  // check -d options
  if (rvs::options::has_option("-d", &val)) {
    int level;
    try {
      level = std::stoi(val);
    }
    catch(...) {
      char buff[1024];
      snprintf(buff, sizeof(buff),
                "logging level not integer: %s", val.c_str());
      rvs::logger::Err(buff, MODULE_NAME_CAPS);
      return -1;
    }
    if (level < 0 || level > 5) {
      char buff[1024];
      snprintf(buff, sizeof(buff),
                "logging level not in range [0..5]: %s", val.c_str());
      rvs::logger::Err(buff, MODULE_NAME_CAPS);
      return -1;
    }
    logger::log_level(level);
  }

  // if verbose is set, set logging level to the max value (i.e. 5)
  if (rvs::options::has_option("-v")) {
    logger::log_level(5);
  }

  // check -a option
  if (rvs::options::has_option("-a", &val)) {
    logger::append(true);
  }

  // check -l option
  std::string s_log_file;
  if (rvs::options::has_option("-l", &s_log_file)) {
    logger::set_log_file(s_log_file);
  }

  // check -j option
  std::string s_json_log_file;
  if (rvs::options::has_option("-j", &s_json_log_file)) {
    logger::to_json(true);
    logger::set_json_log_file(s_json_log_file);
  }

  string config_file;
  std::vector<std::string> config_files;

  if (rvs::options::has_option("-r") + rvs::options::has_option("-m") +
      rvs::options::has_option("-c") > 1) {
    rvs::logger::Err("Options -r, -m and -c cannot be combined !", MODULE_NAME_CAPS);
    return -1;
  }

  // check -r option
  if (rvs::options::has_option("-r", &val)) {

    std::string plaftorm_name = get_gpu_name();

    if(val != "1" && val != "2" && val != "3" && val != "4" && val != "5") {
      rvs::logger::Err("Test level must be between 1 and 5 !", MODULE_NAME_CAPS);
      return -1;
    }

    if(plaftorm_name.empty()) {
      rvs::logger::Err("No test levels support for the detected GPU or no GPU detected !", MODULE_NAME_CAPS);
      return -1;
    }

    config_file = "../share/rocm-validation-suite/conf/" + plaftorm_name + "/levels/rvs_level_" + val + ".conf";

    // Check if pConfig file exist if not use old path for backward compatibility
    std::ifstream file(path + config_file);
    if (!file.good()) {
      config_file = "conf/" + plaftorm_name + "/levels/rvs_level_" + val + ".conf";
    }
    file.close();
    config_file = path + config_file;

    // Check if pConfig file exists
    file.open(config_file);
    if (!file.good()) {
      char buff[1024];
      snprintf(buff, sizeof(buff),
          "%s file is missing.", config_file.c_str());
      rvs::logger::Err(buff, MODULE_NAME_CAPS);
      return -1;
    } else {
      file.close();
    }
    config_files.push_back(config_file);
  }

  // check -m option
  string modules;
  if (rvs::options::has_option("-m", &modules)) {

    std::map<std::string, std::string> module_config_map = {
      {"babel", "babel.conf"},
      {"gpup", "gpup_single.conf"},
      {"gst", "gst_single.conf"},
      {"iet", "iet_stress.conf"},
      {"mem", "mem.conf"},
      {"pebb", "pebb_single.conf"},
      {"peqt", "peqt_single.conf"},
      {"pbqt", "pbqt_single.conf"},
      {"rcqt", "rcqt_single.conf"},
      {"tst", "tst_single.conf"},
      {"pulse", "pulse_single.conf"}
    };

    std::replace(modules.begin(), modules.end(), ',', ' ');
    std::vector<std::string> module_list = str_split(modules, " ");
    if (module_list.empty()) {
      rvs::logger::Err("No module name given with -m option !", MODULE_NAME_CAPS);
      return -1;
    }

    for (const auto& module : module_list) {
      if (module_config_map.find(module) == module_config_map.end()) {
        char buff[1024];
        snprintf(buff, sizeof(buff),
            "Invalid module name: %s", module.c_str());
        rvs::logger::Err(buff, MODULE_NAME_CAPS);
        return -1;
      }
    }

    /* -m is documented for MI-series GPUs, but the default module conf. below
     * is platform-independent. Instead of hard-erroring when the GPU has no
     * platform-specific directory (e.g. gfx1151 APU, #1263), fall back to the
     * generic conf/ path. Only error if no GPU is detected at all. */
    std::string platform_name = get_gpu_name();
    if (platform_name.empty()) {
      std::vector<uint16_t> detected_ids;
      gpu_get_all_gpu_id(&detected_ids);
      if (detected_ids.empty()) {
        rvs::logger::Err("No GPU detected !", MODULE_NAME_CAPS);
        return -1;
      }
      rvs::logger::log("No platform-specific configuration for the detected GPU; falling back to the default module configuration !", rvs::loginfo);
    }

    for (const auto& module : module_list) {

      std::vector<std::string> confs = {module_config_map[module]};
      if (module == "iet") {
        confs.push_back("iet_single.conf");
      }

      bool found = false;
      for (const auto& conf : confs) {

        /* Plaform specific module conf. from RVS installation path */
        config_file = "../share/rocm-validation-suite/conf/" + platform_name + "/" + conf;

        std::ifstream file(path + config_file);
        if (!file.good()) {
          /* Plaform specific module conf. from RVS local build path */
          config_file = "conf/" + platform_name + "/" + conf;
        }
        file.close();
        config_file = path + config_file;

        file.open(config_file);
        if (file.good()) {
          file.close();
          found = true;
          break;
        }
        else {
          /* Try default module conf. */
          config_file = path + "conf/" + conf;
          file.open(config_file);
          if (file.good()) {
            file.close();
            found = true;
            break;
          }
        }
        file.close();
      }

      if (!found) {
        char buff[1024];
        snprintf(buff, sizeof(buff),
            "%s file is missing.", config_file.c_str());
        rvs::logger::Err(buff, MODULE_NAME_CAPS);
        return -1;
      }
      config_files.push_back(config_file);
    }
  }

  if (!rvs::options::has_option("-r", &val) && !rvs::options::has_option("-m")) {

    // check -c option
    if (rvs::options::has_option("-c", &val)) {

      /* Trim instead of splitting on spaces, as a path may contain spaces */
      for (const auto& conf : str_split(val, ",")) {
        size_t first = conf.find_first_not_of(" \t");
        if (first != std::string::npos) {
          size_t last = conf.find_last_not_of(" \t");
          config_files.push_back(conf.substr(first, last - first + 1));
        }
      }
      if (config_files.empty()) {
        rvs::logger::Err("No configuration file given with -c option !", MODULE_NAME_CAPS);
        return -1;
      }

    } else {
      config_file = "../share/rocm-validation-suite/conf/rvs.conf";
      // Check if pConfig file exist if not use old path for backward compatibility
      std::ifstream file(path + config_file);
      if (!file.good()) {
        config_file = "conf/rvs.conf";
      }
      file.close();
      config_files.push_back(path + config_file);
    }

    // Check if pConfig files exist
    for (const auto& conf : config_files) {
      std::ifstream file(conf);
      if (!file.good()) {
        char buff[1024];
        snprintf(buff, sizeof(buff),
            "%s file is missing.", conf.c_str());
        rvs::logger::Err(buff, MODULE_NAME_CAPS);
        return -1;
      }
    }
  }

  // check -n options
  if (rvs::options::has_option("-n", &val)) {
    try {
      num_times = std::stoi(val);
    }
    catch(...) {
      char buff[1024];
      snprintf(buff, sizeof(buff),
          "number of times test repeat value not an integer: %s", val.c_str());
      rvs::logger::Err(buff, MODULE_NAME_CAPS);
      return -1;
    }
  }

  // check -t option
  if (rvs::options::has_option("-t", &val)) {
    try {
      int64_t dur = std::stoll(val);
      if (dur <= 0) {
        rvs::logger::Err("duration must be greater than 0", MODULE_NAME_CAPS);
        return -1;
      }
    }
    catch(...) {
      char buff[1024];
      snprintf(buff, sizeof(buff),
          "duration value not a valid integer: %s", val.c_str());
      rvs::logger::Err(buff, MODULE_NAME_CAPS);
      return -1;
    }
  }

  // construct modules configuration file relative path
  val = path + "../share/rocm-validation-suite/conf/.rvsmodules.config";
  // Check if config file exists if not check the old file location for backward compatibility
  std::ifstream conf_file(val);
  if (!conf_file.good()) {
    val = path + ".rvsmodules.config";
  }
  conf_file.close();

  if (rvs::module::initialize(val.c_str())) {
    return -1;
  }

  if (rvs::options::has_option("--listTests", &val)) {
        cout << endl << "ROCm Validation Suite (version " <<
        RVS_VERSION_STRING << ")" << endl << endl;
        cout << "Modules available:" << endl;
    rvs::module::do_list_modules();
    return 0;
  }

  if (rvs::options::has_option("-q")) {
    rvs::logger::quiet();
  }

  if (logger::init_log_file()) {
    char buff[1024];
    snprintf(buff, sizeof(buff),
              "could not access log file: %s", s_log_file.c_str());
    rvs::logger::Err(buff, MODULE_NAME_CAPS);
    return -1;
  }

  if (rvs::options::has_option("-g")) {
    int sts = do_gpu_list();
    rvs::module::terminate();
    logger::terminate();
    return sts;
  }

  DTRACE_
  try {
    std::vector<YAML::Node> configs;
    for (const auto& conf : config_files) {
      config_file = conf;
      configs.push_back(YAML::LoadFile(conf));
    }
    config_file = config_files[0];
    for (size_t i = 1; i < config_files.size(); i++) {
      config_file += "," + config_files[i];
    }
    sts = do_yaml(configs, config_files);
  } catch(std::exception& e) {
    sts = -999;
    char buff[1024];
    snprintf(buff, sizeof(buff),
             "error processing configuration file: %s", config_file.c_str());
    rvs::logger::Err(buff, MODULE_NAME_CAPS);
    snprintf(buff, sizeof(buff),
             "exception: %s", e.what());
    rvs::logger::Err(buff, MODULE_NAME_CAPS);
  }

  rvs::module::terminate();
  logger::terminate();

  DTRACE_
  if (sts) {
    DTRACE_
    return sts;
  }

  // if stop was requested
  if (rvs::logger::Stopping()) {
    DTRACE_
    return -1;
  }

  // exit code from the action results (see Exit Status in docs/cli.md)
  switch (overall_action_result(action_details)) {
    case ACTION_RESULT_FAIL:
      return 1;
    case ACTION_RESULT_ERROR:
      return 2;
    case ACTION_RESULT_SKIPPED:
      return 3;
    default:
      break;
  }

  DTRACE_
  return 0;
}

/**
 * @brief Set application callback function
 * @param callback Application callback function pointer
 * @param user_param User parameter for application callback
 * @return 0 if successful, non-zero otherwise
 *
 */
int rvs::exec::set_callback(void (*callback)(const rvs_results_t * results, int user_param), int user_param) {

  if (nullptr == callback) {
    DTRACE_
    return -1;
  }

  this->app_callback = callback;
  this->user_param = user_param;
  return 0;
}

/**
 * @brief Main executor method.
 *
 * @return 0 if successful, non-zero otherwise
 *
 */
int rvs::exec::run(std::map<std::string, std::string>& opt) {

  int     sts = 0;
  string  path;
  string  module;
  string config;
  yaml_data_type_t data_type = yaml_data_type_t::YAML_FILE;
  options::has_option("pwd", &path);
  logger::log_level(rvs::logerror);

  if (rvs::options::has_option(opt, "conf", &config)) {
    data_type = yaml_data_type_t::YAML_FILE;
  }
  else if (rvs::options::has_option(opt, "module", &module)) {

#define RVS_SESSION_MODULE_MAX 9
    std::map <std::string, int> module_map = {
      {"babel", 0},
      {"gpup", 1},
      {"gst", 2},
      {"iet", 3},
      {"mem", 4},
      {"pebb", 5},
      {"peqt", 6},
      {"pbqt", 7},
      {"rcqt", 8}};

    string module_config_file[RVS_SESSION_MODULE_MAX] =
    {
      "babel.conf",
      "gpup_single.conf",
      "gst_single.conf",
      "iet_single.conf",
      "mem.conf",
      "pebb_single.conf",
      "peqt_single.conf",
      "pbqt_single.conf",
      "rcqt_single.conf"
    };

    auto itr = module_map.find(module);
    if (itr == module_map.end()) {
      return -1;
    }
    int module_index = itr->second;

    if (RVS_SESSION_MODULE_MAX <= module_index) {
      return -1;
    }

    config = "../share/rocm-validation-suite/conf/" + module_config_file[module_index];
    // Check if pConfig file exist if not use old path for backward compatibility
    std::ifstream file(path + config);
    if (!file.good()) {
      config = "conf/" + module_config_file[module_index];
      std::ifstream file(path + config);
      if (!file.good()) {
        // RVS data dir: from rvs binary path or build-time RVS_DATA_ROOT
        path = rvs_get_rvs_data_root_string();
        config = "/conf/" + module_config_file[module_index];
      }
      file.close();
    }
    else {
      file.close();
    }
    config = path + config;
    data_type = yaml_data_type_t::YAML_FILE;
  }
  else if (rvs::options::has_option(opt, "yaml", &config)) {
    data_type = yaml_data_type_t::YAML_STRING;
  }

  if(yaml_data_type_t::YAML_FILE == data_type) {
    // Check if pConfig file exists
    std::ifstream file(config);
    if (!file.good()) {
      char buff[1024];
      snprintf(buff, sizeof(buff),
          "%s file is missing.", config.c_str());
      rvs::logger::Err(buff, MODULE_NAME_CAPS);
      return -1;
    } else {
      file.close();
    }
  }

  // construct modules configuration file relative path
  string val = path + "../share/rocm-validation-suite/conf/.rvsmodules.config";
  // Check if config file exists if not check the old file location for backward compatibility
  std::ifstream conf_file(val);
  if (!conf_file.good()) {
    val = path + ".rvsmodules.config";
    std::ifstream conf_file(val);
    if (!conf_file.good()) {
      path = rvs_get_rvs_data_root_string();
      val = path + "/conf/.rvsmodules.config";
    }
  }
  conf_file.close();

  if (rvs::module::initialize(val.c_str())) {
    return 1;
  }

  DTRACE_
    try {
      sts = do_yaml(data_type, config);
    } catch(std::exception& e) {
      sts = -999;
      char buff[1024];
      snprintf(buff, sizeof(buff),
          "error processing configuration file: %s", config.c_str());
      rvs::logger::Err(buff, MODULE_NAME_CAPS);
      snprintf(buff, sizeof(buff),
          "exception: %s", e.what());
      rvs::logger::Err(buff, MODULE_NAME_CAPS);
    }

  rvs::module::terminate();
  logger::terminate();

  DTRACE_
    if (sts) {
      DTRACE_
        return sts;
    }

  // if stop was requested
  if (rvs::logger::Stopping()) {
    DTRACE_
      return -1;
  }

  DTRACE_
    return 0;
}

//! Reports version string
void rvs::exec::do_version() {
  cout << RVS_VERSION_STRING << '\n';
}

//! Prints help
void rvs::exec::do_help() {

  cout << "\nUsage: rvs [option]... [file]...\n";
  cout << "\nOptions:\n\n";

  cout << "-a --appendLog     When generating a debug logfile, do not overwrite the content\n";
  cout << "                   of the current log. Use in conjuction with -d and -l options.\n\n";

  cout << "-c --config        Specify the test configuration file to use. Accepts a comma separated\n";
  cout << "                   list of files, which run one after another in the given order.\n";
  cout << "                   Cannot be combined with -r or -m.\n\n";

  cout << "-r --run           Specify the test level to run. Valid range is 1 to 5,\n";
  cout << "                   with 5 indicating the highest stress test level.\n";
  cout << "                   Cannot be combined with -m or -c.\n\n";

  cout << "-d --debugLevel    Specify the debug level for the output log. The range is 0-5 with\n";
  cout << "                   5 being the highest verbose level.\n\n";

  cout << "-g --listGpus      List all the GPUs available in the machine, that RVS supports and\n";
  cout << "                   has visibility.\n\n";

  cout << "-i --indexes       Comma separated list of GPU ids/indexes to run test on. This overrides\n";
  cout << "                   the device/device_index values specified for every actions in the\n";
  cout << "                   configuration file, including the ‘all’ value.\n\n";

  cout << "-j --json          Generate output file in JSON format.\n";
  cout << "                   if a path follows this argument, that will be used as json log file\n";
  cout << "                   else a file created in /var/tmp/ with timestamp in name.\n\n";

  cout << "-s --selectActions Comma separated list of action names or 0-based action index numbers\n";
  cout << "                   to run from the configuration file. Only the matching actions will\n";
  cout << "                   be executed. All other actions are skipped.\n\n";

  cout << "-l --debugLogFile  Generate log file with output and debug information.\n\n";

  cout << "-m --module        Specify a module name to run the corresponding platform-specific\n";
  cout << "                   (MI-series GPUs) module configuration file. Accepts a comma separated\n";
  cout << "                   list of modules, which run one after another in the given order.\n";
  cout << "                   Valid modules: babel, gpup, gst, iet, mem, pebb, peqt, pbqt, rcqt, tst.\n";
  cout << "                   Cannot be combined with -r or -c.\n\n";

  cout << "-t --duration      Specify the test duration (in seconds) for each action.\n";
  cout << "                   Overrides the duration value in all actions of the configuration file.\n\n";

  cout << "   --listTests     List the test modules present in RVS.\n\n";

  cout << "-v --verbose       Enable detailed logging. Equivalent to specifying -d 5 option.\n\n";

  cout << "-p --parallel      Enables or Disables parallel execution across multiple GPUs.\n";
  cout << "                   Use this option in conjunction with -c option.\n";
  cout << "                   Accepted Values:\n";
  cout << "                   true – Enables parallel execution.\n";
  cout << "                   false – Disables parallel execution.\n";
  cout << "                   If no value is provided for the option, it defaults to true.\n\n";

  cout << "-n --numTimes      Number of times the test repeatedly executes. Use in conjunction\n";
  cout << "                   with -c option.\n\n";

  cout << "   --quiet         No console output given. See logs and return code for errors.\n\n";

  cout << "   --version       Display version information and exit.\n\n";

  cout << "-h --help          Display usage information and exit.\n\n";
}

//! Reports list of AMD GPUs present in the system
int rvs::exec::do_gpu_list() {
  cout << "\nROCm Validation Suite (version " << RVS_VERSION_STRING << ")\n\n";

  rvs::gpulist::Initialize();
  return display_gpu_info(get_gpu_info());
}

void rvs::exec::action_callback(const action_result_t * result, void * user_param) {

  if((nullptr == result)||(nullptr == user_param)) {
    return;
  }

  static_cast<rvs::exec *>(user_param)->callback(result);

}

void rvs::exec::callback(const action_result_t * result) {

  rvs_results_t rvs_result;

  rvs_result.status = RVS_STATUS_FAILED;

  switch (result->status) {
    case rvs::actionstatus::ACTION_SUCCESS:
      {
        rvs_result.status = RVS_STATUS_SUCCESS;
      }
      break;
    case rvs::actionstatus::ACTION_FAILED:
      {
        rvs_result.status = RVS_STATUS_FAILED;
      }
      break;
    default:
      return;
  }

  rvs_result.state = RVS_SESSION_STATE_INPROGRESS;
  rvs_result.output_log = result->output.c_str();

  if(nullptr != app_callback) {
    (*app_callback)(&rvs_result, user_param);
  }
}

void rvs::exec::callback(const rvs_results_t * result) {

  if(nullptr != app_callback) {
    (*app_callback)(result, user_param);
  }
}

