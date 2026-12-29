// AirSLAM mapping (visual or visual-inertial odometry) on a dataset folder, without ROS.
//
//   airslam_vo --config <odometry yaml> --camera <camera yaml> --dataroot <folder> --saving_dir <folder>
//              [--model_dir <folder>] [--max_frames <n>]
//
// dataroot holds cam0/, cam1/ and imu0/ in the ASL layout. Written to saving_dir: trajectory_v0.txt (keyframes),
// frame_trajectory.txt (all frames), stage_times.txt and AirSLAM_mapv0.bin.

#include <cstdlib>
#include <iostream>
#include <map>
#include <string>

#include "apps.h"
#include "read_configs.h"
#include "utils.h"

namespace {

void PrintUsage(){
  std::cout << "usage: airslam_vo --config <odometry yaml> --camera <camera yaml> --dataroot <folder> "
            << "--saving_dir <folder> [--model_dir <folder>] [--max_frames <n>]" << std::endl;
}

}  // namespace

int main(int argc, char** argv){
  std::map<std::string, std::string> options;
  options["model_dir"] = "";
  options["max_frames"] = "0";
  for(int i = 1; i < argc; i++){
    std::string name = argv[i];
    if(name == "-h" || name == "--help"){
      PrintUsage();
      return 0;
    }
    if(name.size() < 3 || name.substr(0, 2) != "--" || i + 1 >= argc){
      std::cout << "cannot read the argument " << name << std::endl;
      PrintUsage();
      return 1;
    }
    options[name.substr(2)] = argv[++i];
  }
  for(const char* required : {"config", "camera", "dataroot", "saving_dir"}){
    if(options.count(required) == 0){
      std::cout << "--" << required << " is missing" << std::endl;
      PrintUsage();
      return 1;
    }
  }
  for(const char* file : {"config", "camera"}){
    if(!FileExists(options[file])){
      std::cout << "--" << file << ": " << options[file] << " doesn't exist" << std::endl;
      return 1;
    }
  }

  VisualOdometryConfigs configs(options["config"], options["model_dir"]);
  configs.camera_config_path = options["camera"];
  configs.dataroot = options["dataroot"];
  configs.saving_dir = options["saving_dir"];
  configs.max_frames = std::atoi(options["max_frames"].c_str());

  // no publisher: nothing is shown, the results are the files in saving_dir
  return RunVisualOdometryApp(configs, nullptr, []{ return true; });
}
