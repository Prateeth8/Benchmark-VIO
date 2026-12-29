#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>
#include <math.h>

#include "dataset.h"
#include "utils.h"
#include "imu.h"

namespace {

std::string Trim(const std::string& text){
  const std::string blanks(" \t\f\v\n\r\"");
  const size_t first = text.find_first_not_of(blanks);
  if(first == std::string::npos) return "";
  const size_t last = text.find_last_not_of(blanks);
  return text.substr(first, last - first + 1);
}

// Time stamp in nanoseconds. Digits only: nanoseconds (of any length, e.g. the device time of Aria glasses, which
// starts near zero); with a decimal point: seconds. false: not a time stamp (a header line).
bool ParseNanoseconds(const std::string& text_in, long long& nanoseconds){
  const std::string text = Trim(text_in);
  if(text.empty() || text.size() > 30) return false;
  bool digits = true;
  for(char c : text){
    if(c < '0' || c > '9') digits = false;
  }
  if(digits){
    // the largest value of long long has 19 digits
    if(text.size() > 19 || (text.size() == 19 && text > "9223372036854775807")) return false;
    nanoseconds = std::stoll(text);
    return true;
  }
  char* end = nullptr;
  const double seconds = std::strtod(text.c_str(), &end);
  if(end == text.c_str() || *end != '\0' || !std::isfinite(seconds)) return false;
  nanoseconds = std::llround(seconds * 1e9);
  return true;
}

double NanosecondsToSeconds(long long nanoseconds){
  return static_cast<double>(nanoseconds / 1000000000LL) + static_cast<double>(nanoseconds % 1000000000LL) * 1e-9;
}

std::vector<std::string> SplitCsvLine(const std::string& line){
  std::vector<std::string> fields;
  std::stringstream stream(line);
  std::string field;
  while(std::getline(stream, field, ',')){
    fields.push_back(Trim(field));
  }
  return fields;
}

// cam*/data.csv with the rows "time stamp [ns], file name": time stamp -> image path
void ReadImageCsv(const std::string& csv_path, const std::string& image_dir, std::map<long long, std::string>& images){
  std::ifstream file(csv_path);
  std::string line;
  while(std::getline(file, line)){
    const std::vector<std::string> fields = SplitCsvLine(line);
    long long time;
    if(fields.empty() || !ParseNanoseconds(fields[0], time)) continue;
    const std::string name = (fields.size() > 1 && !fields[1].empty()) ? fields[1] : (fields[0] + ".png");
    images[time] = ConcatenateFolderAndFileName(image_dir, name);
  }
}

// imu0/data.csv with the rows "time stamp [ns], gyroscope xyz [rad/s], accelerometer xyz [m/s^2]"
void ReadImuCsv(const std::string& csv_path, ImuDataList& all_imu_data){
  std::ifstream file(csv_path);
  std::string line;
  all_imu_data.clear();
  while(std::getline(file, line)){
    const std::vector<std::string> fields = SplitCsvLine(line);
    long long time;
    if(fields.size() < 7 || !ParseNanoseconds(fields[0], time)) continue;
    ImuData data;
    data.timestamp = NanosecondsToSeconds(time);
    data.gyr << atof(fields[1].c_str()), atof(fields[2].c_str()), atof(fields[3].c_str());
    data.acc << atof(fields[4].c_str()), atof(fields[5].c_str()), atof(fields[6].c_str());
    // in order of time, without repeated time stamps
    if(!all_imu_data.empty() && data.timestamp <= all_imu_data.back().timestamp) continue;
    all_imu_data.push_back(data);
  }
}

}  // namespace

Dataset::Dataset(const std::string& dataroot, const bool use_imu): _use_imu(use_imu){
  if(!PathExists(dataroot)){
    std::cout << "dataroot : " << dataroot << " doesn't exist" << std::endl;
    exit(0);
  }
  std::string imu_file = ConcatenateFolderAndFileName(dataroot, "imu0/data.csv");
  if(use_imu && !FileExists(imu_file)){
    std::cout << "use_imu is set to true, however the imu file : " << imu_file << " doesn't exist" << std::endl;
    exit(0);
  }

  std::string left_image_dir = ConcatenateFolderAndFileName(dataroot, "cam0/data");
  std::string right_image_dir = ConcatenateFolderAndFileName(dataroot, "cam1/data");

  // the stereo images in order of time: time [s], left path, right path
  std::vector<double> image_times;
  std::vector<std::string> left_paths, right_paths;
  ImuDataList all_imu_data;

  const std::string left_csv = ConcatenateFolderAndFileName(dataroot, "cam0/data.csv");
  const std::string right_csv = ConcatenateFolderAndFileName(dataroot, "cam1/data.csv");
  if(FileExists(left_csv) && FileExists(right_csv)){
    // ASL folders with image lists: the images are paired by their time stamps and the file names are taken from
    // the lists, they do not have to be the time stamps
    std::map<long long, std::string> left_images, right_images;
    ReadImageCsv(left_csv, left_image_dir, left_images);
    ReadImageCsv(right_csv, right_image_dir, right_images);
    for(const auto& kv : left_images){
      const auto right = right_images.find(kv.first);
      if(right == right_images.end()) continue;
      image_times.push_back(NanosecondsToSeconds(kv.first));
      left_paths.push_back(kv.second);
      right_paths.push_back(right->second);
    }
    std::cout << "Dataset: " << image_times.size() << " stereo images with equal time stamps in cam0/data.csv ("
              << left_images.size() << " rows) and cam1/data.csv (" << right_images.size() << " rows)" << std::endl;
    if(use_imu){
      ReadImuCsv(imu_file, all_imu_data);
      std::cout << "Dataset: " << all_imu_data.size() << " IMU measurements" << std::endl;
    }
  }else{
    std::vector<std::string> image_names;
    GetFileNames(left_image_dir, image_names);
    std::sort(image_names.begin(), image_names.end()); 
    for(size_t i = 0; i < image_names.size(); ++i){
      image_times.push_back(ImageNameToTime(image_names[i]));
      left_paths.push_back(ConcatenateFolderAndFileName(left_image_dir, image_names[i]));
      right_paths.push_back(ConcatenateFolderAndFileName(right_image_dir, image_names[i]));
    }
    if(use_imu && !image_names.empty()){
      ReadImuData(imu_file, all_imu_data);
    }
  }
  if(image_times.size() < 1) return;
  if(use_imu && all_imu_data.size() < 2){
    std::cout << "use_imu is set to true, however there are no measurements in " << imu_file << std::endl;
    exit(0);
  }
  size_t num_imu_data = all_imu_data.size();

  for(size_t i = 0; i < image_times.size(); ++i){
    double image_time = image_times[i];
    if(num_imu_data > 0){
      // discard images without imu data 
      if(image_time < all_imu_data[0].timestamp) continue;
      if(image_time > all_imu_data[num_imu_data-1].timestamp) break;
    }

    _left_images.emplace_back(left_paths[i]);
    _right_images.emplace_back(right_paths[i]);
    _timestamps.emplace_back(image_time);  
  }

  if(num_imu_data > 0){
    size_t imu_idx = 0;
    double last_image_time = -1;
    for(double image_time : _timestamps){
      ImuDataList mini_batch_imu_data;
      for(; imu_idx < all_imu_data.size()-1; imu_idx++){
        if(all_imu_data[imu_idx+1].timestamp < last_image_time) continue;
        mini_batch_imu_data.emplace_back(all_imu_data[imu_idx]);
        if(all_imu_data[imu_idx].timestamp > image_time) break;
      }
      imu_idx--;
      
      last_image_time = image_time;
      _imu_data.emplace_back(mini_batch_imu_data);
    }
  }
}

void Dataset::ReadImuData(const std::string& imu_file_path, ImuDataList& all_imu_data){
  if(!FileExists(imu_file_path)){
    std::cout << "imu file : " << imu_file_path << " doesn't exist" << std::endl;
    exit(0);
  }

  std::vector<std::vector<std::string> > lines;
  ReadTxt(imu_file_path, lines, ",");
  all_imu_data.resize((lines.size()-1));
  for(size_t i = 1; i < lines.size(); ++i){
    all_imu_data[i-1].timestamp = StringTimeToDouble(lines[i][0]);
    all_imu_data[i-1].gyr << atof(lines[i][1].c_str()), atof(lines[i][2].c_str()), atof(lines[i][3].c_str()); 
    all_imu_data[i-1].acc << atof(lines[i][4].c_str()), atof(lines[i][5].c_str()), atof(lines[i][6].c_str()); 
  }
}

size_t Dataset::GetDatasetLength(){
  return _left_images.size();
}

bool Dataset::GetData(size_t idx, cv::Mat& left_image, cv::Mat& right_image, ImuDataList& batch_imu_data, double& timestamp){
  batch_imu_data.clear();
  if(idx >= _left_images.size()) return false;
  if(!FileExists(_left_images[idx]) || !FileExists(_right_images[idx])) return false;
  left_image = cv::imread(_left_images[idx], 0);
  right_image = cv::imread(_right_images[idx], 0);
  timestamp = _timestamps[idx];
  if(_imu_data.size() > idx){
    std::copy(_imu_data[idx].begin(), _imu_data[idx].end(), std::back_inserter(batch_imu_data));
  }
  return true;
}