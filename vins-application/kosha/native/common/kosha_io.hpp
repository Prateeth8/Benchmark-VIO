// Input and output of the native runners (kosha_<system>), header only, C++14,
// standard library only.
//
// A prepared input folder (scripts/prepare_sequence.py) holds
//   images.csv   #timestamp_ns,cam0,cam1     absolute image paths (cam1 may be absent)
//   imu.csv      #timestamp_ns,wx,wy,wz,ax,ay,az     [rad/s], [m/s^2]
//   calib.txt    key value...                see read_calib()
// A track folder (scripts/make_tracks.py) holds
//   <timestamp_ns>.bin   records {int32 id, int32 cam, float32 x, float32 y}
//   frames.csv           per image: counts and the relative camera motion
// A runner writes
//   estimate.txt   timestamp_ns tx ty tz qx qy qz qw   (one pose per line)
//   stats.txt      key value
//
// See kosha/docs/adapter_contract.md.
#pragma once

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace kosha {

// ---------------------------------------------------------------- helpers --

inline std::vector<std::string> split(const std::string &line, char sep) {
  std::vector<std::string> out;
  std::string item;
  std::stringstream ss(line);
  while (std::getline(ss, item, sep)) {
    // trim spaces and a trailing carriage return
    size_t a = item.find_first_not_of(" \t\r\n");
    size_t b = item.find_last_not_of(" \t\r\n");
    out.push_back(a == std::string::npos ? std::string() : item.substr(a, b - a + 1));
  }
  if (!line.empty() && line.back() == sep) out.push_back(std::string());
  return out;
}

inline bool is_integer(const std::string &s) {
  if (s.empty()) return false;
  for (char c : s)
    if (c < '0' || c > '9') return false;
  return true;
}

inline std::string join_path(const std::string &dir, const std::string &name) {
  if (dir.empty()) return name;
  return dir.back() == '/' ? dir + name : dir + "/" + name;
}

// ------------------------------------------------------------------ input --

struct ImageRow {
  int64_t t_ns = 0;
  std::vector<std::string> paths;  // [cam0] or [cam0, cam1]
};

struct ImuRow {
  int64_t t_ns = 0;
  double gyro[3] = {0, 0, 0};   // rad/s
  double accel[3] = {0, 0, 0};  // m/s^2
};

struct CameraCalib {
  double fx = 0, fy = 0, cx = 0, cy = 0;  // pinhole, no distortion
  int width = 0, height = 0;
  // Row-major 4x4. Maps a point in the camera frame into the IMU frame:
  // p_imu = R p_cam + t. (Kalibr's T_cam_imu / "T_imu_cam" in VINS yaml files
  // may be the inverse: check the convention of the estimator.)
  double T_imu_cam[16] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
};

struct Calib {
  std::vector<CameraCalib> cams;
  // continuous-time densities: accelerometer [m/s^2/sqrt(Hz)], gyroscope
  // [rad/s/sqrt(Hz)], accelerometer bias walk [m/s^3/sqrt(Hz)], gyroscope
  // bias walk [rad/s^2/sqrt(Hz)]
  double acc_noise = 0, gyr_noise = 0, acc_walk = 0, gyr_walk = 0;
  double imu_rate = 0;           // Hz
  double gravity = 9.81;         // m/s^2
  double cam_time_offset_s = 0;  // t_imu = t_cam + offset
  double image_rate = 0;         // Hz
};

inline std::vector<ImageRow> read_images(const std::string &input_dir) {
  const std::string path = join_path(input_dir, "images.csv");
  std::ifstream f(path);
  if (!f) throw std::runtime_error("cannot open " + path);
  std::vector<ImageRow> rows;
  std::string line;
  while (std::getline(f, line)) {
    if (line.empty() || line[0] == '#') continue;
    std::vector<std::string> tok = split(line, ',');
    if (tok.size() < 2 || !is_integer(tok[0])) continue;
    ImageRow row;
    row.t_ns = std::strtoll(tok[0].c_str(), nullptr, 10);
    for (size_t i = 1; i < tok.size(); ++i)
      if (!tok[i].empty()) row.paths.push_back(tok[i]);
    rows.push_back(row);
  }
  if (rows.empty()) throw std::runtime_error("no images listed in " + path);
  return rows;
}

inline std::vector<ImuRow> read_imu(const std::string &input_dir) {
  const std::string path = join_path(input_dir, "imu.csv");
  std::ifstream f(path);
  if (!f) throw std::runtime_error("cannot open " + path);
  std::vector<ImuRow> rows;
  std::string line;
  while (std::getline(f, line)) {
    if (line.empty() || line[0] == '#') continue;
    std::vector<std::string> tok = split(line, ',');
    if (tok.size() < 7 || !is_integer(tok[0])) continue;
    ImuRow row;
    row.t_ns = std::strtoll(tok[0].c_str(), nullptr, 10);
    for (int i = 0; i < 3; ++i) row.gyro[i] = std::strtod(tok[1 + i].c_str(), nullptr);
    for (int i = 0; i < 3; ++i) row.accel[i] = std::strtod(tok[4 + i].c_str(), nullptr);
    rows.push_back(row);
  }
  return rows;
}

inline Calib read_calib(const std::string &input_dir) {
  const std::string path = join_path(input_dir, "calib.txt");
  std::ifstream f(path);
  if (!f) throw std::runtime_error("cannot open " + path);
  std::map<std::string, std::vector<double>> kv;
  std::string line;
  while (std::getline(f, line)) {
    if (line.empty() || line[0] == '#') continue;
    std::stringstream ss(line);
    std::string key;
    ss >> key;
    std::vector<double> values;
    double v;
    while (ss >> v) values.push_back(v);
    kv[key] = values;
  }
  auto get = [&](const std::string &key, size_t n) -> const std::vector<double> & {
    auto it = kv.find(key);
    if (it == kv.end() || it->second.size() != n)
      throw std::runtime_error(path + ": entry '" + key + "' is missing or malformed");
    return it->second;
  };
  Calib c;
  const int num_cams = static_cast<int>(get("num_cams", 1)[0]);
  for (int i = 0; i < num_cams; ++i) {
    const std::string p = "cam" + std::to_string(i);
    CameraCalib cam;
    const std::vector<double> &k = get(p + "_intrinsics", 4);
    cam.fx = k[0]; cam.fy = k[1]; cam.cx = k[2]; cam.cy = k[3];
    const std::vector<double> &r = get(p + "_resolution", 2);
    cam.width = static_cast<int>(r[0]); cam.height = static_cast<int>(r[1]);
    const std::vector<double> &T = get(p + "_T_imu_cam", 16);
    for (int j = 0; j < 16; ++j) cam.T_imu_cam[j] = T[j];
    c.cams.push_back(cam);
  }
  const std::vector<double> &n = get("imu_noise", 4);
  c.acc_noise = n[0]; c.gyr_noise = n[1]; c.acc_walk = n[2]; c.gyr_walk = n[3];
  c.imu_rate = get("imu_rate", 1)[0];
  c.gravity = get("gravity", 1)[0];
  c.cam_time_offset_s = get("cam_time_offset_s", 1)[0];
  c.image_rate = get("image_rate", 1)[0];
  return c;
}

// ----------------------------------------------------------------- tracks --

struct TrackRecord {
  int32_t id;
  int32_t cam;
  float x;
  float y;
};

// Tracks of one image. Returns false if the image has no track file (it was
// not processed by the front end); an existing empty file gives true and no
// records. Camera-0 records come first.
inline bool read_tracks(const std::string &tracks_dir, int64_t t_ns, std::vector<TrackRecord> &out) {
  out.clear();
  const std::string path = join_path(tracks_dir, std::to_string(t_ns) + ".bin");
  std::ifstream f(path, std::ios::binary);
  if (!f) return false;
  f.seekg(0, std::ios::end);
  const std::streamoff size = f.tellg();
  f.seekg(0, std::ios::beg);
  if (size < 0 || size % static_cast<std::streamoff>(sizeof(TrackRecord)) != 0)
    throw std::runtime_error("malformed track file " + path);
  out.resize(static_cast<size_t>(size) / sizeof(TrackRecord));
  if (!out.empty()) f.read(reinterpret_cast<char *>(out.data()), size);
  if (!f) throw std::runtime_error("cannot read " + path);
  return true;
}

struct FrameInfo {
  int64_t t_ns = 0;
  int detected = 0, tracked = 0, started = 0, stereo = 0;
  bool sudden_motion = false;
  // Motion of camera 0 from the previous image to this one (MAGSAC++
  // essential matrix): p_cur = R(rel_q) p_prev + s * rel_t, |rel_t| = 1,
  // scale s unknown. Quaternion order x y z w.
  bool rel_valid = false;
  int rel_inliers = 0;
  double rel_q[4] = {0, 0, 0, 1};
  double rel_t[3] = {0, 0, 0};
};

inline std::map<int64_t, FrameInfo> read_frames(const std::string &tracks_dir) {
  const std::string path = join_path(tracks_dir, "frames.csv");
  std::ifstream f(path);
  if (!f) throw std::runtime_error("cannot open " + path);
  std::map<int64_t, FrameInfo> frames;
  std::string line;
  while (std::getline(f, line)) {
    std::vector<std::string> tok = split(line, ',');
    if (tok.size() < 15 || !is_integer(tok[0])) continue;  // header
    FrameInfo fi;
    fi.t_ns = std::strtoll(tok[0].c_str(), nullptr, 10);
    fi.detected = std::atoi(tok[1].c_str());
    fi.tracked = std::atoi(tok[2].c_str());
    fi.started = std::atoi(tok[3].c_str());
    fi.stereo = std::atoi(tok[4].c_str());
    fi.sudden_motion = std::atoi(tok[5].c_str()) != 0;
    fi.rel_valid = std::atoi(tok[6].c_str()) != 0;
    fi.rel_inliers = std::atoi(tok[7].c_str());
    for (int i = 0; i < 4; ++i) fi.rel_q[i] = std::strtod(tok[8 + i].c_str(), nullptr);
    for (int i = 0; i < 3; ++i) fi.rel_t[i] = std::strtod(tok[12 + i].c_str(), nullptr);
    frames[fi.t_ns] = fi;
  }
  return frames;
}

// ----------------------------------------------------------------- output --

// estimate.txt: "timestamp_ns tx ty tz qx qy qz qw", the pose of the IMU (or
// of camera 0, as the system's Python module declares) in the world frame.
class TrajectoryWriter {
 public:
  explicit TrajectoryWriter(const std::string &path) : file_(path), path_(path) {
    if (!file_) throw std::runtime_error("cannot write " + path);
    file_ << std::setprecision(9) << std::fixed;
  }
  // q in order x y z w; it is normalized here. Poses with a non-finite value
  // or a timestamp that does not increase are dropped.
  bool write(int64_t t_ns, const double p[3], const double q_xyzw[4]) {
    double n = 0;
    for (int i = 0; i < 4; ++i) n += q_xyzw[i] * q_xyzw[i];
    n = std::sqrt(n);
    bool ok = std::isfinite(n) && n > 1e-9 && t_ns > last_t_ns_;
    for (int i = 0; i < 3; ++i) ok = ok && std::isfinite(p[i]);
    if (!ok) {
      ++dropped_;
      return false;
    }
    file_ << t_ns << ' ' << p[0] << ' ' << p[1] << ' ' << p[2] << ' ' << q_xyzw[0] / n << ' '
          << q_xyzw[1] / n << ' ' << q_xyzw[2] / n << ' ' << q_xyzw[3] / n << '\n';
    last_t_ns_ = t_ns;
    ++count_;
    return true;
  }
  void flush() { file_.flush(); }
  long count() const { return count_; }
  long dropped() const { return dropped_; }

 private:
  std::ofstream file_;
  std::string path_;
  int64_t last_t_ns_ = -1;
  long count_ = 0;
  long dropped_ = 0;
};

// stats.txt: "key value" lines, in insertion order.
class Stats {
 public:
  template <typename T>
  void set(const std::string &key, const T &value) {
    std::ostringstream ss;
    ss << std::setprecision(9) << value;
    for (auto &kv : items_)
      if (kv.first == key) {
        kv.second = ss.str();
        return;
      }
    items_.emplace_back(key, ss.str());
  }
  void write(const std::string &path) const {
    std::ofstream f(path);
    if (!f) throw std::runtime_error("cannot write " + path);
    for (const auto &kv : items_) f << kv.first << ' ' << kv.second << '\n';
  }

 private:
  std::vector<std::pair<std::string, std::string>> items_;
};

// ----------------------------------------------------------- command line --

// --input DIR --tracks DIR --output DIR [--native-frontend] [--key value]...
// Every other "--key value" pair is kept in `extra` (key without dashes); a
// "--flag" followed by another option or by nothing gets the value "1".
struct Args {
  std::string input, tracks, output;
  bool native_frontend = false;
  std::map<std::string, std::string> extra;

  bool has(const std::string &key) const { return extra.count(key) > 0; }
  std::string get(const std::string &key, const std::string &fallback = "") const {
    auto it = extra.find(key);
    return it == extra.end() ? fallback : it->second;
  }
  double get_double(const std::string &key, double fallback) const {
    auto it = extra.find(key);
    return it == extra.end() ? fallback : std::strtod(it->second.c_str(), nullptr);
  }
  long get_int(const std::string &key, long fallback) const {
    auto it = extra.find(key);
    return it == extra.end() ? fallback : std::strtol(it->second.c_str(), nullptr, 10);
  }
};

inline Args parse_args(int argc, char **argv) {
  Args a;
  for (int i = 1; i < argc; ++i) {
    std::string key = argv[i];
    if (key.rfind("--", 0) != 0) throw std::runtime_error("unexpected argument " + key);
    key = key.substr(2);
    std::string value = "1";
    if (i + 1 < argc && std::strncmp(argv[i + 1], "--", 2) != 0) value = argv[++i];
    if (key == "input") a.input = value;
    else if (key == "tracks") a.tracks = value;
    else if (key == "output") a.output = value;
    else if (key == "native-frontend") a.native_frontend = true;
    else a.extra[key] = value;
  }
  if (a.input.empty() || a.output.empty())
    throw std::runtime_error("usage: --input DIR --tracks DIR --output DIR [--native-frontend] [--key value]...");
  if (a.tracks.empty() && !a.native_frontend)
    throw std::runtime_error("--tracks DIR is required unless --native-frontend is given");
  return a;
}

inline double to_seconds(int64_t t_ns) { return static_cast<double>(t_ns) * 1e-9; }

}  // namespace kosha
