/**
 * @file okvis_app_kosha.cpp
 * @brief OKVIS on the tracks of an external (learned) front end.
 *
 * The front end (kosha/make_tracks.py: DISK + LightGlue + MAGSAC++) writes for
 * every stereo frame the pixel positions of its tracks, one id per landmark
 * over cameras and frames. This program feeds them to OKVIS as keypoints
 * (cv::KeyPoint::class_id = track id) together with the IMU samples; OKVIS
 * then associates the frames by track id (see okvis::Frontend) and runs its
 * keyframe-based visual-inertial optimisation unchanged. No images are read
 * and nothing is displayed.
 *
 * Usage:
 *   okvis_app_kosha <config.yaml> <imu0/data.csv> <tracks.bin> <states.csv>
 *                   [max-frames]
 *
 * imu0/data.csv  ASL format: timestamp [ns], gyro xyz [rad/s], accel xyz [m/s^2]
 * tracks.bin     little endian:
 *                  char[4] "KTRK", uint32 version (1), uint32 number of cameras,
 *                  uint32 number of frames, float32 keypoint size [px]
 *                  (OpenCV convention; OKVIS uses sigma = 0.8 * size / 12);
 *                per frame: int64 timestamp [ns], then per camera:
 *                  uint32 n, n x (int32 track id, float32 x, float32 y)
 * states.csv     one row per frame, written when its optimisation is done:
 *                  t_ns, position (3), quaternion xyzw (4) of the IMU in the
 *                  world frame, velocity (3), gyro bias (3), accel bias (3)
 */

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include <Eigen/Core>
#include <Eigen/Geometry>

#include <opencv2/core/core.hpp>
#include <opencv2/features2d/features2d.hpp>

#include <glog/logging.h>

#include <okvis/ThreadedKFVio.hpp>
#include <okvis/VioParametersReader.hpp>

namespace {

struct TrackFrame {
  int64_t t_ns = 0;
  std::vector<std::vector<cv::KeyPoint> > keypoints;  // per camera
};

struct ImuSample {
  int64_t t_ns;
  Eigen::Vector3d gyro;
  Eigen::Vector3d accel;
};

template<typename T>
bool readValue(std::istream& in, T& value) {
  in.read(reinterpret_cast<char*>(&value), sizeof(T));
  return in.good();
}

bool readTracks(const std::string& path, size_t maxFrames,
                std::vector<TrackFrame>& frames, uint32_t& numCameras,
                float& keypointSize) {
  std::ifstream in(path, std::ios::binary);
  if (!in.good()) {
    LOG(ERROR) << "cannot open the tracks file " << path;
    return false;
  }
  char magic[4];
  in.read(magic, 4);
  uint32_t version = 0, numFrames = 0;
  if (!in.good() || std::memcmp(magic, "KTRK", 4) != 0
      || !readValue(in, version) || !readValue(in, numCameras)
      || !readValue(in, numFrames) || !readValue(in, keypointSize)) {
    LOG(ERROR) << path << " is not a tracks file";
    return false;
  }
  if (version != 1 || numCameras == 0 || numCameras > 16
      || !(keypointSize > 0.0f)) {
    LOG(ERROR) << path << ": unsupported header (version " << version
        << ", cameras " << numCameras << ", keypoint size " << keypointSize
        << ")";
    return false;
  }
  if (maxFrames > 0 && maxFrames < numFrames)
    numFrames = maxFrames;
  frames.resize(numFrames);
  for (uint32_t f = 0; f < numFrames; ++f) {
    TrackFrame& frame = frames[f];
    if (!readValue(in, frame.t_ns)) {
      LOG(ERROR) << path << " ends inside frame " << f;
      return false;
    }
    frame.keypoints.resize(numCameras);
    for (uint32_t c = 0; c < numCameras; ++c) {
      uint32_t n = 0;
      if (!readValue(in, n) || n > 1000000) {
        LOG(ERROR) << path << ": bad keypoint count in frame " << f;
        return false;
      }
      std::vector<cv::KeyPoint>& keypoints = frame.keypoints[c];
      keypoints.reserve(n);
      for (uint32_t k = 0; k < n; ++k) {
        int32_t id = 0;
        float x = 0.0f, y = 0.0f;
        if (!readValue(in, id) || !readValue(in, x) || !readValue(in, y)) {
          LOG(ERROR) << path << " ends inside frame " << f;
          return false;
        }
        // position, size, angle, response, octave, class_id (= track id)
        keypoints.push_back(
            cv::KeyPoint(cv::Point2f(x, y), keypointSize, -1.0f, 0.0f, 0, id));
      }
    }
  }
  return true;
}

bool readImu(const std::string& path, std::vector<ImuSample>& samples) {
  std::ifstream in(path);
  if (!in.good()) {
    LOG(ERROR) << "cannot open the IMU file " << path;
    return false;
  }
  std::string line;
  while (std::getline(in, line)) {
    if (line.empty() || line[0] < '0' || line[0] > '9')
      continue;  // header
    std::stringstream stream(line);
    std::string token;
    std::vector<std::string> tokens;
    while (std::getline(stream, token, ','))
      tokens.push_back(token);
    if (tokens.size() < 7)
      continue;
    ImuSample sample;
    try {
      sample.t_ns = std::stoll(tokens[0]);
      for (int j = 0; j < 3; ++j) {
        sample.gyro[j] = std::stod(tokens[1 + j]);
        sample.accel[j] = std::stod(tokens[4 + j]);
      }
    } catch (const std::exception&) {
      continue;
    }
    if (!samples.empty() && sample.t_ns <= samples.back().t_ns)
      continue;  // duplicated or unordered stamp
    samples.push_back(sample);
  }
  return !samples.empty();
}

okvis::Time toTime(int64_t t_ns) {
  return okvis::Time(static_cast<uint32_t>(t_ns / 1000000000LL),
                     static_cast<uint32_t>(t_ns % 1000000000LL));
}

/// Writes every optimised state to the output file as it arrives.
class StateWriter {
 public:
  explicit StateWriter(const std::string& path)
      : out_(path),
        count_(0) {
    out_ << "#t_ns,tx,ty,tz,qx,qy,qz,qw,vx,vy,vz,bgx,bgy,bgz,bax,bay,baz\n";
    out_ << std::setprecision(12);
  }
  bool good() const {
    return out_.good();
  }
  void fullStateCallback(const okvis::Time & t,
                         const okvis::kinematics::Transformation & T_WS,
                         const Eigen::Matrix<double, 9, 1> & speedAndBiases,
                         const Eigen::Matrix<double, 3, 1> & /*omega_S*/) {
    std::lock_guard<std::mutex> lock(mutex_);
    const Eigen::Vector3d r = T_WS.r();
    const Eigen::Quaterniond q = T_WS.q();
    out_ << t.toNSec() << ',' << r[0] << ',' << r[1] << ',' << r[2] << ','
        << q.x() << ',' << q.y() << ',' << q.z() << ',' << q.w();
    for (int i = 0; i < 9; ++i)
      out_ << ',' << speedAndBiases[i];  // velocity, gyro bias, accel bias
    out_ << '\n';
    if (++count_ % 50 == 0)
      out_.flush();
  }
  size_t count() const {
    return count_;
  }
  void close() {
    std::lock_guard<std::mutex> lock(mutex_);
    out_.flush();
    out_.close();
  }
 private:
  std::ofstream out_;
  std::mutex mutex_;
  std::atomic<size_t> count_;
};

}  // namespace

int main(int argc, char **argv) {
  google::InitGoogleLogging(argv[0]);
  FLAGS_stderrthreshold = 0;  // INFO: 0, WARNING: 1, ERROR: 2, FATAL: 3
  FLAGS_colorlogtostderr = 0;

  if (argc != 5 && argc != 6) {
    std::cerr << "Usage: " << argv[0]
        << " config.yaml imu0/data.csv tracks.bin states.csv [max-frames]"
        << std::endl;
    return 2;
  }
  const std::string configFilename(argv[1]);
  const std::string imuFilename(argv[2]);
  const std::string tracksFilename(argv[3]);
  const std::string outputFilename(argv[4]);
  const size_t maxFrames = argc == 6 ? std::strtoul(argv[5], nullptr, 10) : 0;

  // tracks of the external front end
  std::vector<TrackFrame> frames;
  uint32_t numTrackCameras = 0;
  float keypointSize = 0.0f;
  if (!readTracks(tracksFilename, maxFrames, frames, numTrackCameras,
                  keypointSize))
    return 1;
  if (frames.size() < 2) {
    LOG(ERROR) << tracksFilename << " holds fewer than two frames";
    return 1;
  }

  std::vector<ImuSample> imu;
  if (!readImu(imuFilename, imu)) {
    LOG(ERROR) << "no IMU samples in " << imuFilename;
    return 1;
  }
  LOG(INFO) << frames.size() << " frames, " << imu.size() << " IMU samples, "
      << numTrackCameras << " cameras, keypoint sigma "
      << 0.8 * keypointSize / 12.0 << " px";
  if (imu.front().t_ns >= frames.front().t_ns) {
    LOG(WARNING) << "the IMU data starts after the first frame; OKVIS needs "
        "samples before it to find the direction of gravity";
  }

  okvis::VioParametersReader vio_parameters_reader(configFilename);
  okvis::VioParameters parameters;
  vio_parameters_reader.getParameters(parameters);

  const size_t numCameras = parameters.nCameraSystem.numCameras();
  if (numCameras != numTrackCameras) {
    LOG(ERROR) << "the configuration has " << numCameras
        << " cameras, the tracks file " << numTrackCameras;
    return 1;
  }
  if (parameters.publishing.publishImuPropagatedState) {
    LOG(ERROR) << "set publishing_options: publishImuPropagatedState: false "
        "(one optimised state per frame is written)";
    return 1;
  }

  StateWriter writer(outputFilename);
  if (!writer.good()) {
    LOG(ERROR) << "cannot write " << outputFilename;
    return 1;
  }

  // The images are not used when the keypoints are delivered; every frame
  // gets the same empty image of the right size.
  std::vector<cv::Mat> images(numCameras);
  for (size_t i = 0; i < numCameras; ++i) {
    images[i] = cv::Mat::zeros(
        parameters.nCameraSystem.cameraGeometry(i)->imageHeight(),
        parameters.nCameraSystem.cameraGeometry(i)->imageWidth(), CV_8UC1);
  }

  const auto wallStart = std::chrono::steady_clock::now();
  {
    okvis::ThreadedKFVio okvis_estimator(parameters);
    okvis_estimator.setFullStateCallback(
        std::bind(&StateWriter::fullStateCallback, &writer,
                  std::placeholders::_1, std::placeholders::_2,
                  std::placeholders::_3, std::placeholders::_4));
    okvis_estimator.setBlocking(true);

    // IMU samples from one second before the first frame on
    size_t imuIndex = 0;
    const int64_t imuStart = frames.front().t_ns - 1000000000LL;
    while (imuIndex < imu.size() && imu[imuIndex].t_ns < imuStart)
      ++imuIndex;

    const int64_t imuMarginNs = 25000000LL;
    for (size_t f = 0; f < frames.size(); ++f) {
      const TrackFrame& frame = frames[f];

      // All IMU samples up to the first one later than the frame by more
      // than the overlap OKVIS waits for (ThreadedKFVio:
      // temporal_imu_data_overlap, 20 ms). With less, a frame is only
      // released by the IMU of the next one and the last frame never is.
      bool covered = false;
      while (imuIndex < imu.size()) {
        const ImuSample& sample = imu[imuIndex++];
        okvis_estimator.addImuMeasurement(toTime(sample.t_ns), sample.accel,
                                          sample.gyro);
        if (sample.t_ns > frame.t_ns + imuMarginNs) {
          covered = true;
          break;
        }
      }
      if (!covered) {
        LOG(WARNING) << "the IMU data ends before frame " << f << "; stopping";
        break;
      }

      const okvis::Time t = toTime(frame.t_ns);
      for (size_t i = 0; i < numCameras; ++i) {
        okvis_estimator.addImage(t, i, images[i], &frame.keypoints[i]);
      }

      if ((f + 1) % 100 == 0 || f + 1 == frames.size()) {
        const double seconds = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - wallStart).count();
        std::cout << "okvis: frame " << (f + 1) << " / " << frames.size()
            << ", " << writer.count() << " states, "
            << (f + 1) / std::max(seconds, 1e-9) << " fps" << std::endl;
      }
    }

    // wait until the states of the last frames have arrived
    size_t last = writer.count();
    int quiet = 0;
    while (quiet < 20 && writer.count() < frames.size()) {
      std::this_thread::sleep_for(std::chrono::milliseconds(100));
      const size_t now = writer.count();
      quiet = now == last ? quiet + 1 : 0;
      last = now;
    }
  }  // the estimator stops its threads here
  writer.close();

  std::cout << "okvis: wrote " << writer.count() << " states of "
      << frames.size() << " frames to " << outputFilename << std::endl;
  return writer.count() > 0 ? 0 : 1;
}
