/**
 * @file ExternalTracks.cpp
 * @brief Keypoints with track ids computed outside of OKVIS2 (Kosha learned front end).
 *
 * Added for Benchmark-VIO; not part of upstream OKVIS2.
 */

#include <okvis/ExternalTracks.hpp>

#include <cmath>
#include <cstring>
#include <fstream>
#include <sstream>
#include <unordered_set>

/// \brief okvis Main namespace of this package.
namespace okvis {

namespace {

/// \brief Read count values of type T. Returns false at the end of the file.
template <typename T>
bool readValues(std::ifstream & file, T * values, size_t count)
{
  if (count == 0) {
    return true;
  }
  file.read(reinterpret_cast<char *>(values), std::streamsize(count * sizeof(T)));
  return file.good();
}

/// \brief One step of the SplitMix64 generator.
uint64_t splitMix64(uint64_t & state)
{
  state += 0x9E3779B97F4A7C15ULL;
  uint64_t z = state;
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
  return z ^ (z >> 31);
}

}  // namespace

// The descriptor code of a track id.
void ExternalTracks::descriptorFromTrackId(int64_t trackId, unsigned char * descriptor)
{
  // 384 pseudo-random bits that depend on the id only.
  uint64_t state = uint64_t(trackId);
  state = splitMix64(state); // decorrelate neighbouring ids
  for (int i = 0; i < descriptorBytes / 8; ++i) {
    const uint64_t word = splitMix64(state);
    std::memcpy(descriptor + 8 * i, &word, 8);
  }
}

// Read a tracks file.
bool ExternalTracks::load(const std::string & filename)
{
  frames_.clear();
  timestamps_.clear();
  frameIndex_.clear();
  numCameras_ = 0;
  numKeypoints_ = 0;
  error_.clear();

  std::ifstream file(filename.c_str(), std::ios::in | std::ios::binary);
  if (!file.good()) {
    error_ = "cannot open " + filename;
    return false;
  }

  char magic[8];
  uint32_t version = 0;
  uint32_t numCameras = 0;
  uint64_t numFrames = 0;
  float keypointSize = 0.0f;
  uint32_t reserved = 0;
  if (!readValues(file, magic, 8) || std::memcmp(magic, "KOSHATRK", 8) != 0) {
    error_ = filename + " is not a tracks file (wrong signature)";
    return false;
  }
  if (!readValues(file, &version, 1) || !readValues(file, &numCameras, 1)
      || !readValues(file, &numFrames, 1) || !readValues(file, &keypointSize, 1)
      || !readValues(file, &reserved, 1)) {
    error_ = filename + ": incomplete header";
    return false;
  }
  if (version != 1) {
    std::stringstream message;
    message << filename << ": version " << version << " is not supported (expected 1)";
    error_ = message.str();
    return false;
  }
  if (numCameras == 0 || numCameras > 64 || !(keypointSize > 0.0f)) {
    error_ = filename + ": implausible header";
    return false;
  }
  numCameras_ = numCameras;
  keypointSize_ = keypointSize;

  const uint32_t maxKeypointsPerImage = 1000000;
  for (uint64_t f = 0; f < numFrames; ++f) {
    int64_t timestamp = 0;
    if (!readValues(file, &timestamp, 1)) {
      std::stringstream message;
      message << filename << ": ends at frame " << f << " of " << numFrames;
      error_ = message.str();
      return false;
    }
    std::vector<ImageTracks> cameras(numCameras_);
    for (size_t c = 0; c < numCameras_; ++c) {
      uint32_t n = 0;
      if (!readValues(file, &n, 1) || n > maxKeypointsPerImage) {
        std::stringstream message;
        message << filename << ": damaged at frame " << f << ", camera " << c;
        error_ = message.str();
        return false;
      }
      ImageTracks & image = cameras[c];
      image.xy.resize(2 * size_t(n));
      image.ids.resize(size_t(n));
      if (!readValues(file, image.xy.data(), image.xy.size())
          || !readValues(file, image.ids.data(), image.ids.size())) {
        std::stringstream message;
        message << filename << ": ends inside frame " << f << ", camera " << c;
        error_ = message.str();
        return false;
      }
      numKeypoints_ += n;
    }
    frameIndex_[uint64_t(timestamp)] = frames_.size();
    timestamps_.push_back(uint64_t(timestamp));
    frames_.push_back(cameras);
  }
  return true;
}

// Keypoints and descriptor codes of one image.
bool ExternalTracks::get(uint64_t timestampNs, size_t cameraIdx,
                         std::vector<cv::KeyPoint> & keypoints, cv::Mat & descriptors) const
{
  keypoints.clear();
  descriptors = cv::Mat(0, descriptorBytes, CV_8UC1);

  std::unordered_map<uint64_t, size_t>::const_iterator found = frameIndex_.find(timestampNs);
  if (found == frameIndex_.end() || cameraIdx >= numCameras_) {
    return false;
  }
  const ImageTracks & image = frames_[found->second][cameraIdx];
  const size_t n = image.ids.size();

  // A track id may appear only once per image: OKVIS2 matches by the best descriptor.
  std::vector<size_t> use;
  use.reserve(n);
  std::unordered_set<int64_t> seen;
  for (size_t k = 0; k < n; ++k) {
    const float u = image.xy[2 * k];
    const float v = image.xy[2 * k + 1];
    if (image.ids[k] < 0 || !std::isfinite(u) || !std::isfinite(v)) {
      continue;
    }
    if (!seen.insert(image.ids[k]).second) {
      continue;
    }
    use.push_back(k);
  }

  keypoints.reserve(use.size());
  descriptors = cv::Mat(int(use.size()), descriptorBytes, CV_8UC1);
  for (size_t i = 0; i < use.size(); ++i) {
    const size_t k = use[i];
    keypoints.push_back(cv::KeyPoint(image.xy[2 * k], image.xy[2 * k + 1], keypointSize_));
    descriptorFromTrackId(image.ids[k], descriptors.ptr<unsigned char>(int(i)));
  }
  return true;
}

}  // namespace okvis
