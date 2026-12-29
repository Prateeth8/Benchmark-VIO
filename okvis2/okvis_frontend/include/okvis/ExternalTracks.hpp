/**
 * @file ExternalTracks.hpp
 * @brief Keypoints with track ids computed outside of OKVIS2 (Kosha learned front end).
 *
 * Added for Benchmark-VIO; not part of upstream OKVIS2.
 *
 * The learned front end (okvis2/kosha: DISK keypoints, LightGlue matches, MAGSAC++
 * verification) writes one file per sequence with, for every frame and camera, the keypoints
 * and for each keypoint the id of its track. One id denotes one scene point across frames and
 * across the cameras.
 *
 * OKVIS2 associates keypoints by the Hamming distance of 48-byte BRISK descriptors. Here every
 * keypoint gets a 48-byte code derived from its track id instead: two keypoints of the same
 * track have distance 0, two keypoints of different tracks have a distance around 192 (random
 * bits), far above the matching threshold. All of OKVIS2's matching code therefore keeps
 * working unchanged, with its geometric checks, and associates exactly the keypoints the
 * learned front end matched.
 *
 * File layout (little endian):
 *   char[8]  "KOSHATRK"
 *   uint32   version (1)
 *   uint32   number of cameras
 *   uint64   number of frames
 *   float32  keypoint size (cv::KeyPoint::size; OKVIS2 weights an observation by
 *            64 / size^2, so 8 means a standard deviation of 1 pixel)
 *   uint32   reserved
 *   per frame:
 *     int64    timestamp [ns]
 *     per camera:
 *       uint32       n
 *       float32[2n]  pixel positions u0 v0 u1 v1 ...
 *       int64[n]     track ids (>= 0)
 */

#ifndef INCLUDE_OKVIS_EXTERNALTRACKS_HPP_
#define INCLUDE_OKVIS_EXTERNALTRACKS_HPP_

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

#include <opencv2/core/core.hpp>

/// \brief okvis Main namespace of this package.
namespace okvis {

/// \brief Keypoints and track ids of a whole sequence, read from a file.
class ExternalTracks {
 public:
  /// \brief Length of the descriptor code in bytes (the BRISK descriptor length OKVIS2 uses).
  static constexpr int descriptorBytes = 48;

  /// \brief Read a tracks file.
  /// @param[in] filename The file written by the learned front end.
  /// \return True on success; otherwise see error().
  bool load(const std::string & filename);

  /// \brief Why load() failed.
  const std::string & error() const { return error_; }

  /// \brief Number of frames in the file.
  size_t numFrames() const { return frames_.size(); }

  /// \brief Number of cameras in the file.
  size_t numCameras() const { return numCameras_; }

  /// \brief Total number of keypoints in the file.
  size_t numKeypoints() const { return numKeypoints_; }

  /// \brief Keypoints and descriptor codes of one image. Thread safe.
  /// @param[in] timestampNs Timestamp of the frame [ns].
  /// @param[in] cameraIdx Camera index.
  /// @param[out] keypoints The keypoints (empty if the frame is not in the file).
  /// @param[out] descriptors One row of descriptorBytes per keypoint (CV_8UC1).
  /// \return True if the frame was found.
  bool get(uint64_t timestampNs, size_t cameraIdx, std::vector<cv::KeyPoint> & keypoints,
           cv::Mat & descriptors) const;

  /// \brief The descriptor code of a track id.
  /// @param[in] trackId Track id.
  /// @param[out] descriptor descriptorBytes bytes.
  static void descriptorFromTrackId(int64_t trackId, unsigned char * descriptor);

 private:
  /// \brief The keypoints of one image.
  struct ImageTracks {
    std::vector<float> xy; ///< Pixel positions, 2 per keypoint.
    std::vector<int64_t> ids; ///< Track ids.
  };

  std::vector<std::vector<ImageTracks>> frames_; ///< [frame][camera].
  std::vector<uint64_t> timestamps_; ///< Timestamp per frame [ns].
  std::unordered_map<uint64_t, size_t> frameIndex_; ///< Timestamp [ns] -> frame.
  size_t numCameras_ = 0; ///< Number of cameras.
  size_t numKeypoints_ = 0; ///< Total number of keypoints.
  float keypointSize_ = 8.0f; ///< cv::KeyPoint::size given to every keypoint.
  std::string error_; ///< Why load() failed.
};

}  // namespace okvis

#endif /* INCLUDE_OKVIS_EXTERNALTRACKS_HPP_ */
