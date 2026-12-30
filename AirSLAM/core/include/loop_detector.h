#ifndef LOOP_DETECTOR_H_
#define LOOP_DETECTOR_H_

#include <memory>
#include <string>
#include <vector>

#include <Eigen/Core>
#include <opencv2/core/core.hpp>

#include "frame.h"
#include "point_matcher.h"
#include "read_configs.h"

class KorniaFrontend;

// Place recognition and loop closures while the map is built (version 3 of the DISK front end).
//
//   keyframe image -> MixVPR descriptor -> most similar keyframes that are at least loop_min_time_gap older
//   candidate      -> LightGlue on the DISK features of the two keyframes + MAGSAC++ (loop_min_matches)
//                  -> pose of the new keyframe from the map points of the old one (PnP, loop_min_pnp_inliers)
//   loop closure   =  that pose relative to the old keyframe
//
// The loop closures are saved (loop_closures.csv). They do not change the map while it is built: AirSLAM closes
// loops after the run, in its map refinement, and so does this pipeline (lamaria/pose_graph.py applies them to the
// trajectory). The tracking thread calls AddKeyframe for every keyframe.
class LoopDetector{
public:
  struct LoopClosure{
    double time_old = 0.0, time_new = 0.0;
    int frame_id_old = 0, frame_id_new = 0;
    float similarity = 0.0f;
    int matches = 0;
    int pnp_inliers = 0;
    Eigen::Matrix4d T_old_new = Eigen::Matrix4d::Identity();  // camera of the new keyframe in the camera of the old one
    double drift = 0.0;   // [m] between the position from the loop and the position in the map
  };

  LoopDetector(const KorniaFrontendConfig& config, PointMatcherPtr point_matcher);

  bool Active() const { return _kornia != nullptr; }
  void AddKeyframe(FramePtr frame, const cv::Mat& image);
  void Save(const std::string& file_path) const;

private:
  struct Entry{
    FramePtr frame;
    Eigen::VectorXf descriptor;
  };

  bool Verify(FramePtr old_frame, FramePtr new_frame, float similarity, LoopClosure& loop);

  KorniaFrontendConfig _config;
  PointMatcherPtr _point_matcher;
  std::shared_ptr<KorniaFrontend> _kornia;
  std::vector<Entry> _entries;          // in order of time
  std::vector<LoopClosure> _loops;
  long _num_candidates = 0;
};

typedef std::shared_ptr<LoopDetector> LoopDetectorPtr;

#endif  // LOOP_DETECTOR_H_
