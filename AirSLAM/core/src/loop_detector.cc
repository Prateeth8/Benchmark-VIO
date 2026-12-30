#include "loop_detector.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>

#include <Eigen/Geometry>

#include "build_options.h"
#include "g2o_optimization/g2o_optimization.h"
#include "mappoint.h"
#include "stage_times.h"
#if AIRSLAM_WITH_KORNIA
#include "kornia_frontend.h"
#endif

LoopDetector::LoopDetector(const KorniaFrontendConfig& config, PointMatcherPtr point_matcher): 
    _config(config), _point_matcher(point_matcher){
#if AIRSLAM_WITH_KORNIA
  if(_config.enabled && _config.vpr){
    std::shared_ptr<KorniaFrontend> kornia = KorniaFrontend::Get(_config);
    if(kornia->HasPlaceRecognition()){
      _kornia = kornia;
      std::cout << "Loop detector: MixVPR, similarity >= " << _config.loop_similarity << ", keyframes at least " 
                << _config.loop_min_time_gap << " s apart, " << _config.loop_min_matches << " matches, " 
                << _config.loop_min_pnp_inliers << " PnP inliers" << std::endl;
    }
  }
#endif
  if(!_kornia){
    std::cout << "Loop detector: off (needs frontend.type disk_lightglue and frontend.vpr 1)" << std::endl;
  }
}

void LoopDetector::AddKeyframe(FramePtr frame, const cv::Mat& image){
#if AIRSLAM_WITH_KORNIA
  if(!_kornia || !frame) return;
  ScopedStage stage("tracking.loop_detection");

  Entry entry;
  entry.frame = frame;
  if(!_kornia->DescribePlace(image, entry.descriptor)) return;

  // the most similar keyframes that are old enough
  const double time = frame->GetTimestamp();
  std::vector<std::pair<float, size_t>> scored;
  for(size_t i = 0; i < _entries.size(); i++){
    if(time - _entries[i].frame->GetTimestamp() < _config.loop_min_time_gap) break;
    if(_entries[i].descriptor.size() != entry.descriptor.size()) continue;
    const float similarity = entry.descriptor.dot(_entries[i].descriptor);
    if(similarity >= _config.loop_similarity) scored.emplace_back(similarity, i);
  }
  std::sort(scored.begin(), scored.end(), [](const std::pair<float, size_t>& a, const std::pair<float, size_t>& b){
    return a.first > b.first;
  });

  // one candidate per stretch of neighbouring keyframes (2 s)
  std::vector<size_t> picked;
  for(const std::pair<float, size_t>& candidate : scored){
    if(static_cast<int>(picked.size()) >= _config.loop_top_k) break;
    const double candidate_time = _entries[candidate.second].frame->GetTimestamp();
    bool near_picked = false;
    for(size_t index : picked){
      if(std::abs(_entries[index].frame->GetTimestamp() - candidate_time) < 2.0) near_picked = true;
    }
    if(near_picked) continue;
    picked.push_back(candidate.second);

    _num_candidates++;
    GlobalStageTimes().Count("loop_candidates");
    LoopClosure loop;
    if(Verify(_entries[candidate.second].frame, frame, candidate.first, loop)){
      _loops.push_back(loop);
      GlobalStageTimes().Count("loop_closures");
      std::cout << "loop closure: keyframe " << loop.frame_id_new << " sees the place of keyframe " << loop.frame_id_old
                << " (" << (loop.time_new - loop.time_old) << " s earlier), similarity " << loop.similarity << ", " 
                << loop.pnp_inliers << " PnP inliers, drift " << loop.drift << " m" << std::endl;
    }
  }

  _entries.push_back(entry);
#endif
}

bool LoopDetector::Verify(FramePtr old_frame, FramePtr new_frame, float similarity, LoopClosure& loop){
  // LightGlue + MAGSAC++ on the features of the two keyframes
  std::vector<cv::DMatch> matches;
  _point_matcher->MatchingPoints(old_frame->GetAllFeatures(), new_frame->GetAllFeatures(), matches, true);
  if(static_cast<int>(matches.size()) < _config.loop_min_matches) return false;

  // pose of the new keyframe from the map points the old keyframe sees
  const size_t old_num = old_frame->FeatureNum();
  const size_t new_num = new_frame->FeatureNum();
  std::vector<MappointPtr> mappoints(new_num, nullptr);
  int num_points = 0;
  for(const cv::DMatch& match : matches){
    if(match.queryIdx < 0 || static_cast<size_t>(match.queryIdx) >= old_num) continue;
    if(match.trainIdx < 0 || static_cast<size_t>(match.trainIdx) >= new_num) continue;
    MappointPtr mpt = old_frame->GetMappoint(match.queryIdx);
    if(!mpt || !mpt->IsValid()) continue;
    mappoints[match.trainIdx] = mpt;
    num_points++;
  }
  if(num_points < _config.loop_min_pnp_inliers) return false;

  Eigen::Matrix4d pose = Eigen::Matrix4d::Identity();
  std::vector<int> inliers;
  const int num_inliers = SolvePnPWithCV(new_frame, mappoints, pose, inliers, 4.0);
  if(num_inliers < _config.loop_min_pnp_inliers || !pose.allFinite()) return false;

  const Eigen::Matrix4d T_old_new = old_frame->GetPose().inverse() * pose;
  if(T_old_new.block<3, 1>(0, 3).norm() > _config.loop_max_distance) return false;

  loop.time_old = old_frame->GetTimestamp();
  loop.time_new = new_frame->GetTimestamp();
  loop.frame_id_old = old_frame->GetFrameId();
  loop.frame_id_new = new_frame->GetFrameId();
  loop.similarity = similarity;
  loop.matches = static_cast<int>(matches.size());
  loop.pnp_inliers = num_inliers;
  loop.T_old_new = T_old_new;
  loop.drift = (pose.block<3, 1>(0, 3) - new_frame->GetPose().block<3, 1>(0, 3)).norm();
  return true;
}

void LoopDetector::Save(const std::string& file_path) const{
  std::ofstream out(file_path);
  out << "time_old,time_new,frame_id_old,frame_id_new,similarity,matches,pnp_inliers,tx,ty,tz,qx,qy,qz,qw,drift_m\n";
  out << std::fixed << std::setprecision(9);
  for(const LoopClosure& loop : _loops){
    const Eigen::Vector3d t = loop.T_old_new.block<3, 1>(0, 3);
    Eigen::Quaterniond q(Eigen::Matrix3d(loop.T_old_new.block<3, 3>(0, 0)));
    q.normalize();
    out << loop.time_old << ',' << loop.time_new << ',' << loop.frame_id_old << ',' << loop.frame_id_new << ','
        << loop.similarity << ',' << loop.matches << ',' << loop.pnp_inliers << ',' << t(0) << ',' << t(1) << ','
        << t(2) << ',' << q.x() << ',' << q.y() << ',' << q.z() << ',' << q.w() << ',' << loop.drift << '\n';
  }
  std::cout << "loop detection: " << _num_candidates << " candidates, " << _loops.size() << " loop closures" << std::endl;
}
