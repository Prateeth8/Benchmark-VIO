#ifndef READ_CONFIGS_H_
#define READ_CONFIGS_H_

#include <algorithm>
#include <iostream>
#include <yaml-cpp/yaml.h>

#include "utils.h"

// DISK + LightGlue from kornia (kornia_frontend.h) with MAGSAC++ outlier rejection, node "frontend" of the config:
//   frontend:
//     type: disk_lightglue     # "tensorrt" or no node: the networks of AirSLAM
// Every other entry is optional. The defaults are the values of the DISK front end of Basalt-VIO-Kosha.
struct KorniaFrontendConfig{
  bool enabled = false;
  std::string python_dir;            // folder of the package airslam_kornia; empty: $AIRSLAM_PYTHON_DIR, <AirSLAM>/python
  std::string device = "auto";       // auto, cuda, cuda:0, cpu
  std::string disk_weights = "depth";
  int max_keypoints = 1024;
  int detection_window = 5;          // non-maximum suppression window of DISK
  float score_threshold = 0.0;
  int border = 4;                    // keypoints closer than this to the image border are dropped
  int amp = 1;                       // mixed precision for DISK on CUDA
  float lg_filter_threshold = 0.1;
  float lg_depth_confidence = 0.95;
  float lg_width_confidence = 0.99;

  // MAGSAC++ (essential matrix) on the matches of a frame to its keyframe
  double magsac_px_threshold = 1.5;
  double magsac_confidence = 0.999;
  int magsac_min_matches = 12;       // with fewer matches no model is estimated and all of them are kept

  // Version 2: image preprocessing before DISK (image_preprocess.h), all off by default
  int clahe = 0;                     // contrast-limited adaptive histogram equalization
  double clahe_clip_limit = 2.0;
  int clahe_grid = 8;                // tiles per image side
  int bilateral = 0;                 // bilateral filter, strength from the noise estimated after CLAHE
  double noise_sigma_min = 0.006;    // images with less noise (intensities in [0, 1]) are not filtered
  int bilateral_kernel = 5;
  double sigma_color_gain = 2.0;     // sigma_color = gain * estimated noise sigma
  double sigma_color_max = 0.15;
  double sigma_space = 1.5;
  int unsharp = 0;                   // unsharp mask: image + amount * (image - gaussian_blur(image))
  double unsharp_amount = 0.5;
  double unsharp_sigma = 1.0;
  int unsharp_kernel = 5;

  // Version 2: dense stereo (dense_stereo.h) for the keypoints without a LightGlue stereo match. Needs a general
  // stereo pair (camera file: stereo_model 1).
  int dense_stereo = 0;
  int stereo_num_disparities = 64;   // multiple of 16; nearest depth = focal * baseline / this
  int stereo_block_size = 5;
  double stereo_focal_scale = 1.25;  // rectified focal length / cam0 focal length
  double stereo_min_disparity = 0.75;

  // Version 3: line segments on the keyframes (OpenCV FastLineDetector), for AirSLAM's point-line map: a line is
  // tied to the DISK keypoints that lie on it and is matched through their LightGlue matches.
  // 0: points only; 1: lines in the left image; 2: in both images (rectified pairs, for stereo lines)
  int lines = 0;
  int max_lines = 80;                // the longest ones are kept
  int line_canny_th1 = 50;
  int line_canny_th2 = 50;
  int line_merge = 1;                // merge collinear segments

  // Version 3: MixVPR place recognition and loop closures (loop_detector.h)
  int vpr = 0;
  std::string vpr_weights;           // empty: python/weights/mixvpr_resnet50_4096.ckpt, downloaded if missing
  int vpr_rotate_deg = 0;            // rotate the image upright before MixVPR (multiple of 90)
  int loop_top_k = 3;                // candidates per keyframe
  double loop_similarity = 0.35;     // cosine similarity of the MixVPR descriptors
  double loop_min_time_gap = 15.0;   // [s] between the two keyframes
  int loop_min_matches = 30;         // LightGlue matches that pass MAGSAC++
  int loop_min_pnp_inliers = 25;     // map points of the old keyframe that agree with the pose of the new one
  double loop_max_distance = 15.0;   // [m] between the two keyframes according to the loop

  void Load(const YAML::Node& node){
    if(!node) return;
    const std::string type = node["type"] ? node["type"].as<std::string>() : "tensorrt";
    if(type != "tensorrt" && type != "disk_lightglue"){
      std::cout << "frontend.type '" << type << "' is unknown (tensorrt, disk_lightglue)" << std::endl;
      exit(1);
    }
    enabled = (type == "disk_lightglue");
    if(node["python_dir"]) python_dir = node["python_dir"].as<std::string>();
    if(node["device"]) device = node["device"].as<std::string>();
    if(node["disk_weights"]) disk_weights = node["disk_weights"].as<std::string>();
    if(node["max_keypoints"]) max_keypoints = node["max_keypoints"].as<int>();
    if(node["detection_window"]) detection_window = node["detection_window"].as<int>();
    if(node["score_threshold"]) score_threshold = node["score_threshold"].as<float>();
    if(node["border"]) border = node["border"].as<int>();
    if(node["amp"]) amp = node["amp"].as<int>();
    if(node["lg_filter_threshold"]) lg_filter_threshold = node["lg_filter_threshold"].as<float>();
    if(node["lg_depth_confidence"]) lg_depth_confidence = node["lg_depth_confidence"].as<float>();
    if(node["lg_width_confidence"]) lg_width_confidence = node["lg_width_confidence"].as<float>();
    if(node["magsac_px_threshold"]) magsac_px_threshold = node["magsac_px_threshold"].as<double>();
    if(node["magsac_confidence"]) magsac_confidence = node["magsac_confidence"].as<double>();
    if(node["magsac_min_matches"]) magsac_min_matches = node["magsac_min_matches"].as<int>();
    if(node["clahe"]) clahe = node["clahe"].as<int>();
    if(node["clahe_clip_limit"]) clahe_clip_limit = node["clahe_clip_limit"].as<double>();
    if(node["clahe_grid"]) clahe_grid = node["clahe_grid"].as<int>();
    if(node["bilateral"]) bilateral = node["bilateral"].as<int>();
    if(node["noise_sigma_min"]) noise_sigma_min = node["noise_sigma_min"].as<double>();
    if(node["bilateral_kernel"]) bilateral_kernel = node["bilateral_kernel"].as<int>();
    if(node["sigma_color_gain"]) sigma_color_gain = node["sigma_color_gain"].as<double>();
    if(node["sigma_color_max"]) sigma_color_max = node["sigma_color_max"].as<double>();
    if(node["sigma_space"]) sigma_space = node["sigma_space"].as<double>();
    if(node["unsharp"]) unsharp = node["unsharp"].as<int>();
    if(node["unsharp_amount"]) unsharp_amount = node["unsharp_amount"].as<double>();
    if(node["unsharp_sigma"]) unsharp_sigma = node["unsharp_sigma"].as<double>();
    if(node["unsharp_kernel"]) unsharp_kernel = node["unsharp_kernel"].as<int>();
    if(node["dense_stereo"]) dense_stereo = node["dense_stereo"].as<int>();
    if(node["stereo_num_disparities"]) stereo_num_disparities = node["stereo_num_disparities"].as<int>();
    if(node["stereo_block_size"]) stereo_block_size = node["stereo_block_size"].as<int>();
    if(node["stereo_focal_scale"]) stereo_focal_scale = node["stereo_focal_scale"].as<double>();
    if(node["stereo_min_disparity"]) stereo_min_disparity = node["stereo_min_disparity"].as<double>();
    if(node["lines"]) lines = node["lines"].as<int>();
    if(node["max_lines"]) max_lines = node["max_lines"].as<int>();
    if(node["line_canny_th1"]) line_canny_th1 = node["line_canny_th1"].as<int>();
    if(node["line_canny_th2"]) line_canny_th2 = node["line_canny_th2"].as<int>();
    if(node["line_merge"]) line_merge = node["line_merge"].as<int>();
    if(node["vpr"]) vpr = node["vpr"].as<int>();
    if(node["vpr_weights"]) vpr_weights = node["vpr_weights"].as<std::string>();
    if(node["vpr_rotate_deg"]) vpr_rotate_deg = node["vpr_rotate_deg"].as<int>();
    if(node["loop_top_k"]) loop_top_k = node["loop_top_k"].as<int>();
    if(node["loop_similarity"]) loop_similarity = node["loop_similarity"].as<double>();
    if(node["loop_min_time_gap"]) loop_min_time_gap = node["loop_min_time_gap"].as<double>();
    if(node["loop_min_matches"]) loop_min_matches = node["loop_min_matches"].as<int>();
    if(node["loop_min_pnp_inliers"]) loop_min_pnp_inliers = node["loop_min_pnp_inliers"].as<int>();
    if(node["loop_max_distance"]) loop_max_distance = node["loop_max_distance"].as<double>();
  }
};

struct PLNetConfig{
  // enabled: DISK keypoints on every frame instead of SuperPoint / PLNet (points only, no lines and junctions)
  KorniaFrontendConfig kornia;

  std::string superpoint_onnx;
  std::string superpoint_engine;

  std::string plnet_onnx;
  std::string plnet_engine;

  // Keyframe features: 1 = PLNet (points + lines), 0 = SuperPoint (points only, no lines and junctions),
  // -1 (or missing) = PLNet if the TensorRT version supports it (>= 8.6), otherwise SuperPoint.
  int use_plnet = -1;
  // Normal frames: 1 = SuperPoint, 0 = the keyframe detector (PLNet when it is used).
  int use_superpoint;

  int max_keypoints;
  float keypoint_threshold;
  int remove_borders;
  // 1: sub-pixel keypoints (SuperPoint and PLNet points, not the lines): quadratic fit on the heat map before the
  // non-maximum suppression (model output scores_raw), descriptors sampled at the refined positions
  int subpixel = 1;
  // 1: keypoints from SuperPoint at the image size (cropped to a multiple of 8) on every frame, keyframes included
  // (PLNet then gives only the lines and junctions, at 512x512); 0: upstream, images stretched to 512x512. The
  // reprojection error thresholds (optimization) are in image pixels: with native keypoints they can be tighter.
  int native_points = 1;

  float line_threshold;
  float line_length_threshold;

  PLNetConfig() {}
  void Load(const YAML::Node& plnet_node){
    use_plnet = plnet_node["use_plnet"] ? plnet_node["use_plnet"].as<int>() : -1;
    use_superpoint = plnet_node["use_superpoint"].as<int>();

    max_keypoints = plnet_node["max_keypoints"].as<int>();
    keypoint_threshold = plnet_node["keypoint_threshold"].as<float>();
    remove_borders = plnet_node["remove_borders"].as<int>();
    subpixel = plnet_node["subpixel"] ? plnet_node["subpixel"].as<int>() : 1;
    native_points = plnet_node["native_points"] ? plnet_node["native_points"].as<int>() : 1;

    line_threshold = plnet_node["line_threshold"].as<float>();
    line_length_threshold = plnet_node["line_length_threshold"].as<float>();
  }

  void SetModelPath(std::string model_dir){
    superpoint_onnx = ConcatenateFolderAndFileName(model_dir, "superpoint_v1_sim_int32.onnx");
    superpoint_engine = ConcatenateFolderAndFileName(model_dir, "superpoint_v1_sim_int32.engine");
    plnet_onnx = ConcatenateFolderAndFileName(model_dir, "plnet.onnx");
    plnet_engine = ConcatenateFolderAndFileName(model_dir, "plnet.engine");
  }

};


struct SuperPointConfig {
  SuperPointConfig() {}
  void Load(const YAML::Node& superpoint_node){
    max_keypoints = superpoint_node["max_keypoints"].as<int>();
    keypoint_threshold = superpoint_node["keypoint_threshold"].as<float>();
    remove_borders = superpoint_node["remove_borders"].as<int>();
    dla_core = superpoint_node["dla_core"].as<int>();
    const YAML::Node superpoint_input_tensor_names_node = superpoint_node["input_tensor_names"];
    size_t superpoint_num_input_tensor_names = superpoint_input_tensor_names_node.size();
    for(size_t i = 0; i < superpoint_num_input_tensor_names; i++){
      input_tensor_names.push_back(superpoint_input_tensor_names_node[i].as<std::string>());
    }
    YAML::Node superpoint_output_tensor_names_node = superpoint_node["output_tensor_names"];
    size_t superpoint_num_output_tensor_names = superpoint_output_tensor_names_node.size();
    for(size_t i = 0; i < superpoint_num_output_tensor_names; i++){
      output_tensor_names.push_back(superpoint_output_tensor_names_node[i].as<std::string>());
    }
    onnx_file = superpoint_node["onnx_file"].as<std::string>();
    engine_file= superpoint_node["engine_file"].as<std::string>();
  }

  int max_keypoints;
  float keypoint_threshold;
  int remove_borders;
  int subpixel = 0;   // see PLNetConfig::subpixel
  int native_size = 0;   // 1: network input at the image size (cropped to a multiple of 8), else 512x512
  int dla_core;
  std::vector<std::string> input_tensor_names;
  std::vector<std::string> output_tensor_names;
  std::string onnx_file;
  std::string engine_file;
};

struct PointMatcherConfig {
  PointMatcherConfig() {}
  void Load(const YAML::Node& point_matcher_node){
    matcher = point_matcher_node["matcher"].as<int>();
    image_width = point_matcher_node["image_width"].as<int>();
    image_height = point_matcher_node["image_height"].as<int>();
    onnx_file = point_matcher_node["onnx_file"].as<std::string>();
    engine_file = point_matcher_node["engine_file"].as<std::string>();
  }

  int matcher;   // 0 lightglue (TensorRT), 1 superglue (TensorRT), 2 LightGlue for DISK from kornia + MAGSAC++
  KorniaFrontendConfig kornia;
  int image_width;
  int image_height;
  int dla_core;
  std::vector<std::string> input_tensor_names;
  std::vector<std::string> output_tensor_names;
  std::string onnx_file;
  std::string engine_file;
};

struct LineDetectorConfig{
  LineDetectorConfig() {}
  void Load(const YAML::Node& line_detector_node){
    length_threshold = line_detector_node["length_threshold"].as<int>();
    distance_threshold = line_detector_node["distance_threshold"].as<float>();
    canny_th1 = line_detector_node["canny_th1"].as<double>();
    canny_th2 = line_detector_node["canny_th2"].as<double>();
    canny_aperture_size = line_detector_node["canny_aperture_size"].as<int>();
    do_merge = line_detector_node["do_merge"].as<int>();
    angle_thr = line_detector_node["angle_thr"].as<float>();
    distance_thr = line_detector_node["distance_thr"].as<float>();
    ep_thr = line_detector_node["ep_thr"].as<float>();
  }

  int length_threshold;
  float distance_threshold;
  double canny_th1;
  double canny_th2;
  int canny_aperture_size;
  int do_merge;
  float angle_thr;
  float distance_thr;
  float ep_thr;
};

struct KeyframeConfig {
  KeyframeConfig() {}
  void Load(const YAML::Node& keyframe_node){
    min_init_stereo_feature = keyframe_node["min_init_stereo_feature"].as<int>();
    lost_num_match = keyframe_node["lost_num_match"].as<int>();
    min_num_match = keyframe_node["min_num_match"].as<int>();
    max_num_match = keyframe_node["max_num_match"].as<int>();
    tracking_point_rate = keyframe_node["tracking_point_rate"].as<float>();
    tracking_parallax_rate = keyframe_node["tracking_parallax_rate"].as<double>();
    min_stereo_feature = keyframe_node["min_stereo_feature"] ? keyframe_node["min_stereo_feature"].as<int>() : 10;
    lost_handling = keyframe_node["lost_handling"] ? keyframe_node["lost_handling"].as<int>() : 1;
    lost_motion_prior = keyframe_node["lost_motion_prior"] ? keyframe_node["lost_motion_prior"].as<int>() : 1;
    weak_retry = keyframe_node["weak_retry"] ? keyframe_node["weak_retry"].as<int>() : 1;
    max_speed = keyframe_node["max_speed"] ? keyframe_node["max_speed"].as<double>() : 0.0;
    gyro_rotation = keyframe_node["gyro_rotation"] ? keyframe_node["gyro_rotation"].as<int>() : 0;
  }

  int min_init_stereo_feature;
  // A frame becomes a keyframe only with at least this many stereo points (upstream: 10). 0 for camera pairs with a
  // small shared view, where most map points are triangulated from the motion.
  int min_stereo_feature = 10;
  int lost_num_match;
  int min_num_match;
  int max_num_match;
  float tracking_point_rate;
  double tracking_parallax_rate;
  // 1: a frame that loses tracking gets a motion-model pose (IMU preintegration, else constant velocity), and the
  // plausibility checks of the next frames refer to it; 0: upstream behaviour (the pose of the last tracked frame).
  int lost_handling;
  // 1 (needs lost_handling): a keyframe inserted while lost, with a constant-velocity / stationary pose, gets a weak
  // relative-pose prior to its previous keyframe in the local BA (sigma 0.1 m and 2 deg per second of gap)
  int lost_motion_prior;
  // 1: a frame with at most min_num_match pose inliers is optimized again with the point thresholds of the backend
  int weak_retry;
  // [m/s], 0: off. A frame whose pose is farther from the previous frame than this speed allows is treated as lost
  // and keeps the previous pose: a wrong IMU prediction cannot carry the trajectory away.
  double max_speed = 0.0;
  // 1: a frame that keeps the position of the previous frame (lost without a motion model, or stopped by max_speed)
  // still turns with the gyroscope: its rotation is the one of its keyframe times the integrated angular rate.
  // 0: it keeps the previous rotation too.
  int gyro_rotation = 0;
};

struct OptimizationConfig{
  OptimizationConfig() {}
  void Load(const YAML::Node& optimization_node){
    mono_point = optimization_node["mono_point"].as<double>();
    stereo_point = optimization_node["stereo_point"].as<double>();
    mono_line = optimization_node["mono_line"].as<double>();
    stereo_line = optimization_node["stereo_line"].as<double>();
    rate = optimization_node["rate"].as<double>();    
    if(optimization_node["window"]) window = std::max(optimization_node["window"].as<int>(), 2);
    if(optimization_node["marginalization"]) marginalization = optimization_node["marginalization"].as<int>();
    if(optimization_node["imu_refine"]) imu_refine = optimization_node["imu_refine"].as<int>();
    if(optimization_node["max_fixed_frames"]) max_fixed_frames = optimization_node["max_fixed_frames"].as<int>();
  }

  double mono_point;
  double stereo_point;
  double mono_line;
  double stereo_line;
  double rate;
  // backend only:
  int window = 10;   // keyframes of the local map optimization
  // With IMU. 1: the oldest keyframe of the window is free and has a prior from the keyframes that left the window;
  // 0: it is fixed
  int marginalization = 1;
  // With IMU. 1: gravity direction, biases and velocities are estimated again 5 s and 15 s after the initialization;
  // 2: followed by an optimization of all keyframes (blocks the tracking thread for up to about 0.7 s); 0: off
  int imu_refine = 1;
  // Keyframes outside the window that see points of the window take part with fixed poses. -1: all of them
  // (upstream), so the problem grows with the length of the tracks; n >= 0: the n that share most points.
  int max_fixed_frames = -1;
};

struct RosPublisherConfig{
  RosPublisherConfig() {}
  void Load(const YAML::Node& ros_publisher_node){
    feature = ros_publisher_node["feature"].as<int>();
    feature_topic = ros_publisher_node["feature_topic"].as<std::string>();   
    frame_pose = ros_publisher_node["frame_pose"].as<int>();
    frame_pose_topic = ros_publisher_node["frame_pose_topic"].as<std::string>();
    frame_odometry_topic = ros_publisher_node["frame_odometry_topic"].as<std::string>();
    keyframe = ros_publisher_node["keyframe"].as<int>();
    keyframe_topic = ros_publisher_node["keyframe_topic"].as<std::string>();
    path_topic = ros_publisher_node["path_topic"].as<std::string>();
    map = ros_publisher_node["map"].as<int>();
    map_topic = ros_publisher_node["map_topic"].as<std::string>();
    mapline = ros_publisher_node["mapline"].as<int>();
    mapline_topic = ros_publisher_node["mapline_topic"].as<std::string>();
    reloc = ros_publisher_node["reloc"].as<int>();
    reloc_topic = ros_publisher_node["reloc_topic"].as<std::string>();
  }

  int feature;
  std::string feature_topic;
  int frame_pose;
  std::string frame_pose_topic;
  std::string frame_odometry_topic;
  int keyframe;
  std::string keyframe_topic;
  std::string path_topic;
  int map;
  std::string map_topic;
  int mapline;
  std::string mapline_topic;
  int reloc;
  std::string reloc_topic;
};


struct VisualOdometryConfigs{
  std::string dataroot;
  std::string camera_config_path;
  std::string model_dir;
  std::string saving_dir;
  int max_frames = 0;   // dataset runs: stop after this many images (0: all)

  PLNetConfig plnet_config;
  SuperPointConfig superpoint_config;
  PointMatcherConfig point_matcher_config;
  LineDetectorConfig line_detector_config;
  KeyframeConfig keyframe_config;
  OptimizationConfig tracking_optimization_config;
  OptimizationConfig backend_optimization_config;
  RosPublisherConfig ros_publisher_config;

  VisualOdometryConfigs() {}

  VisualOdometryConfigs(const std::string& config_file_, const std::string& model_dir_){
    model_dir = model_dir_;

    std::cout << "config_file = " << config_file_ << std::endl;
    if(!FileExists(config_file_)){
      std::cout << "config file: " << config_file_ << " doesn't exist" << std::endl;
      return;
    }
    YAML::Node file_node = YAML::LoadFile(config_file_);

    plnet_config.Load(file_node["plnet"]);
    plnet_config.SetModelPath(model_dir);

    point_matcher_config.Load(file_node["point_matcher"]);
    point_matcher_config.onnx_file = ConcatenateFolderAndFileName(model_dir, point_matcher_config.onnx_file);
    point_matcher_config.engine_file = ConcatenateFolderAndFileName(model_dir, point_matcher_config.engine_file);

    // one front end for detection and matching: DISK descriptors are matched by the LightGlue trained for them
    KorniaFrontendConfig kornia_config;
    kornia_config.Load(file_node["frontend"]);
    if(kornia_config.enabled || point_matcher_config.matcher == 2){
      kornia_config.enabled = true;
      point_matcher_config.matcher = 2;
    }
    plnet_config.kornia = kornia_config;
    point_matcher_config.kornia = kornia_config;

    keyframe_config.Load(file_node["keyframe"]);
    tracking_optimization_config.Load(file_node["optimization"]["tracking"]);
    backend_optimization_config.Load(file_node["optimization"]["backend"]);
    ros_publisher_config.Load(file_node["ros_publisher"]);
  }
};

struct MapRefinementConfigs{
  PointMatcherConfig point_matcher_config;
  OptimizationConfig map_optimization_config;
  RosPublisherConfig ros_publisher_config;

  MapRefinementConfigs() {}

  MapRefinementConfigs(const std::string& config_file_, const std::string& model_dir_){
    std::cout << "config_file = " << config_file_ << std::endl;
    if(!FileExists(config_file_)){
      std::cout << "config file: " << config_file_ << " doesn't exist" << std::endl;
      return;
    }
    YAML::Node file_node = YAML::LoadFile(config_file_);

    point_matcher_config.Load(file_node["point_matcher"]);
    point_matcher_config.onnx_file = ConcatenateFolderAndFileName(model_dir_, point_matcher_config.onnx_file);
    point_matcher_config.engine_file = ConcatenateFolderAndFileName(model_dir_, point_matcher_config.engine_file);
    map_optimization_config.Load(file_node["optimization"]);
    ros_publisher_config.Load(file_node["ros_publisher"]);
  }
};

struct RelocalizationConfigs{
  std::string dataroot;
  std::string camera_config_path;
  std::string model_dir;
  std::string saving_dir;

  int min_inlier;
  int pose_refinement;
  PLNetConfig plnet_config;
  PointMatcherConfig point_matcher_config;
  OptimizationConfig pose_estimation_config;
  RosPublisherConfig ros_publisher_config;

  RelocalizationConfigs() {}

  RelocalizationConfigs(const std::string& config_file_, const std::string& model_dir_){
    model_dir = model_dir_;

    std::cout << "config_file = " << config_file_ << std::endl;
    if(!FileExists(config_file_)){
      std::cout << "config file: " << config_file_ << " doesn't exist" << std::endl;
      return;
    }

    YAML::Node file_node = YAML::LoadFile(config_file_);

    min_inlier = file_node["min_inlier_num"].as<int>();
    pose_refinement = file_node["pose_refinement"].as<int>();

    plnet_config.Load(file_node["plnet"]);
    plnet_config.SetModelPath(model_dir);

    point_matcher_config.Load(file_node["point_matcher"]);
    point_matcher_config.onnx_file = ConcatenateFolderAndFileName(model_dir, point_matcher_config.onnx_file);
    point_matcher_config.engine_file = ConcatenateFolderAndFileName(model_dir, point_matcher_config.engine_file);

    pose_estimation_config.Load(file_node["pose_estimation"]);
    ros_publisher_config.Load(file_node["ros_publisher"]);
  }
};


#endif  // READ_CONFIGS_H_
