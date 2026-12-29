// Replaces vins_estimator/src/utility/visualization.h in the build copy
// (build.sh copies it there). The original publishes ROS topics; this one
// declares the same functions the estimator calls and keeps the latest
// odometry in memory for the runner. See visualization.cpp next to it.
#pragma once

#include <ros/ros.h>
#include <std_msgs/Header.h>
#include <eigen3/Eigen/Dense>
#include <opencv2/opencv.hpp>

#include "../estimator/estimator.h"
#include "../estimator/parameters.h"

namespace kosha_vins {

// What the original pubOdometry() writes to its result file: the newest state
// of the window, Ps[WINDOW_SIZE] and Rs[WINDOW_SIZE] (pose of the IMU in the
// world frame when the IMU is used), at the time stamp of the image.
struct LatestOdometry {
  long count = 0;      // number of pubOdometry() calls with an initialized estimator
  double stamp = 0.0;  // header.stamp.toSec() of the last one
  Eigen::Vector3d P = Eigen::Vector3d::Zero();
  Eigen::Quaterniond Q = Eigen::Quaterniond::Identity();
  Eigen::Vector3d V = Eigen::Vector3d::Zero();
};

LatestOdometry &latestOdometry();

}  // namespace kosha_vins

void pubLatestOdometry(const Eigen::Vector3d &P, const Eigen::Quaterniond &Q, const Eigen::Vector3d &V, double t);

void pubTrackImage(const cv::Mat &imgTrack, const double t);

void printStatistics(const Estimator &estimator, double t);

void pubOdometry(const Estimator &estimator, const std_msgs::Header &header);

void pubKeyPoses(const Estimator &estimator, const std_msgs::Header &header);

void pubCameraPose(const Estimator &estimator, const std_msgs::Header &header);

void pubPointCloud(const Estimator &estimator, const std_msgs::Header &header);

void pubTF(const Estimator &estimator, const std_msgs::Header &header);

void pubKeyframe(const Estimator &estimator);
