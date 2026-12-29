// Replaces vins_estimator/src/utility/visualization.cpp in the build copy.
// Every function the estimator calls exists; only pubOdometry() does
// something: it records the pose the original writes to its result file.

#include "visualization.h"

namespace kosha_vins {

LatestOdometry &latestOdometry()
{
    static LatestOdometry latest;
    return latest;
}

}  // namespace kosha_vins

void pubLatestOdometry(const Eigen::Vector3d &, const Eigen::Quaterniond &, const Eigen::Vector3d &, double)
{
}

void pubTrackImage(const cv::Mat &, const double)
{
}

void printStatistics(const Estimator &, double)
{
}

void pubOdometry(const Estimator &estimator, const std_msgs::Header &header)
{
    if (estimator.solver_flag != Estimator::SolverFlag::NON_LINEAR)
        return;
    kosha_vins::LatestOdometry &latest = kosha_vins::latestOdometry();
    latest.count++;
    latest.stamp = header.stamp.toSec();
    latest.P = estimator.Ps[WINDOW_SIZE];
    latest.Q = Eigen::Quaterniond(estimator.Rs[WINDOW_SIZE]);
    latest.V = estimator.Vs[WINDOW_SIZE];
}

void pubKeyPoses(const Estimator &, const std_msgs::Header &)
{
}

void pubCameraPose(const Estimator &, const std_msgs::Header &)
{
}

void pubPointCloud(const Estimator &, const std_msgs::Header &)
{
}

void pubTF(const Estimator &, const std_msgs::Header &)
{
}

void pubKeyframe(const Estimator &)
{
}
