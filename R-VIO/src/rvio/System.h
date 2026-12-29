/**
* This file is part of R-VIO.
*
* Copyright (C) 2019 Zheng Huai <zhuai@udel.edu> and Guoquan Huang <ghuang@udel.edu>
* For more information see <http://github.com/rpng/R-VIO> 
*
* R-VIO is free software: you can redistribute it and/or modify
* it under the terms of the GNU General Public License as published by
* the Free Software Foundation, either version 3 of the License, or
* (at your option) any later version.
*
* R-VIO is distributed in the hope that it will be useful,
* but WITHOUT ANY WARRANTY; without even the implied warranty of
* MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
* GNU General Public License for more details.
*
* You should have received a copy of the GNU General Public License
* along with R-VIO. If not, see <http://www.gnu.org/licenses/>.
*/

#ifndef SYSTEM_H
#define SYSTEM_H

#include <string>
#include <vector>

#include <Eigen/Core>

#include <opencv2/core/core.hpp>

#include "RosCompat.h"

#ifdef RVIO_WITH_ROS
#include <tf/transform_broadcaster.h>

#include "Tracker.h"
#else
#include "TrackReader.h"
#endif

#include "Updater.h"
#include "InputBuffer.h"
#include "PreIntegrator.h"


namespace RVIO
{

class System
{
public:

#ifdef RVIO_WITH_ROS
    System(const std::string& strSettingsFile);
#else
    /**
     * Without ROS: the features come from @p strTracksFile (see TrackReader.h)
     * and the results go to @p strOutputDir:
     *  estimate.txt  "timestamp [ns] px py pz qx qy qz qw", pose of the IMU in
     *                the gravity-aligned world frame (Hamilton quaternion)
     *  states.csv    the same with velocity, biases, feature counts and timing
     */
    System(const std::string& strSettingsFile, const std::string& strTracksFile, const std::string& strOutputDir);
#endif

    ~System();

    void PushImuData(ImuData* data) {mpInputBuffer->PushImuData(data);}
    void PushImageData(ImageData* pData) {mpInputBuffer->PushImageData(pData);}

    void initialize(const Eigen::Vector3d& w, const Eigen::Vector3d& a, const int nImuData, const bool bEnableAlignment);

    void MonoVIO();

#ifndef RVIO_WITH_ROS
    // Timestamps [ns] of the frames in the tracks file
    const std::vector<long long>& FrameTimestamps() const {return mpTracker->FrameTimestamps();}

    // Images without a frame in the tracks file
    int NumMissingFrames() const {return mpTracker->mnMissingFrames;}

    bool IsReady() const {return mbIsReady;}

    // The state is not finite any more: the filter cannot go on.
    bool HasDiverged() const {return mbHasDiverged;}

    // Poses written to estimate.txt
    int NumPoses() const {return mnPoses;}

    // Position of the last pose
    Eigen::Vector3d LastPosition() const {return mLastPosition;}
#endif

    EIGEN_MAKE_ALIGNED_OPERATOR_NEW

private:

    double mnImuRate;
    double mnCamTimeOffset;

    int mnSlidingWindowSize;
    int mnMinCloneStates;

    bool mbEnableAlignment;
    bool mbRecordOutputs;

    bool mbIsMoving;
    bool mbIsReady;

    double mnThresholdAngle;
    double mnThresholdDispl;

    // Initial standard deviations of the velocity [m/s] and of the gravity
    // direction (optional settings INI.nSigmaVel, INI.nSigmaGravity).
    // 0: as in the original code, which assumes a start at rest.
    double mnInitVelSigma;
    double mnInitGravitySigma;

    // Gravity
    double mnGravity;

    // Sigma{g,wg,a,wa}
    double msigmaGyroNoise;
    double msigmaGyroBias;
    double msigmaAccelNoise;
    double msigmaAccelBias;

    // State and covariance
    Eigen::VectorXd xkk;
    Eigen::MatrixXd Pkk;

    // Handlers
#ifdef RVIO_WITH_ROS
    Tracker* mpTracker;
#else
    TrackReader* mpTracker;

    bool mbHasDiverged;
    int mnPoses;
    Eigen::Vector3d mLastPosition;
#endif
    Updater* mpUpdater;
    InputBuffer* mpInputBuffer;
    PreIntegrator* mpPreIntegrator;

#ifdef RVIO_WITH_ROS
    // Interact with rviz
    ros::NodeHandle mSystemNode;
    ros::Publisher mPathPub;
    ros::Publisher mOdomPub;
    tf::TransformBroadcaster mTfPub;
#endif
};

} // namespace RVIO

#endif
