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

#include <cmath>
#include <chrono>
#include <algorithm>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>

#include <Eigen/Geometry>

#ifdef RVIO_WITH_ROS
#include <boost/thread.hpp>

#include <ros/package.h>
#include <nav_msgs/Path.h>
#include <nav_msgs/Odometry.h>
#include <geometry_msgs/PoseStamped.h>
#include <geometry_msgs/TransformStamped.h>
#endif

#include "System.h"
#include "../util/Numerics.h"


namespace RVIO
{

#ifdef RVIO_WITH_ROS
nav_msgs::Path path;
#endif

std::ofstream fPoseResults;
std::ofstream fTimeResults;


#ifdef RVIO_WITH_ROS
System::System(const std::string& strSettingsFile)
#else
System::System(const std::string& strSettingsFile, const std::string& strTracksFile, const std::string& strOutputDir)
#endif
{
    // Output welcome message
    std::cout << "\n" <<
    "R-VIO: Robocentric visual-inertial odometry" << "\n" << "\n"
    "Copyright (C) 2019 Zheng Huai and Guoquan Huang" << "\n" <<
    "Robot Perception and Navigation Group, University of Delaware." << "\n" << "\n";

    // Read settings file
    cv::FileStorage fsSettings(strSettingsFile, cv::FileStorage::READ);
    if (!fsSettings.isOpened())
    {
       ROS_ERROR("Failed to open settings file at: %s", strSettingsFile.c_str());
       exit(-1);
    }

    mnImuRate = fsSettings["IMU.dps"];

    msigmaGyroNoise = fsSettings["IMU.sigma_g"];
    msigmaGyroBias = fsSettings["IMU.sigma_wg"];
    msigmaAccelNoise = fsSettings["IMU.sigma_a"];
    msigmaAccelBias = fsSettings["IMU.sigma_wa"];

    mnGravity = fsSettings["IMU.nG"];

    mnCamTimeOffset = fsSettings["Camera.nTimeOffset"];

    const int nMaxTrackingLength = fsSettings["Tracker.nMaxTrackingLength"];
    mnSlidingWindowSize = nMaxTrackingLength-1;

    const int nMinTrackingLength = fsSettings["Tracker.nMinTrackingLength"];
    mnMinCloneStates = nMinTrackingLength-1;

    const int bEnableAlignment = fsSettings["INI.EnableAlignment"];
    mbEnableAlignment = bEnableAlignment;

    const int bRecordOutputs = fsSettings["INI.RecordOutputs"];
    mbRecordOutputs = bRecordOutputs;

#ifdef RVIO_WITH_ROS
    if (mbRecordOutputs)
    {
        std::string pkg_path = ros::package::getPath("rvio");
        fPoseResults.open(pkg_path+"/stamped_pose_ests.dat", std::ofstream::out);
        fTimeResults.open(pkg_path+"/time_cost.dat", std::ofstream::out);
    }
#else
    // The results are always recorded here.
    mbRecordOutputs = true;

    fPoseResults.open((strOutputDir+"/estimate.txt").c_str(), std::ofstream::out);
    fTimeResults.open((strOutputDir+"/states.csv").c_str(), std::ofstream::out);
    if (!fPoseResults.is_open() || !fTimeResults.is_open())
    {
        ROS_ERROR("Failed to open the output files in: %s", strOutputDir.c_str());
        exit(-1);
    }

    fTimeResults << "timestamp_ns,px,py,pz,qx,qy,qz,qw,vx,vy,vz,bgx,bgy,bgz,bax,bay,baz,"
                 << "observed,tracked,new,lost,for_update,used,front_ms,filter_ms\n";

    mbHasDiverged = false;
    mnPoses = 0;
    mLastPosition.setZero();
#endif

    mnThresholdAngle = fsSettings["INI.nThresholdAngle"];
    mnThresholdDispl = fsSettings["INI.nThresholdDispl"];

    // Optional (0 if absent)
    mnInitVelSigma = fsSettings["INI.nSigmaVel"];
    mnInitGravitySigma = fsSettings["INI.nSigmaGravity"];

    mbIsMoving = false;
    mbIsReady = false;

    mpInputBuffer = new InputBuffer();
#ifdef RVIO_WITH_ROS
    mpTracker = new Tracker(fsSettings);
#else
    mpTracker = new TrackReader(fsSettings);
    if (!mpTracker->Load(strTracksFile))
        exit(-1);
#endif
    mpUpdater = new Updater(fsSettings);
    mpPreIntegrator = new PreIntegrator(fsSettings);

#ifdef RVIO_WITH_ROS
    mPathPub = mSystemNode.advertise<nav_msgs::Path>("/rvio/trajectory", 1);
    mOdomPub = mSystemNode.advertise<nav_msgs::Odometry>("/rvio/odometry", 1);
#endif
}


System::~System()
{
    delete mpTracker;
    delete mpUpdater;
    delete mpInputBuffer;
    delete mpPreIntegrator;
}


void System::initialize(const Eigen::Vector3d& w, const Eigen::Vector3d& a,
                        const int nImuData, const bool bEnableAlignment)
{
    Eigen::Vector3d g = a;
    g.normalize();

    Eigen::Matrix3d R = Eigen::Matrix3d::Identity();
    if (bEnableAlignment)
    {
        // i. Align z-axis with gravity
        Eigen::Vector3d zv = g;

        // ii. Make x-axis perpendicular to z-axis
        Eigen::Vector3d ex = Eigen::Vector3d(1,0,0);
        Eigen::Vector3d xv = ex-zv*zv.transpose()*ex;
        xv.normalize();

        // iii. Get y-axis
        Eigen::Vector3d yv = SkewSymm(zv)*xv;
        yv.normalize();

        // iv. The orientation of {G} in {R0}
        Eigen::Matrix3d tempR;
        tempR << xv, yv, zv;
        R = tempR;
    }

    xkk.setZero(26,1);
    xkk.block(0,0,4,1) = RotToQuat(R);
    xkk.block(7,0,3,1) = g;

    if (nImuData>1)
    {
        xkk.block(20,0,3,1) = w; // bg
        xkk.block(23,0,3,1) = a-mnGravity*g; // ba
    }

    double dt = 1./mnImuRate;

    Pkk.setZero(24,24);
    Pkk(0,0) = pow(1e-3,2); // qG
    Pkk(1,1) = pow(1e-3,2);
    Pkk(2,2) = pow(1e-3,2);
    Pkk(3,3) = pow(1e-3,2); // pG
    Pkk(4,4) = pow(1e-3,2);
    Pkk(5,5) = pow(1e-3,2);
    Pkk(6,6) = nImuData*dt*pow(msigmaAccelNoise,2); // g
    Pkk(7,7) = nImuData*dt*pow(msigmaAccelNoise,2);
    Pkk(8,8) = nImuData*dt*pow(msigmaAccelNoise,2);
    Pkk(18,18) = nImuData*dt*pow(msigmaGyroBias,2); // bg
    Pkk(19,19) = nImuData*dt*pow(msigmaGyroBias,2);
    Pkk(20,20) = nImuData*dt*pow(msigmaGyroBias,2);
    Pkk(21,21) = nImuData*dt*pow(msigmaAccelBias,2); // ba
    Pkk(22,22) = nImuData*dt*pow(msigmaAccelBias,2);
    Pkk(23,23) = nImuData*dt*pow(msigmaAccelBias,2);

    // A start in motion: the velocity is not zero and the mean acceleration
    // is not the gravity alone.
    if (mnInitGravitySigma>0)
    {
        for (int i=6; i<9; ++i)
            Pkk(i,i) = std::max(Pkk(i,i), pow(mnInitGravitySigma,2));
    }
    if (mnInitVelSigma>0)
    {
        for (int i=15; i<18; ++i)
            Pkk(i,i) = pow(mnInitVelSigma,2);
    }

#ifndef RVIO_WITH_ROS
    std::cout << "Initialized with " << nImuData << " IMU sample(s)"
              << (nImuData>1 ? " taken at rest" : " (in motion from the start: no bias estimate)") << "\n"
              << "  gravity direction in the IMU frame: " << g.transpose() << "\n"
              << "  mean acceleration norm [m/s^2]: " << a.norm() << "\n"
              << "  gyroscope bias [rad/s]: " << Eigen::Vector3d(xkk.block(20,0,3,1)).transpose() << "\n"
              << "  accelerometer bias [m/s^2]: " << Eigen::Vector3d(xkk.block(23,0,3,1)).transpose() << std::endl;
#endif
}


void System::MonoVIO()
{
    static int nCloneStates = 0;
    static int nImageCountAfterInit = 0;

    std::pair<ImageData*, std::list<ImuData*> > pMeasurements;
    if (!mpInputBuffer->GetMeasurements(mnCamTimeOffset, pMeasurements))
        return;

    /* Initialization */
    if (!mbIsReady)
    {
        static Eigen::Vector3d wm = Eigen::Vector3d::Zero();
        static Eigen::Vector3d am = Eigen::Vector3d::Zero();
        static int nImuDataCount = 0;

        if (!mbIsMoving)
        {
            Eigen::Vector3d ang;
            Eigen::Vector3d vel;
            Eigen::Vector3d displ;
            ang.setZero();
            vel.setZero();
            displ.setZero();

            for (std::list<ImuData*>::const_iterator lit=pMeasurements.second.begin();
                 lit!=pMeasurements.second.end(); ++lit)
            {
                Eigen::Vector3d w = (*lit)->AngularVel;
                Eigen::Vector3d a = (*lit)->LinearAccel;
                double dt = (*lit)->TimeInterval;

                a -= mnGravity*a/a.norm();

                ang += dt*w;
                vel += dt*a;
                displ += dt*vel+.5*pow(dt,2)*a;
            }

            // If the change is larger than the threshold
            if (ang.norm()>mnThresholdAngle || displ.norm()>mnThresholdDispl)
                mbIsMoving = true;
        }

        while (!pMeasurements.second.empty())
        {
            if (!mbIsMoving)
            {
                wm += (pMeasurements.second.front())->AngularVel;
                am += (pMeasurements.second.front())->LinearAccel;
                pMeasurements.second.pop_front();
                nImuDataCount++;
            }
            else
            {
                if (nImuDataCount==0)
                {
                    wm = (pMeasurements.second.front())->AngularVel;
                    am = (pMeasurements.second.front())->LinearAccel;
                    nImuDataCount = 1;
                }
                else
                {
                    wm = wm/nImuDataCount;
                    am = am/nImuDataCount;
                }

                initialize(wm, am, nImuDataCount, mbEnableAlignment);

                mbIsReady = true;
                break;
            }
        }

        if (!mbIsReady)
            return;
    }

    nImageCountAfterInit++;

    std::chrono::steady_clock::time_point t1, t2, t3;

    t1 = std::chrono::steady_clock::now();

    /* Visual tracking */
#ifdef RVIO_WITH_ROS
    mpTracker->track(pMeasurements.first->Image, pMeasurements.second);
#else
    mpTracker->track(pMeasurements.first->Timestamp);
#endif

    t2 = std::chrono::steady_clock::now();

    /* Propagation */
    mpPreIntegrator->propagate(xkk, Pkk, pMeasurements.second);

    /* Update */
    if (nCloneStates>mnMinCloneStates)
    {
        mpUpdater->update(mpPreIntegrator->xk1k, mpPreIntegrator->Pk1k, mpTracker->mvFeatTypesForUpdate, mpTracker->mvlFeatMeasForUpdate);

        xkk = mpUpdater->xk1k1;
        Pkk = mpUpdater->Pk1k1;
    }
    else
    {
        mpUpdater->mnGoodFeats = 0;

        xkk = mpPreIntegrator->xk1k;
        Pkk = mpPreIntegrator->Pk1k;
    }

    /* State augmentation */
    if (nImageCountAfterInit>1)
    {
        if (nCloneStates<mnSlidingWindowSize)
        {
            // xkk
            Eigen::MatrixXd tempx(26+7*(nCloneStates+1),1);
            tempx << xkk, xkk.block(10,0,7,1);
            xkk = tempx;

            // Pkk
            Eigen::MatrixXd J(24+6*(nCloneStates+1),24+6*nCloneStates);
            J.setZero();
            J.block(0,0,24+6*nCloneStates,24+6*nCloneStates).setIdentity();
            J.block(24+6*nCloneStates,9,3,3).setIdentity();
            J.block(24+6*nCloneStates+3,12,3,3).setIdentity();

            Eigen::MatrixXd tempP = J*Pkk*(J.transpose());
            tempP = .5*(tempP+tempP.transpose());
            Pkk = tempP;

            nCloneStates++;
        }
        else
        {
            // xkk
            Eigen::MatrixXd tempx(26+7*mnSlidingWindowSize,1);
            tempx << xkk.block(0,0,26,1), xkk.block(26+7,0,7*(mnSlidingWindowSize-1),1), xkk.block(10,0,7,1);
            xkk = tempx;

            // Pkk
            Eigen::MatrixXd J(24+6*(mnSlidingWindowSize+1),24+6*mnSlidingWindowSize);
            J.setZero();
            J.block(0,0,24+6*mnSlidingWindowSize,24+6*mnSlidingWindowSize).setIdentity();
            J.block(24+6*mnSlidingWindowSize,9,3,3).setIdentity();
            J.block(24+6*mnSlidingWindowSize+3,12,3,3).setIdentity();

            Eigen::MatrixXd tempP = J*Pkk*(J.transpose());
            tempP = .5*(tempP+tempP.transpose());
            Pkk.block(0,0,24,24) = tempP.block(0,0,24,24);
            Pkk.block(0,24,24,6*mnSlidingWindowSize) = tempP.block(0,24+6,24,6*mnSlidingWindowSize);
            Pkk.block(24,0,6*mnSlidingWindowSize,24) = tempP.block(24+6,0,6*mnSlidingWindowSize,24);
            Pkk.block(24,24,6*mnSlidingWindowSize,6*mnSlidingWindowSize) = tempP.block(24+6,24+6,6*mnSlidingWindowSize,6*mnSlidingWindowSize);
        }
    }

    /* Composition */
    Eigen::Vector4d qG = xkk.block(0,0,4,1);
    Eigen::Vector3d pG = xkk.block(4,0,3,1);
    Eigen::Vector3d gk = xkk.block(7,0,3,1);
    Eigen::Vector4d qk = xkk.block(10,0,4,1);
    Eigen::Vector3d pk = xkk.block(14,0,3,1);
    Eigen::Vector3d vk = xkk.block(17,0,3,1);

    Eigen::Matrix3d RG = QuatToRot(qG);
    Eigen::Matrix3d Rk = QuatToRot(qk);

    gk = Rk*gk;
    gk.normalize();

    Eigen::Vector4d qkG = QuatMul(qk,qG);
    Eigen::Vector3d pkG = Rk*(pG-pk);
    Eigen::Vector3d pGk = RG.transpose()*(pk-pG);

    // Pk
    Eigen::Matrix<double,24,24> Vk;
    Vk.setZero();
    Vk.block(0,0,3,3) = Rk;
    Vk.block(0,9,3,3).setIdentity();
    Vk.block(3,3,3,3) = Rk;
    Vk.block(3,9,3,3) = SkewSymm(pkG);
    Vk.block(3,12,3,3) = -Rk;
    Vk.block(6,6,3,3) = Rk;
    Vk.block(6,9,3,3) = SkewSymm(gk);
    Vk.block(15,15,9,9).setIdentity();

    Pkk.block(0,0,24,24) = Vk*Pkk.block(0,0,24,24)*(Vk.transpose());
    Pkk.block(0,24,24,6*nCloneStates) = Vk*Pkk.block(0,24,24,6*nCloneStates);
    Pkk.block(24,0,6*nCloneStates,24) = Pkk.block(0,24,24,6*nCloneStates).transpose();
    Pkk = .5*(Pkk+Pkk.transpose());

    // xk
    xkk.block(0,0,4,1) = qkG;
    xkk.block(4,0,3,1) = pkG;
    xkk.block(7,0,3,1) = gk;
    xkk.block(10,0,4,1) = Eigen::Vector4d(0,0,0,1);
    xkk.block(14,0,3,1) = Eigen::Vector3d(0,0,0);

    t3 = std::chrono::steady_clock::now();

    const double nFrontMs = std::chrono::duration<double,std::milli>(t2-t1).count();
    const double nFilterMs = std::chrono::duration<double,std::milli>(t3-t2).count();

#ifdef RVIO_WITH_ROS
    if (mbRecordOutputs)
    {
        fPoseResults << std::setprecision(19) << pMeasurements.first->Timestamp << " "
                     << pGk(0) << " " << pGk(1) << " " << pGk(2) << " "
                     << qkG(0) << " " << qkG(1) << " " << qkG(2) << " " << qkG(3) << "\n";
        fPoseResults.flush();

        fTimeResults << nImageCountAfterInit << std::setprecision(19) << " "
                     << nFrontMs << " "
                     << nFilterMs << "\n";
        fTimeResults.flush();
    }
#else
    if (!xkk.allFinite() || !Pkk.allFinite() || pGk.norm()>1e6)
    {
        if (!mbHasDiverged)
            std::cerr << "The state is not finite any more (image " << nImageCountAfterInit
                      << " after the initialization): the filter has diverged." << std::endl;
        mbHasDiverged = true;
        return;
    }

    // Orientation of the IMU in the world frame {G} as a Hamilton quaternion.
    // qkG is the JPL quaternion of the rotation from {G} to the IMU frame.
    const Eigen::Matrix3d RGk = QuatToRot(qkG).transpose();
    Eigen::Quaterniond qGk(RGk);
    qGk.normalize();

    long long nTimestampNs = mpTracker->mnLastTimestampNs;
    if (nTimestampNs<0)
        nTimestampNs = std::llround(1e9*pMeasurements.first->Timestamp);

    fPoseResults << nTimestampNs << std::setprecision(9) << std::fixed << " "
                 << pGk(0) << " " << pGk(1) << " " << pGk(2) << " "
                 << qGk.x() << " " << qGk.y() << " " << qGk.z() << " " << qGk.w() << "\n";
    fPoseResults.flush();

    fTimeResults << nTimestampNs << std::setprecision(9) << std::fixed;
    fTimeResults << "," << pGk(0) << "," << pGk(1) << "," << pGk(2)
                 << "," << qGk.x() << "," << qGk.y() << "," << qGk.z() << "," << qGk.w();
    for (int i=17; i<26; ++i)
        fTimeResults << "," << xkk(i); // vk (in the IMU frame), bg, ba
    fTimeResults << "," << mpTracker->mnObserved << "," << mpTracker->mnTracked
                 << "," << mpTracker->mnNew << "," << mpTracker->mnLost
                 << "," << mpTracker->mvFeatTypesForUpdate.size() << "," << mpUpdater->mnGoodFeats
                 << std::setprecision(3) << "," << nFrontMs << "," << nFilterMs << "\n";
    fTimeResults.flush();

    mnPoses++;
    mLastPosition = pGk;
#endif

    ROS_INFO("qkG: %5f, %5f, %5f, %5f", qkG(0), qkG(1), qkG(2), qkG(3));
    ROS_INFO("pGk: %5f, %5f, %5f\n", pGk(0), pGk(1), pGk(2));


#ifdef RVIO_WITH_ROS
    /* Interact with ROS rviz */
    // Broadcast tf message
    geometry_msgs::TransformStamped transformStamped;
    transformStamped.header.stamp = ros::Time::now();
    transformStamped.header.frame_id = "world";
    transformStamped.child_frame_id = "imu";
    transformStamped.transform.translation.x = pGk(0);
    transformStamped.transform.translation.y = pGk(1);
    transformStamped.transform.translation.z = pGk(2);
    transformStamped.transform.rotation.x = qkG(0);
    transformStamped.transform.rotation.y = qkG(1);
    transformStamped.transform.rotation.z = qkG(2);
    transformStamped.transform.rotation.w = qkG(3);

    mTfPub.sendTransform(transformStamped);

    // Broadcast odometry message
    nav_msgs::Odometry odom;
    odom.header.stamp = ros::Time::now();
    odom.header.frame_id = "world";
    odom.pose.pose.position.x = pGk(0);
    odom.pose.pose.position.y = pGk(1);
    odom.pose.pose.position.z = pGk(2);
    odom.pose.pose.orientation.x = qkG(0);
    odom.pose.pose.orientation.y = qkG(1);
    odom.pose.pose.orientation.z = qkG(2);
    odom.pose.pose.orientation.w = qkG(3);
    odom.child_frame_id = "imu";
    odom.twist.twist.linear.x = vk(0);
    odom.twist.twist.linear.y = vk(1);
    odom.twist.twist.linear.z = vk(2);

    mOdomPub.publish(odom);

    // Visualize the trajectory
    geometry_msgs::PoseStamped pose;
    pose.header.frame_id = "world";
    pose.pose.position.x = pGk(0);
    pose.pose.position.y = pGk(1);
    pose.pose.position.z = pGk(2);
    pose.pose.orientation.x = qkG(0);
    pose.pose.orientation.y = qkG(1);
    pose.pose.orientation.z = qkG(2);
    pose.pose.orientation.w = qkG(3);

    path.header.frame_id = "world";
    path.poses.push_back(pose);

    mPathPub.publish(path);

    usleep(1000);
#endif
}

} //namespace RVIO
