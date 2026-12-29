/**
* This file is part of the Kosha additions to R-VIO (see kosha/README.md).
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
* R-VIO without ROS, on recorded data:
*
*   rvio_offline <settings.yaml> <imu data.csv> <tracks.txt> <output folder>
*
*   settings.yaml  as config/rvio_euroc.yaml
*   imu data.csv   ASL format: timestamp [ns], w_x, w_y, w_z [rad/s], a_x, a_y, a_z [m/s^2]
*   tracks.txt     features of every image (see src/rvio/TrackReader.h)
*
* The images themselves are not needed: the visual front end ran before and
* wrote tracks.txt. Writes estimate.txt and states.csv to the output folder.
*
* Exit code: 0 success, 1 bad input, 2 the filter diverged, 3 no pose was estimated.
*/

#include <cstdio>
#include <string>
#include <vector>
#include <fstream>
#include <iostream>
#include <algorithm>

#include <Eigen/Core>

#include <opencv2/core/core.hpp>

#include "rvio/System.h"


struct ImuSample
{
    long long Timestamp; // [ns]
    double w[3];
    double a[3];
};


static bool ReadImu(const std::string& strFile, std::vector<ImuSample>& vImu)
{
    std::ifstream fImu(strFile.c_str());
    if (!fImu.is_open())
    {
        std::cerr << "Failed to open IMU file at: " << strFile << std::endl;
        return false;
    }

    std::string strLine;
    long nSkipped = 0;
    while (std::getline(fImu, strLine))
    {
        // Header or empty line
        if (strLine.empty() || strLine[0]<'0' || strLine[0]>'9')
            continue;

        std::replace(strLine.begin(), strLine.end(), ',', ' ');

        ImuSample s;
        if (std::sscanf(strLine.c_str(), "%lld %lf %lf %lf %lf %lf %lf", &s.Timestamp,
                        &s.w[0], &s.w[1], &s.w[2], &s.a[0], &s.a[1], &s.a[2])!=7)
        {
            nSkipped++;
            continue;
        }

        // Time has to increase
        if (!vImu.empty() && s.Timestamp<=vImu.back().Timestamp)
        {
            nSkipped++;
            continue;
        }

        vImu.push_back(s);
    }

    if (nSkipped>0)
        std::cout << "IMU: skipped " << nSkipped << " lines (incomplete, or time not increasing)" << std::endl;

    return !vImu.empty();
}


int main(int argc, char **argv)
{
    if (argc!=5)
    {
        std::cerr << "Usage: rvio_offline <settings.yaml> <imu data.csv> <tracks.txt> <output folder>" << std::endl;
        return 1;
    }

    const std::string strSettingsFile = argv[1];
    const std::string strImuFile = argv[2];
    const std::string strTracksFile = argv[3];
    const std::string strOutputDir = argv[4];

    double nCamRate = 0;
    double nTimeOffset = 0;
    {
        cv::FileStorage fsSettings(strSettingsFile, cv::FileStorage::READ);
        if (!fsSettings.isOpened())
        {
            std::cerr << "Failed to open settings file at: " << strSettingsFile << std::endl;
            return 1;
        }
        nCamRate = fsSettings["Camera.fps"];
        nTimeOffset = fsSettings["Camera.nTimeOffset"];
    }
    if (nCamRate<=0)
    {
        std::cerr << "Camera.fps is missing in " << strSettingsFile << std::endl;
        return 1;
    }

    std::vector<ImuSample> vImu;
    if (!ReadImu(strImuFile, vImu))
    {
        std::cerr << "No IMU samples in " << strImuFile << std::endl;
        return 1;
    }

    // Exits if the settings or the tracks cannot be read
    RVIO::System Sys(strSettingsFile, strTracksFile, strOutputDir);

    const std::vector<long long> vFrameTimestamps = Sys.FrameTimestamps();
    const int nFrames = (int)vFrameTimestamps.size();

    std::cout << "IMU samples: " << vImu.size() << " (" << 1e-9*vImu.front().Timestamp << " .. "
              << 1e-9*vImu.back().Timestamp << " s)\n"
              << "Frames: " << nFrames << " (" << 1e-9*vFrameTimestamps.front() << " .. "
              << 1e-9*vFrameTimestamps.back() << " s)" << std::endl;

    // The IMU samples long before the first image say nothing about the
    // motion at the first image: start one image interval before it.
    const double nStartTime = 1e-9*vFrameTimestamps.front()+nTimeOffset-1./nCamRate;

    size_t nImuIdx = 0;
    while (nImuIdx<vImu.size() && 1e-9*vImu[nImuIdx].Timestamp<nStartTime)
        nImuIdx++;

    double nLastImuTime = -1;
    int nFirstReadyFrame = -1;

    for (int i=0; i<nFrames; ++i)
    {
        const double nImageTime = 1e-9*vFrameTimestamps[i];

        // Give the IMU samples up to the image time, and one after it: the
        // system waits for that one before it processes the image.
        while (nImuIdx<vImu.size())
        {
            const ImuSample& s = vImu[nImuIdx];
            const double nImuTime = 1e-9*s.Timestamp;

            RVIO::ImuData* pData = new RVIO::ImuData();
            pData->AngularVel = Eigen::Vector3d(s.w[0],s.w[1],s.w[2]);
            pData->LinearAccel = Eigen::Vector3d(s.a[0],s.a[1],s.a[2]);
            pData->Timestamp = nImuTime;
            pData->TimeInterval = nLastImuTime<0 ? 0 : nImuTime-nLastImuTime;
            nLastImuTime = nImuTime;

            Sys.PushImuData(pData);
            nImuIdx++;

            if (nImuTime>=nImageTime+nTimeOffset)
                break;
        }

        RVIO::ImageData* pImage = new RVIO::ImageData();
        pImage->Timestamp = nImageTime;
        Sys.PushImageData(pImage);

        Sys.MonoVIO();

        if (nFirstReadyFrame<0 && Sys.IsReady())
        {
            nFirstReadyFrame = i;
            std::cout << "Started at frame " << i << " (" << nImageTime-1e-9*vFrameTimestamps.front()
                      << " s after the first frame)" << std::endl;
        }

        if (Sys.HasDiverged())
            break;

        if ((i+1)%500==0 || i+1==nFrames)
        {
            const Eigen::Vector3d p = Sys.LastPosition();
            std::printf("frame %d/%d  poses %d  position [m] %.3f %.3f %.3f\n",
                        i+1, nFrames, Sys.NumPoses(), p(0), p(1), p(2));
            std::fflush(stdout);
        }
    }

    std::cout << "Poses: " << Sys.NumPoses() << " of " << nFrames << " frames";
    if (Sys.NumMissingFrames()>0)
        std::cout << " (" << Sys.NumMissingFrames() << " images without a frame in the tracks file)";
    std::cout << std::endl;

    if (Sys.HasDiverged())
    {
        std::cerr << "The filter diverged." << std::endl;
        return 2;
    }

    if (Sys.NumPoses()==0)
    {
        std::cerr << "No pose was estimated"
                  << (nFirstReadyFrame<0 ? ": the system never left its initialization (no motion detected)." : ".")
                  << std::endl;
        return 3;
    }

    return 0;
}
