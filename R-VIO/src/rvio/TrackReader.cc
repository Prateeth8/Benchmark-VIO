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
*/

#include <cmath>
#include <cstdio>
#include <fstream>
#include <iostream>

#include <opencv2/imgproc/imgproc.hpp>
#include <opencv2/calib3d/calib3d.hpp>

#include "TrackReader.h"


namespace RVIO
{

TrackReader::TrackReader(const cv::FileStorage& fsSettings)
{
    const float fx = fsSettings["Camera.fx"];
    const float fy = fsSettings["Camera.fy"];
    const float cx = fsSettings["Camera.cx"];
    const float cy = fsSettings["Camera.cy"];

    cv::Mat K = cv::Mat::eye(3,3,CV_32F);
    K.at<float>(0,0) = fx;
    K.at<float>(1,1) = fy;
    K.at<float>(0,2) = cx;
    K.at<float>(1,2) = cy;
    K.copyTo(mK);

    const float k1 = fsSettings["Camera.k1"];
    const float k2 = fsSettings["Camera.k2"];
    const float p1 = fsSettings["Camera.p1"];
    const float p2 = fsSettings["Camera.p2"];
    const float k3 = fsSettings["Camera.k3"];

    cv::Mat DistCoef(k3!=0 ? 5 : 4,1,CV_32F);
    DistCoef.at<float>(0) = k1;
    DistCoef.at<float>(1) = k2;
    DistCoef.at<float>(2) = p1;
    DistCoef.at<float>(3) = p2;
    if (k3!=0)
        DistCoef.at<float>(4) = k3;
    DistCoef.copyTo(mDistCoef);

    const int bIsFisheye = fsSettings["Camera.Fisheye"];
    mbIsFisheye = bIsFisheye;

    mnMaxFeatsPerImage = fsSettings["Tracker.nFeatures"];
    mnMaxFeatsForUpdate = std::ceil(.5*mnMaxFeatsPerImage);

    mnMaxTrackingLength = fsSettings["Tracker.nMaxTrackingLength"];
    mnMinTrackingLength = fsSettings["Tracker.nMinTrackingLength"];

    mnObserved = 0;
    mnTracked = 0;
    mnNew = 0;
    mnLost = 0;
    mnLastTimestampNs = -1;
    mnMissingFrames = 0;
}


bool TrackReader::Load(const std::string& strTracksFile)
{
    std::ifstream fTracks(strTracksFile.c_str());
    if (!fTracks.is_open())
    {
        std::cerr << "Failed to open tracks file at: " << strTracksFile << std::endl;
        return false;
    }

    mvFrames.clear();
    mvFrameTimestamps.clear();
    mmFrameOfTimestamp.clear();

    std::string strLine;
    long nLine = 0;
    int nToRead = 0;

    while (std::getline(fTracks, strLine))
    {
        nLine++;

        if (strLine.empty() || strLine[0]=='#' || strLine[0]=='\r')
            continue;

        if (strLine.compare(0,5,"frame")==0)
        {
            if (nToRead!=0)
            {
                std::cerr << strTracksFile << ":" << nLine << ": the frame before has too few observations" << std::endl;
                return false;
            }

            long long nIndex = 0;
            long long nTimestamp = 0;
            int nCount = 0;
            if (std::sscanf(strLine.c_str(), "frame %lld %lld %d", &nIndex, &nTimestamp, &nCount)!=3 || nCount<0)
            {
                std::cerr << strTracksFile << ":" << nLine << ": bad frame line" << std::endl;
                return false;
            }

            Frame frame;
            frame.Timestamp = nTimestamp;
            frame.vIds.reserve(nCount);
            frame.vPoints.reserve(nCount);

            mmFrameOfTimestamp[nTimestamp] = (int)mvFrames.size();
            mvFrameTimestamps.push_back(nTimestamp);
            mvFrames.push_back(frame);

            nToRead = nCount;
        }
        else
        {
            long long nId = 0;
            double u = 0;
            double v = 0;
            if (nToRead<=0 || mvFrames.empty() || std::sscanf(strLine.c_str(), "%lld %lf %lf", &nId, &u, &v)!=3)
            {
                std::cerr << strTracksFile << ":" << nLine << ": bad observation line" << std::endl;
                return false;
            }

            mvFrames.back().vIds.push_back(nId);
            mvFrames.back().vPoints.push_back(cv::Point2f((float)u,(float)v));

            nToRead--;
        }
    }

    if (nToRead!=0)
    {
        std::cerr << strTracksFile << ": the last frame has too few observations" << std::endl;
        return false;
    }

    if (mvFrames.empty())
    {
        std::cerr << strTracksFile << ": no frames" << std::endl;
        return false;
    }

    return true;
}


const TrackReader::Frame* TrackReader::FindFrame(const double nTimestamp) const
{
    // A time in seconds (double) does not hold every nanosecond timestamp
    // exactly, so take the nearest frame within a small tolerance.
    const long long nTolerance = 100000; // 0.1 ms
    const long long nQuery = std::llround(nTimestamp*1e9);

    std::map<long long, int>::const_iterator mit = mmFrameOfTimestamp.lower_bound(nQuery);

    const Frame* pBest = NULL;
    long long nBest = nTolerance+1;

    if (mit!=mmFrameOfTimestamp.end())
    {
        long long d = mit->first-nQuery;
        if (d<nBest)
        {
            nBest = d;
            pBest = &mvFrames.at(mit->second);
        }
    }

    if (mit!=mmFrameOfTimestamp.begin())
    {
        --mit;
        long long d = nQuery-mit->first;
        if (d<nBest)
        {
            nBest = d;
            pBest = &mvFrames.at(mit->second);
        }
    }

    return pBest;
}


void TrackReader::UndistortAndNormalize(const std::vector<cv::Point2f>& src,
                                        std::vector<cv::Point2f>& dst) const
{
    dst.clear();

    const int N = (int)src.size();
    if (N==0)
        return;

    cv::Mat mat(N,1,CV_32FC2);
    for (int i=0; i<N; ++i)
        mat.at<cv::Vec2f>(i,0) = cv::Vec2f(src.at(i).x,src.at(i).y);

    // Undistort and normalize (u,v)
    cv::Mat matUN;
    if (!mbIsFisheye)
        cv::undistortPoints(mat, matUN, mK, mDistCoef);
    else
        cv::fisheye::undistortPoints(mat, matUN, mK, mDistCoef);

    // Fill (u'/f,v'/f) to dst
    dst.reserve(N);
    for (int i=0; i<N; ++i)
    {
        const cv::Vec2f ptUN = matUN.at<cv::Vec2f>(i,0);
        dst.push_back(cv::Point2f(ptUN[0],ptUN[1]));
    }
}


void TrackReader::track(const double nTimestamp)
{
    // Prepare data for update
    mvFeatTypesForUpdate.clear();
    mvlFeatMeasForUpdate.clear();

    mnObserved = 0;
    mnTracked = 0;
    mnNew = 0;
    mnLost = 0;
    mnLastTimestampNs = -1;

    // Observations of this image: track id -> (u'/f,v'/f)
    std::map<long long, cv::Point2f> mCurrFeats;

    const Frame* pFrame = FindFrame(nTimestamp);
    if (pFrame)
    {
        mnLastTimestampNs = pFrame->Timestamp;
        mnObserved = (int)pFrame->vIds.size();

        std::vector<cv::Point2f> vFeatsUndistNorm;
        UndistortAndNormalize(pFrame->vPoints, vFeatsUndistNorm);

        for (int i=0; i<mnObserved; ++i)
        {
            const cv::Point2f ptUN = vFeatsUndistNorm.at(i);
            if (std::isfinite(ptUN.x) && std::isfinite(ptUN.y))
                mCurrFeats[pFrame->vIds.at(i)] = ptUN;
        }
    }
    else
    {
        // Without observations all the features end here.
        mnMissingFrames++;
    }

    int nMeasCount = 0;

    // Lose track
    for (std::map<long long, std::list<cv::Point2f> >::iterator mit=mmTrackingHistory.begin();
         mit!=mmTrackingHistory.end(); )
    {
        if (mCurrFeats.count(mit->first))
        {
            ++mit;
            continue;
        }

        if ((int)mit->second.size()>=mnMinTrackingLength)
        {
            if (nMeasCount<mnMaxFeatsForUpdate)
            {
                mvFeatTypesForUpdate.push_back('1');
                mvlFeatMeasForUpdate.push_back(mit->second);
                nMeasCount++;
            }
        }

        mmTrackingHistory.erase(mit++);
        mnLost++;
    }

    // Tracked and new
    for (std::map<long long, cv::Point2f>::const_iterator cit=mCurrFeats.begin();
         cit!=mCurrFeats.end(); ++cit)
    {
        const cv::Point2f ptUN = cit->second;

        std::map<long long, std::list<cv::Point2f> >::iterator mit = mmTrackingHistory.find(cit->first);
        if (mit==mmTrackingHistory.end())
        {
            // New feature, if there is room
            if ((int)mmTrackingHistory.size()<mnMaxFeatsPerImage)
            {
                mmTrackingHistory[cit->first].push_back(ptUN);
                mnNew++;
            }
            continue;
        }

        std::list<cv::Point2f>& lHistory = mit->second;
        if ((int)lHistory.size()==mnMaxTrackingLength)
        {
            // Reach the max. tracking length
            // Note: We use all measurements for triangulation, while
            //       Only use the first 1/2 measurements for update.
            if (nMeasCount<mnMaxFeatsForUpdate)
            {
                mvFeatTypesForUpdate.push_back('2');
                mvlFeatMeasForUpdate.push_back(lHistory);

                while ((int)lHistory.size()>mnMaxTrackingLength-(std::ceil(.5*mnMaxTrackingLength)-1))
                    lHistory.pop_front();

                nMeasCount++;
            }
            else
                lHistory.pop_front();
        }
        lHistory.push_back(ptUN);
        mnTracked++;
    }
}

} // namespace RVIO
