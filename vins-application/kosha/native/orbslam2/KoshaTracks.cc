// ORB-SLAM2 fed with external feature tracks.
//
// This file holds the member functions that patches/kosha.patch declares in
// the ORB-SLAM2 headers. Together they replace ORB extraction and every
// descriptor based search of ORBmatcher that monocular tracking and local
// mapping use:
//
//   ORBextractor (Frame constructor)           -> Frame constructor from track records
//   ORBmatcher::SearchForInitialization        -> Tracking::KoshaMatchInitialization
//   ORBmatcher::SearchByBoW (reference KF)     -> Tracking::KoshaMatchReferenceKF
//   ORBmatcher::SearchByProjection (last frame)-> Tracking::KoshaMatchLastFrame
//   ORBmatcher::SearchByProjection (local map) -> Tracking::KoshaMatchLocalPoints
//   Tracking::Relocalization (BoW + PnP)       -> Tracking::KoshaRelocalization (track id + PnP)
//   ORBmatcher::SearchForTriangulation         -> LocalMapping::KoshaSearchForTriangulation
//   ORBmatcher::Fuse                           -> LocalMapping::KoshaFuse
//
// A keypoint is the camera-0 record of a track in one image. A keypoint and a
// map point belong together when they carry the same track id; no descriptor
// and no search window is involved. The map keeps at most one live map point
// per track id (Map::GetTrackPoint).
//
// This file is part of the kosha adapter and, like ORB-SLAM2 which it links
// to and extends, is distributed under the GPLv3.

#include "Kosha.h"

#include "Frame.h"
#include "KeyFrame.h"
#include "LocalMapping.h"
#include "Map.h"
#include "MapPoint.h"
#include "Optimizer.h"
#include "PnPsolver.h"
#include "System.h"
#include "Tracking.h"

#include <algorithm>
#include <cmath>
#include <mutex>
#include <stdexcept>
#include <utility>
#include <vector>

namespace ORB_SLAM2
{

bool Kosha::tracks = false;
bool Kosha::loopClosing = true;
int Kosha::iniMinKeypoints = 100;
int Kosha::iniMinMatches = 100;
int Kosha::iniMinMapPoints = 100;
int Kosha::minInliers = 30;
int Kosha::minInliersAfterReloc = 50;
int Kosha::relocMinInliers = 50;
float Kosha::sigma = 1.0f;
long Kosha::nResets = 0;
long Kosha::nRelocalizations = 0;

namespace
{

// Index stored for `nTrackId` in pairs (track id, keypoint index) sorted by id.
int FindTrack(const std::vector<std::pair<int,int> > &vIndex, const int &nTrackId)
{
    std::vector<std::pair<int,int> >::const_iterator it =
        std::lower_bound(vIndex.begin(), vIndex.end(), std::make_pair(nTrackId, -1));
    if(it==vIndex.end() || it->first!=nTrackId)
        return -1;
    return it->second;
}

} // namespace

// ------------------------------------------------------------------ Frame --

Frame::Frame(const std::vector<cv::KeyPoint> &vKeys, const std::vector<int> &vTrackIds, const cv::Size &imSize, const double &timeStamp, ORBextractor* extractor, ORBVocabulary* voc, cv::Mat &K, cv::Mat &distCoef, const float &bf, const float &thDepth)
    :mpORBvocabulary(voc),mpORBextractorLeft(extractor),mpORBextractorRight(static_cast<ORBextractor*>(NULL)),
     mTimeStamp(timeStamp), mK(K.clone()),mDistCoef(distCoef.clone()), mbf(bf), mThDepth(thDepth),
     mpReferenceKF(static_cast<KeyFrame*>(NULL))
{
    if(vKeys.size()!=vTrackIds.size())
        throw std::runtime_error("Frame: one track id per keypoint is required");

    // Frame ID
    mnId=nNextId++;

    // Scale Level Info: the tracks have no image pyramid. One level with scale 1
    // and the standard deviation Kosha::sigma. mfScaleFactor only has to differ
    // from 1 (MapPoint::PredictScale divides by its logarithm).
    mnScaleLevels = 1;
    mfScaleFactor = 1.2f;
    mfLogScaleFactor = log(mfScaleFactor);
    mvScaleFactors = std::vector<float>(1,1.0f);
    mvInvScaleFactors = std::vector<float>(1,1.0f);
    mvLevelSigma2 = std::vector<float>(1,Kosha::sigma*Kosha::sigma);
    mvInvLevelSigma2 = std::vector<float>(1,1.0f/(Kosha::sigma*Kosha::sigma));

    // Keypoints: the images are undistorted pinhole images, so the track
    // positions are the undistorted keypoints.
    N = vKeys.size();
    mvKeys = vKeys;
    for(int i=0; i<N; i++)
        mvKeys[i].octave = 0;
    mvKeysUn = mvKeys;
    mvTrackIds = vTrackIds;

    mvTrackIndex.reserve(N);
    for(int i=0; i<N; i++)
        mvTrackIndex.push_back(std::make_pair(mvTrackIds[i],i));
    std::sort(mvTrackIndex.begin(),mvTrackIndex.end());

    // Set no stereo information
    mvuRight = std::vector<float>(N,-1);
    mvDepth = std::vector<float>(N,-1);

    mvpMapPoints = std::vector<MapPoint*>(N,static_cast<MapPoint*>(NULL));
    mvbOutlier = std::vector<bool>(N,false);

    // This is done only for the first Frame (or after a change in the calibration)
    if(mbInitialComputations)
    {
        mnMinX = 0.0f;
        mnMaxX = imSize.width;
        mnMinY = 0.0f;
        mnMaxY = imSize.height;

        mfGridElementWidthInv=static_cast<float>(FRAME_GRID_COLS)/static_cast<float>(mnMaxX-mnMinX);
        mfGridElementHeightInv=static_cast<float>(FRAME_GRID_ROWS)/static_cast<float>(mnMaxY-mnMinY);

        fx = K.at<float>(0,0);
        fy = K.at<float>(1,1);
        cx = K.at<float>(0,2);
        cy = K.at<float>(1,2);
        invfx = 1.0f/fx;
        invfy = 1.0f/fy;

        mbInitialComputations=false;
    }

    mb = mbf/fx;

    AssignFeaturesToGrid();
}

int Frame::TrackIndex(const int &nTrackId) const
{
    return FindTrack(mvTrackIndex,nTrackId);
}

int KeyFrame::TrackIndex(const int &nTrackId) const
{
    return FindTrack(mvTrackIndex,nTrackId);
}

// ----------------------------------------------------------------- System --

cv::Mat System::TrackMonocularTracks(const std::vector<cv::KeyPoint> &vKeys, const std::vector<int> &vTrackIds, const cv::Size &imSize, const double &timestamp)
{
    if(mSensor!=MONOCULAR)
        throw std::runtime_error("TrackMonocularTracks needs the monocular sensor");
    if(!Kosha::tracks)
        throw std::runtime_error("TrackMonocularTracks needs Kosha::tracks");

    // Check reset
    {
    std::unique_lock<std::mutex> lock(mMutexReset);
    if(mbReset)
    {
        mpTracker->Reset();
        mbReset = false;
    }
    }

    cv::Mat Tcw = mpTracker->GrabTracksMonocular(vKeys,vTrackIds,imSize,timestamp);

    std::unique_lock<std::mutex> lock2(mMutexState);
    mTrackingState = mpTracker->mState;
    mTrackedMapPoints = mpTracker->mCurrentFrame.mvpMapPoints;
    mTrackedKeyPointsUn = mpTracker->mCurrentFrame.mvKeysUn;

    return Tcw;
}

// --------------------------------------------------------------- Tracking --

cv::Mat Tracking::GrabTracksMonocular(const std::vector<cv::KeyPoint> &vKeys, const std::vector<int> &vTrackIds, const cv::Size &imSize, const double &timestamp)
{
    mCurrentFrame = Frame(vKeys,vTrackIds,imSize,timestamp,mpORBextractorLeft,mpORBVocabulary,mK,mDistCoef,mbf,mThDepth);

    Track();

    return mCurrentFrame.mTcw.clone();
}

// Matches between the initialization reference frame and the current frame:
// mvIniMatches[i] is the keypoint of the current frame with the track id of
// keypoint i of mInitialFrame, or -1.
int Tracking::KoshaMatchInitialization()
{
    const int N1 = mInitialFrame.mvTrackIds.size();
    mvIniMatches = std::vector<int>(N1,-1);

    int nmatches=0;
    for(int i1=0; i1<N1; i1++)
    {
        const int i2 = mCurrentFrame.TrackIndex(mInitialFrame.mvTrackIds[i1]);
        if(i2>=0)
        {
            mvIniMatches[i1]=i2;
            nmatches++;
        }
    }

    return nmatches;
}

// The map points of the last frame are given to the keypoints of the current
// frame that continue the same tracks.
int Tracking::KoshaMatchLastFrame()
{
    int nmatches=0;
    const int NL = mLastFrame.mvTrackIds.size();
    for(int i=0; i<NL; i++)
    {
        MapPoint* pMP = mLastFrame.mvpMapPoints[i];
        if(!pMP)
            continue;
        if(mLastFrame.mvbOutlier[i])
            continue;
        if(pMP->isBad())
            continue;

        const int idx = mCurrentFrame.TrackIndex(mLastFrame.mvTrackIds[i]);
        if(idx<0)
            continue;
        if(mCurrentFrame.mvpMapPoints[idx])
            continue;

        mCurrentFrame.mvpMapPoints[idx]=pMP;
        nmatches++;
    }

    return nmatches;
}

// The map points of the reference keyframe, by track id. vpMapPointMatches
// has one entry per keypoint of the current frame.
int Tracking::KoshaMatchReferenceKF(std::vector<MapPoint*> &vpMapPointMatches)
{
    vpMapPointMatches = std::vector<MapPoint*>(mCurrentFrame.N,static_cast<MapPoint*>(NULL));

    const std::vector<MapPoint*> vpMapPointsKF = mpReferenceKF->GetMapPointMatches();
    const size_t NKF = std::min(vpMapPointsKF.size(),mpReferenceKF->mvTrackIds.size());

    int nmatches=0;
    for(size_t i=0; i<NKF; i++)
    {
        MapPoint* pMP = vpMapPointsKF[i];
        if(!pMP)
            continue;
        if(pMP->isBad())
            continue;

        const int idx = mCurrentFrame.TrackIndex(mpReferenceKF->mvTrackIds[i]);
        if(idx<0)
            continue;
        if(vpMapPointMatches[idx])
            continue;

        vpMapPointMatches[idx]=pMP;
        nmatches++;
    }

    return nmatches;
}

// The points of the local map that are not matched yet, by track id. Called
// from SearchLocalPoints after the already matched points were marked with
// mnLastFrameSeen. Points rejected as outliers by an earlier pose optimization
// of this frame carry the same mark and are not assigned again.
int Tracking::KoshaMatchLocalPoints()
{
    int nmatches=0;
    for(std::vector<MapPoint*>::iterator vit=mvpLocalMapPoints.begin(), vend=mvpLocalMapPoints.end(); vit!=vend; vit++)
    {
        MapPoint* pMP = *vit;
        if(pMP->mnLastFrameSeen == mCurrentFrame.mnId)
            continue;
        if(pMP->isBad())
            continue;
        if(pMP->mnTrackId<0)
            continue;

        const int idx = mCurrentFrame.TrackIndex(pMP->mnTrackId);
        if(idx<0)
            continue;
        if(mCurrentFrame.mvpMapPoints[idx])
            continue;

        pMP->IncreaseVisible();
        mCurrentFrame.mvpMapPoints[idx]=pMP;
        nmatches++;
    }

    return nmatches;
}

// Relocalization without descriptors. Tracks that are still alive after the
// frames in which tracking failed keep their ids, so the keypoints of the
// current frame are matched to the whole map by track id. The pose comes from
// ORB-SLAM2's PnP RANSAC and pose optimization, as in Tracking::Relocalization.
// It can only succeed shortly after the loss, while such tracks exist.
bool Tracking::KoshaRelocalization()
{
    std::vector<MapPoint*> vpMapPointMatches(mCurrentFrame.N,static_cast<MapPoint*>(NULL));
    int nmatches=0;
    for(int i=0; i<mCurrentFrame.N; i++)
    {
        MapPoint* pMP = mpMap->GetTrackPoint(mCurrentFrame.mvTrackIds[i]);
        if(!pMP)
            continue;
        if(pMP->isBad())
            continue;
        vpMapPointMatches[i]=pMP;
        nmatches++;
    }

    if(nmatches<15)
        return false;

    PnPsolver solver(mCurrentFrame,vpMapPointMatches);
    solver.SetRansacParameters(0.99,10,300,4,0.5,5.991);

    std::vector<bool> vbInliers;
    int nInliers=0;
    cv::Mat Tcw = solver.find(vbInliers,nInliers);
    if(Tcw.empty())
        return false;

    mCurrentFrame.SetPose(Tcw);

    const int np = vbInliers.size();
    for(int j=0; j<mCurrentFrame.N; j++)
    {
        if(j<np && vbInliers[j])
            mCurrentFrame.mvpMapPoints[j]=vpMapPointMatches[j];
        else
            mCurrentFrame.mvpMapPoints[j]=static_cast<MapPoint*>(NULL);
    }

    const int nGood = Optimizer::PoseOptimization(&mCurrentFrame);

    for(int io=0; io<mCurrentFrame.N; io++)
        if(mCurrentFrame.mvbOutlier[io])
            mCurrentFrame.mvpMapPoints[io]=static_cast<MapPoint*>(NULL);

    if(nGood<Kosha::relocMinInliers)
        return false;

    mnLastRelocFrameId = mCurrentFrame.mnId;
    Kosha::nRelocalizations++;
    return true;
}

// ----------------------------------------------------------- LocalMapping --

// Candidates for triangulation between two keyframes: track ids seen in both
// without a map point in either and without a live map point in the map.
// CreateNewMapPoints then applies its parallax, depth and reprojection tests.
void LocalMapping::KoshaSearchForTriangulation(KeyFrame* pKF1, KeyFrame* pKF2, std::vector<std::pair<size_t,size_t> > &vMatchedPairs)
{
    vMatchedPairs.clear();

    const std::vector<MapPoint*> vpMapPoints1 = pKF1->GetMapPointMatches();
    const std::vector<MapPoint*> vpMapPoints2 = pKF2->GetMapPointMatches();
    const size_t N1 = std::min(vpMapPoints1.size(),pKF1->mvTrackIds.size());

    for(size_t idx1=0; idx1<N1; idx1++)
    {
        if(vpMapPoints1[idx1])
            continue;

        const int nTrackId = pKF1->mvTrackIds[idx1];
        const int idx2 = pKF2->TrackIndex(nTrackId);
        if(idx2<0)
            continue;
        if(vpMapPoints2[idx2])
            continue;
        if(mpMap->GetTrackPoint(nTrackId))
            continue;

        vMatchedPairs.push_back(std::make_pair(idx1,static_cast<size_t>(idx2)));
    }
}

// Adds the keyframe as an observation of the map points whose track it holds
// without a map point, if the point is in front of the camera and reprojects
// within the chi-square bound ORBmatcher::Fuse uses. Two different map points
// of one track cannot exist, so nothing is replaced.
int LocalMapping::KoshaFuse(KeyFrame* pKF, const std::vector<MapPoint*> &vpMapPoints)
{
    cv::Mat Rcw = pKF->GetRotation();
    cv::Mat tcw = pKF->GetTranslation();

    const float &fx = pKF->fx;
    const float &fy = pKF->fy;
    const float &cx = pKF->cx;
    const float &cy = pKF->cy;

    int nFused=0;

    const int nMPs = vpMapPoints.size();
    for(int i=0; i<nMPs; i++)
    {
        MapPoint* pMP = vpMapPoints[i];
        if(!pMP)
            continue;
        if(pMP->isBad() || pMP->mnTrackId<0 || pMP->IsInKeyFrame(pKF))
            continue;

        const int idx = pKF->TrackIndex(pMP->mnTrackId);
        if(idx<0)
            continue;
        if(pKF->GetMapPoint(idx))
            continue;

        cv::Mat p3Dw = pMP->GetWorldPos();
        cv::Mat p3Dc = Rcw*p3Dw + tcw;

        // Depth must be positive
        if(p3Dc.at<float>(2)<=0.0f)
            continue;

        const float invz = 1.0f/p3Dc.at<float>(2);
        const float u = fx*p3Dc.at<float>(0)*invz+cx;
        const float v = fy*p3Dc.at<float>(1)*invz+cy;

        const cv::KeyPoint &kp = pKF->mvKeysUn[idx];
        const float ex = u-kp.pt.x;
        const float ey = v-kp.pt.y;
        const float e2 = ex*ex+ey*ey;

        if(e2*pKF->mvInvLevelSigma2[kp.octave]>5.99)
            continue;

        pMP->AddObservation(pKF,idx);
        pKF->AddMapPoint(pMP,idx);
        nFused++;
    }

    return nFused;
}

} // namespace ORB_SLAM2
