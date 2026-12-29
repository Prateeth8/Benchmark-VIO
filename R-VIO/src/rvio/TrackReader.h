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

#ifndef TRACK_READER_H
#define TRACK_READER_H

#include <map>
#include <list>
#include <string>
#include <vector>

#include <opencv2/core/core.hpp>


namespace RVIO
{

/**
 * Front end that reads feature tracks made outside of R-VIO.
 *
 * It takes the place of Tracker (KLT optical flow + 2-point RANSAC) and
 * gives the updater the same two outputs. The tracks come from a file written
 * by kosha/make_tracks.py (DISK keypoints, LightGlue matching, MAGSAC++
 * outlier rejection): for every image the list of (track id, pixel position),
 * where one id denotes one landmark over consecutive images.
 *
 * File format (text):
 *   # comment
 *   frame <index> <timestamp [ns]> <count>
 *   <track id> <u [px]> <v [px]>          (count lines)
 *
 * The bookkeeping (when a feature is handed to the update, how much of its
 * history is kept) is the one of Tracker::track().
 */
class TrackReader
{
public:

    TrackReader(const cv::FileStorage& fsSettings);

    /**
     * @read all frames of @p strTracksFile. Returns false if the file cannot
     *  be read or holds no frame.
     */
    bool Load(const std::string& strTracksFile);

    /**
     * @take the observations of the image with time @p nTimestamp [s] and
     *  prepare the features for update.
     */
    void track(const double nTimestamp);

    // Timestamps [ns] of all frames in the file, in file order
    const std::vector<long long>& FrameTimestamps() const {return mvFrameTimestamps;}

public:

    // Feature types for update
    // '1': lose track
    // '2': reach the max. tracking length
    std::vector<unsigned char> mvFeatTypesForUpdate;

    // Feature measurements for update
    // Each list corresponds to a feature with its size the tracking length.
    std::vector<std::list<cv::Point2f> > mvlFeatMeasForUpdate;

    // Numbers of the last call of track()
    int mnObserved; // observations in the file for this image
    int mnTracked;  // features continued from the previous image
    int mnNew;      // features started
    int mnLost;     // features ended

    // Timestamp [ns] of the frame used by the last call of track(), or -1
    long long mnLastTimestampNs;

    // Images for which the file has no frame
    int mnMissingFrames;

private:

    struct Frame
    {
        long long Timestamp;
        std::vector<long long> vIds;
        std::vector<cv::Point2f> vPoints;
    };

    const Frame* FindFrame(const double nTimestamp) const;

    void UndistortAndNormalize(const std::vector<cv::Point2f>& src, std::vector<cv::Point2f>& dst) const;

private:

    int mnMaxFeatsPerImage;
    int mnMaxFeatsForUpdate;

    int mnMaxTrackingLength;
    int mnMinTrackingLength;

    bool mbIsFisheye;

    // Intrinsics
    cv::Mat mK;
    cv::Mat mDistCoef;

    std::vector<Frame> mvFrames;
    std::vector<long long> mvFrameTimestamps;

    // Timestamp [ns] -> index in mvFrames
    std::map<long long, int> mmFrameOfTimestamp;

    /**
     * Feature tracking history
     *
     * @track id -> undistorted and normalized coordinates, (u'/f,v'/f), one
     *  per consecutive image.
     */
    std::map<long long, std::list<cv::Point2f> > mmTrackingHistory;
};

} // namespace RVIO

#endif
