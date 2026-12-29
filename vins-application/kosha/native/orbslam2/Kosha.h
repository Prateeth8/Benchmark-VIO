// Switches of the kosha adapter of ORB-SLAM2. The patched ORB-SLAM2 sources
// (patches/kosha.patch) read them; the runner kosha_orbslam2 sets them before
// it creates ORB_SLAM2::System. They are defined in KoshaTracks.cc.
#ifndef KOSHA_H
#define KOSHA_H

namespace ORB_SLAM2
{

struct Kosha
{
    // true: keypoints and all data association come from the track files (DISK +
    // LightGlue + MAGSAC++); false: ORB-SLAM2's own ORB front end.
    static bool tracks;

    // false: LoopClosing::InsertKeyFrame drops the keyframes, so no loop is
    // searched or closed. Always false with tracks (no descriptors).
    static bool loopClosing;

    // Monocular initialization. Upstream uses 100 for all three.
    static int iniMinKeypoints;   // keypoints a frame needs to take part
    static int iniMinMatches;     // matches between the reference and the current frame
    static int iniMinMapPoints;   // map points of the second keyframe after the first bundle adjustment

    // Tracking::TrackLocalMap: inlier map points a frame needs. Upstream: 30, and 50
    // during the first Camera.fps frames after a relocalization or a start.
    static int minInliers;
    static int minInliersAfterReloc;

    // Relocalization by track id (KoshaRelocalization): inliers of the pose
    // optimization that accept the pose. Upstream's descriptor based one uses 50.
    static int relocMinInliers;

    // Standard deviation of a track position [px]. It sets the level-0 sigma that
    // scales every chi-square test and information matrix (ORB level 0 is 1 px).
    static float sigma;

    // Counters for stats.txt (written by the tracking thread only).
    static long nResets;
    static long nRelocalizations;
};

} // namespace ORB_SLAM2

#endif // KOSHA_H
