# ORB-SLAM2 adapter (`kosha_orbslam2`)

Monocular ORB-SLAM2 on camera 0 of the rig, fed with the DISK + LightGlue +
MAGSAC++ tracks instead of its ORB front end. No IMU is used.

| | |
|---|---|
| Upstream | https://github.com/raulmur/ORB_SLAM2, commit `f2e6f51cdc8d067655d90a78c06261378e07e8f3` (master, 2017-10-10), with its bundled DBoW2 and g2o |
| Cameras / IMU | 1 (camera 0) / not used |
| Output | `world_from_cam0`, world = first keyframe of the map, scale arbitrary |
| Alignment to ground truth | Sim(3) |

The folder `vins-application/ORB-SLAM2/` of this repository holds launch and
settings files for the ROS wrapper `appliedAI-Initiative/orb_slam_2_ros`. That
wrapper contains the same core library; this adapter uses the core library
directly and has no ROS dependency.

## Why monocular

ORB-SLAM2's stereo mode expects a rectified pair: it searches the match of a
left keypoint along the same image row of the right image and computes depth
from the disparity. The two cameras of the Aria glasses point about 75 degrees
apart and share only a strip of the view, so they cannot be rectified to such
a pair. The camera-1 records of the track files are therefore ignored, and the
result has no metric scale: each map is normalized by ORB-SLAM2 so that the
median scene depth of the first keyframe is 1. The evaluation has to align
with a similarity transform (`ALIGN = "sim3"`).

## Files

| File | Content |
|---|---|
| `build.sh`, `apt.txt`, `CMakeLists.txt` | build of `$BUILD_ROOT/bin/kosha_orbslam2` |
| `patches/kosha.patch` | changes to the pinned ORB-SLAM2 sources (hooks, portability, viewer removed) |
| `Kosha.h` | switches and thresholds the patched sources read |
| `KoshaTracks.cc` | the track front end: the functions that replace ORB extraction and `ORBmatcher` |
| `kosha_orbslam2.cc` | the runner |
| `../../kosha_frontend/systems/orbslam2.py` | writes the two settings files, passes options on |

## What the tracks replace (default mode)

A frame is built from the camera-0 records of its track file
(`Frame::Frame(vKeys, vTrackIds, ...)` in `KoshaTracks.cc`): one keypoint per
record at the track position, pyramid level 0, no descriptor. The images are
undistorted, so `mvKeysUn = mvKeys`. No image is read. A keypoint and a map
point are associated when they carry the same track id. `Map` keeps at most one
live map point per track id (`Map::GetTrackPoint`; a point enters in
`Map::AddMapPoint` and leaves in `Map::EraseMapPoint`, which `SetBadFlag`
calls when a point is culled or loses its observations).

| ORB-SLAM2 function | With tracks |
|---|---|
| `ORBextractor` (FAST, orientation, BRIEF, 8 pyramid levels) | not called; keypoints are the track records |
| `ORBmatcher::SearchForInitialization` | `Tracking::KoshaMatchInitialization`: same track id in the reference and the current frame |
| `ORBmatcher::SearchByBoW` in `TrackReferenceKeyFrame` | `Tracking::KoshaMatchReferenceKF`: map points of the reference keyframe by track id |
| `ORBmatcher::SearchByProjection` in `TrackWithMotionModel` | `Tracking::KoshaMatchLastFrame`: map points of the last frame by track id |
| `Frame::isInFrustum` + `ORBmatcher::SearchByProjection` in `SearchLocalPoints` | `Tracking::KoshaMatchLocalPoints`: local map points by track id |
| `Tracking::Relocalization` (bag of words, `SearchByBoW`, PnP) | `Tracking::KoshaRelocalization`: all map points by track id, then the same PnP RANSAC and pose optimization |
| `ORBmatcher::SearchForTriangulation` in `CreateNewMapPoints` | `LocalMapping::KoshaSearchForTriangulation`: ids seen in both keyframes that have no map point |
| `ORBmatcher::Fuse` in `SearchInNeighbors` | `LocalMapping::KoshaFuse`: adds the neighbour keyframe as an observation of the track's map point if it reprojects within the chi-square bound of `Fuse` (5.99) |
| `ComputeBoW`, `MapPoint::ComputeDistinctiveDescriptors` | do nothing (no descriptors) |
| `LoopClosing` | switched off: `LoopClosing::InsertKeyFrame` drops the keyframes |
| ORB vocabulary | not loaded, not needed |

Unchanged, because they are estimation and not front end: the `Initializer`
(RANSAC over homography and fundamental matrix, model selection,
triangulation; it receives the id matches), `Optimizer::PoseOptimization` with
its chi-square outlier tests, the keyframe decision, map point culling, the
parallax, depth and reprojection tests of `CreateNewMapPoints`, local bundle
adjustment and keyframe culling. Local mapping still runs in its own thread.

Differences in behaviour that follow from the tracks, stated plainly:

* **One scale level.** Every frame has one pyramid level with scale 1 and
  sigma `track_sigma_px` (default 1 px, the value of ORB level 0). The tests
  that rely on the ORB pyramid are skipped with tracks: the distance range and
  viewing angle test of `isInFrustum` (with one level the admissible distance
  range would shrink to 0.8 to 1.2 times the reference distance), and the
  distance ratio test at the end of `CreateNewMapPoints`.
* **No loop closing and no global relocalization.** Both need descriptors. The
  result is the odometry of ORB-SLAM2's tracking and local mapping; drift is
  not corrected when a place is revisited. Relocalization works only while
  tracks that have map points are still alive, that is for a few frames after
  the loss (see below).
* **Lower initialization thresholds.** Upstream starts a map only with more
  than 100 keypoints per frame, 100 matches and 100 map points after the first
  bundle adjustment; it extracts 2000 ORB features for that. A track file holds
  150 to 300 camera-0 records, so the defaults with tracks are 60, 60 and 50.
  The `Initializer` still demands at least 50 triangulated points with enough
  parallax. All tracking thresholds keep the upstream values.
* **The epipolar test of `SearchForTriangulation` is not repeated.** The track
  was verified with MAGSAC++ between consecutive images; between two keyframes
  the triangulated point has to pass the reprojection test (chi-square 5.99)
  in both, which rejects the same matches.

## Loss of tracking, and what estimate.txt contains

With tracks, a lost frame is first tried by track id (`KoshaRelocalization`).
If the estimator stays lost for more than `max_lost_frames` images (default
10), or is lost while the map has at most 5 keyframes (ORB-SLAM2 resets itself
in that case), the runner closes the map: it stores the trajectory of the map,
resets ORB-SLAM2, and a new map is initialized from the following images.
Each map has its own origin and its own scale, so maps cannot be joined.

* `estimate.txt` holds **one** map: the one with the most poses
  (`segment=longest`, the default), or the first or the last one.
* `segments.txt` lists every map: first and last timestamp, number of poses,
  and which one is in `estimate.txt`. With more than one map, each is also
  written to `estimate_segment_<k>.txt`.
* `stats.txt` reports `segments`, `segment_selected`, `segment_poses`,
  `poses_all_segments`, `lost_frames`, `maps_given_up`, `resets` (all resets of
  ORB-SLAM2, including failed initializations) and
  `relocalizations_by_track_id`.

A run that broke into several maps is therefore visible in `stats.txt`, and
the evaluation of `estimate.txt` covers only part of the sequence. Compare
`poses` with `frames`.

The poses are written at the end of a map from ORB-SLAM2's own bookkeeping
(`mlRelativeFramePoses`, `mlpReferences`, as `System::SaveTrajectoryTUM`
does): the pose of every tracked frame relative to its reference keyframe,
composed with the final, bundle-adjusted pose of that keyframe. Frames in
which tracking was lost and the frames before the map was initialized have no
pose. The first keyframe (the reference frame of the initialization) is
written as the first pose. ORB-SLAM2 is given the index of the image in
`images.csv` as its timestamp; the runner writes the integer nanosecond
timestamp of that row.

## Threads and repeatability

ORB-SLAM2 decides on keyframes depending on whether local mapping is busy, and
aborts a bundle adjustment when a new keyframe arrives. Offline that would make
the result depend on the speed of the machine. The runner therefore waits
after every image until local mapping has emptied its queue and finished
(`mapping_timeout_s`, default 60 s, counted in `mapping_wait_timeouts`). What
remains is upstream's own source of variation: containers ordered by pointer
value (`std::set<MapPoint*>`, `std::map<KeyFrame*, ...>`), so two runs can
differ slightly.

## `--native-frontend`

Runs ORB-SLAM2 unchanged on the camera-0 images: ORB extraction, descriptor
matching, bag-of-words relocalization and loop closing (switch it off with
`loop_closing=0`). The thresholds are the upstream ones, and a map is never
given up by the runner (`max_lost_frames=-1`); ORB-SLAM2's own reset with at
most 5 keyframes still happens and ends a segment. This mode needs the ORB
vocabulary. It is part of the upstream repository
(`Vocabulary/ORBvoc.txt.tar.gz`); `build.sh` unpacks it to
`$BUILD_ROOT/orbslam2/ORBvoc.txt` (145 MB), which is where the runner looks for
it relative to its own location (`../orbslam2/ORBvoc.txt`), unless
`vocabulary=/path/ORBvoc.txt` is set. Loading it takes several seconds.

## Options (`--set key=value`)

| Key | Default | Meaning |
|---|---|---|
| `ini_min_keypoints` | 60 (native 100) | keypoints a frame needs to take part in the initialization |
| `ini_min_matches` | 60 (native 100) | matches between the two initialization frames |
| `ini_min_map_points` | 50 (native 100) | map points of the second keyframe after the first bundle adjustment |
| `min_inliers` | 30 | inlier map points a frame needs in `TrackLocalMap` |
| `min_inliers_after_reloc` | 50 | the same during the first `fps` frames after a start or a relocalization |
| `reloc_min_inliers` | 30 (native: upstream's 50, fixed) | inliers that accept a relocalization by track id |
| `track_sigma_px` | 1.0 | standard deviation of a track position; scales all chi-square tests (tracks only) |
| `max_lost_frames` | 10 (native -1) | lost images after which the map is closed and a new one started; negative: never |
| `segment` | `longest` | map written to `estimate.txt`: `longest`, `first` or `last` |
| `fps` | image rate | `Camera.fps`: longest stretch of frames without a keyframe |
| `max_frames` | 0 | stop after this many images (0: all) |
| `mapping_timeout_s` | 60 | longest wait for local mapping per image |
| `loop_closing` | 1 | native only |
| `nfeatures`, `scale_factor`, `nlevels`, `ini_fast`, `min_fast` | 1000, 1.2, 8, 20, 7 | ORB extractor, native only |
| `vocabulary` | see above | native only |

## Build

`build.sh` (called by `scripts/setup_runpod.sh`) fetches the pinned commit
into `$BUILD_ROOT/orbslam2/ORB_SLAM2`, applies `patches/kosha.patch`, unpacks
the vocabulary and compiles ORB-SLAM2, DBoW2, g2o, `KoshaTracks.cc` and the
runner into one program with `CMakeLists.txt` of this folder. Packages:
`apt.txt` (compiler, CMake, git, OpenCV, Eigen). Nothing else is built from
source. Pangolin and OpenGL are not needed: `Viewer.cc`, `FrameDrawer.cc` and
`MapDrawer.cc` are not compiled and the patch removes their use.

The patch also makes the 2017 sources compile with GCC 11 to 13 and OpenCV 4:
`<unistd.h>` for `usleep`, the allocator type of `LoopClosing::KeyFrameAndPose`,
`opencv/cv.h`, the `CV_*2GRAY` and `CV_REDUCE_SUM` constants, the OpenCV C API
header for `PnPsolver`, and `stdint-gcc.h`.

To regenerate the patch: check out the pinned commit, apply the patch, edit,
and write `git diff` to `patches/kosha.patch`.

## Licenses

* ORB-SLAM2: GPLv3 (`LICENSE.txt`, `License-gpl.txt` upstream).
* DBoW2 (bundled, modified by the ORB-SLAM2 authors): BSD 3-clause
  (`Thirdparty/DBoW2/LICENSE.txt`).
* g2o (bundled, modified by the ORB-SLAM2 authors): BSD
  (`Thirdparty/g2o/license-bsd.txt`).
* `KoshaTracks.cc`, `kosha_orbslam2.cc` and the patch extend and link to
  ORB-SLAM2, so the resulting program is covered by the GPLv3.
