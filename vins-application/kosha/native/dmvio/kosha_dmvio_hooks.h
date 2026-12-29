// What the track files (DISK + LightGlue + MAGSAC++) hand to DM-VIO.
//
// DM-VIO has no keypoints: it minimises photometric errors of pixels it picks
// by image gradient. The track files therefore enter at the two places where
// DM-VIO decides *where to look* and *where to start*:
//
//  1. FullSystem::makeNewTraces (candidate pixels of a new keyframe) calls
//     Hooks::markCandidates: the candidate pixels are the camera-0 track
//     positions of that image plus, per track, up to `neighbors` pixels of
//     high gradient within `window` pixels of it.
//  2. FullSystem::trackNewCoarse (start poses of the photometric alignment of
//     a new image) calls Hooks::motionHypotheses: the relative camera motion
//     of the image pair from the MAGSAC++ essential matrix is tried first.
//
// This header is included by the patched dm-vio/src/dso/FullSystem/FullSystem.cpp
// (patches/0001-kosha-frontend-hooks.patch) and by the runner. It needs the
// standard library only, so that it can be compiled and tested on its own.
#pragma once

#include <cmath>
#include <cstddef>
#include <map>
#include <vector>

namespace kosha_dmvio {

enum CandidateMode {
  CANDIDATES_GRADIENT = 0,         // DM-VIO's own pixel selector (unmodified)
  CANDIDATES_TRACKS = 1,           // track positions and their neighbours only
  CANDIDATES_TRACKS_GRADIENT = 2   // track positions, then the pixel selector for the rest
};

struct Point {
  float x, y;  // pixel in the image DM-VIO works on (after the crop of camera.txt)
};

// Motion of camera 0 from the previous image to this one, from frames.csv:
// p_cur = R(q) p_prev + s t, |t| = 1, s unknown.
struct RelMotion {
  bool valid = false;
  double q[4] = {0, 0, 0, 1};  // x y z w
  double t[3] = {0, 0, 0};
};

// One start pose for the coarse tracker: previous image -> current image.
struct MotionHypothesis {
  double q[4];  // x y z w
  double t[3];  // in the scale of the DSO map
};

struct Hooks {
  // ---- configuration (set once by the runner) -------------------------------
  CandidateMode candidates = CANDIDATES_TRACKS;
  bool motionPrior = true;
  int neighbors = 4;        // extra pixels per track, 0 to 4 (one per quadrant)
  int window = 8;           // half size of the neighbourhood [px]
  int minOffset = 3;        // neighbours are at least this far from the track in x and y [px]
  float minGrad = 10.0f;    // a neighbour needs at least this gradient magnitude [grey levels / px]
  int border = 5;           // no candidate closer than this to the image border [px]
  int minTrackPoints = 0;   // with fewer marked pixels, a keyframe falls back to the pixel selector

  // ---- per image (set by the runner before FullSystem::addActiveFrame) ------
  int currentId = -1;               // the `id` argument of addActiveFrame
  std::vector<Point> currentPoints; // camera-0 track positions of that image
  std::map<int, RelMotion> motions; // by image id: motion from image id-1 to image id

  // ---- counters (written to stats.txt) --------------------------------------
  long keyframes = 0;                // calls of makeNewTraces
  long keyframesWithoutTracks = 0;   // keyframes whose id was not the current image
  long keyframesFallback = 0;        // keyframes that fell back to the pixel selector
  long trackPixels = 0;              // candidate pixels at track positions
  long neighborPixels = 0;           // candidate pixels next to track positions
  long gradientPixels = 0;           // candidate pixels of the pixel selector
  long tracksOutside = 0;            // track positions too close to the border
  long priorOffered = 0;             // images for which a MAGSAC++ start pose was tried
  long priorWon = 0;                 // ... and gave the lowest photometric residual
  long coarseTracked = 0;            // images aligned by the coarse tracker
  long coarseWithImuHint = 0;        // ... that started from the IMU prediction

  // Number of pixels markCandidates would mark at most for the current image.
  int expectedTrackCandidates(int frameId) const {
    if (frameId != currentId) return 0;
    return static_cast<int>(currentPoints.size()) * (1 + (neighbors < 0 ? 0 : (neighbors > 4 ? 4 : neighbors)));
  }

  // Marks the candidate pixels of image `frameId` in `map` (w*h floats, 0 =
  // not selected; DM-VIO stores the pyramid level class 1, 2 or 4 there, and
  // the marks made here are class 1 = full resolution). `gradSq` is
  // FrameHessian::absSquaredGrad[0], the squared gradient magnitude per pixel.
  // Pixels that are selected already are left as they are. Returns the number
  // of pixels newly marked.
  int markCandidates(int frameId, const float *gradSq, int w, int h, float *map) {
    if (frameId != currentId) {
      ++keyframesWithoutTracks;
      return 0;
    }
    const int nb = neighbors < 0 ? 0 : (neighbors > 4 ? 4 : neighbors);
    const int off = minOffset < 1 ? 1 : minOffset;
    const float minGradSq = minGrad * minGrad;
    static const int sx[4] = {1, -1, -1, 1};
    static const int sy[4] = {1, 1, -1, -1};
    int marked = 0;
    for (const Point &p : currentPoints) {
      if (!std::isfinite(p.x) || !std::isfinite(p.y)) {
        ++tracksOutside;
        continue;
      }
      const int x = static_cast<int>(std::floor(p.x + 0.5f));
      const int y = static_cast<int>(std::floor(p.y + 0.5f));
      if (x < border || y < border || x >= w - border || y >= h - border) {
        ++tracksOutside;
        continue;
      }
      if (map[x + y * w] == 0) {
        map[x + y * w] = 1;
        ++marked;
        ++trackPixels;
      }
      for (int q = 0; q < nb; ++q) {
        int best = -1;
        float bestVal = minGradSq;
        for (int dy = off; dy <= window; ++dy) {
          const int yy = y + sy[q] * dy;
          if (yy < border || yy >= h - border) continue;
          for (int dx = off; dx <= window; ++dx) {
            const int xx = x + sx[q] * dx;
            if (xx < border || xx >= w - border) continue;
            const int idx = xx + yy * w;
            if (map[idx] != 0) continue;
            const float g = gradSq[idx];
            if (g >= bestVal) {
              bestVal = g;
              best = idx;
            }
          }
        }
        if (best >= 0) {
          map[best] = 1;
          ++marked;
          ++neighborPixels;
        }
      }
    }
    return marked;
  }

  // Start poses for the alignment of image `curId`, given that the previous
  // frame DM-VIO tracked was image `prevId`. `prevStep` is the length of the
  // translation between the two frames before, in the scale of the DSO map:
  // it stands in for the unknown length of the MAGSAC++ translation. Nothing
  // is returned unless the two images are consecutive and frames.csv holds a
  // valid model for the pair.
  void motionHypotheses(int prevId, int curId, double prevStep, std::vector<MotionHypothesis> &out) const {
    out.clear();
    if (!motionPrior || curId != prevId + 1) return;
    const std::map<int, RelMotion>::const_iterator it = motions.find(curId);
    if (it == motions.end() || !it->second.valid) return;
    const RelMotion &m = it->second;
    double qn = 0, tn = 0;
    for (int i = 0; i < 4; ++i) qn += m.q[i] * m.q[i];
    for (int i = 0; i < 3; ++i) tn += m.t[i] * m.t[i];
    qn = std::sqrt(qn);
    tn = std::sqrt(tn);
    if (!std::isfinite(qn) || qn < 1e-9 || !std::isfinite(tn)) return;
    if (!std::isfinite(prevStep) || prevStep < 0) prevStep = 0;
    // Rotation of the essential matrix with a translation of the length of
    // the previous step, then the rotation alone.
    const double scales[2] = {tn > 1e-9 ? prevStep / tn : 0.0, 0.0};
    const int count = (scales[0] > 0) ? 2 : 1;
    for (int k = 0; k < count; ++k) {
      MotionHypothesis hyp;
      for (int i = 0; i < 4; ++i) hyp.q[i] = m.q[i] / qn;
      for (int i = 0; i < 3; ++i) hyp.t[i] = scales[count == 2 ? k : 1] * m.t[i];
      out.push_back(hyp);
    }
  }
};

}  // namespace kosha_dmvio
