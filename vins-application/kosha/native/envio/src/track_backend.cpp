// See track_backend.h. Derived from EnVIO's src/core/sl_iekf.cpp (GPLv3).
#include "track_backend.h"

#include <algorithm>
#include <cmath>
#include <sstream>
#include <stdexcept>
#include <unordered_set>

#include <opencv2/imgproc.hpp>

namespace kosha_envio {

namespace {

// Bilinear interpolation with the formula of utils::GetPixelValue. That
// function reads one row and one column past the clamped position, which is
// outside the image on the last row; here the neighbours are clamped too, so
// positions near the border are safe. Inside the image both give the same
// value.
double samplePixel(const cv::Mat &img, double x, double y) {
  if (x < 0) x = 0;
  if (y < 0) y = 0;
  if (x > img.cols - 1) x = img.cols - 1;
  if (y > img.rows - 1) y = img.rows - 1;
  const int x0 = static_cast<int>(std::floor(x));
  const int y0 = static_cast<int>(std::floor(y));
  const int x1 = std::min(x0 + 1, img.cols - 1);
  const int y1 = std::min(y0 + 1, img.rows - 1);
  const double xx = x - x0;
  const double yy = y - y0;
  const uchar *r0 = img.ptr<uchar>(y0);
  const uchar *r1 = img.ptr<uchar>(y1);
  return (1 - xx) * (1 - yy) * r0[x0] + xx * (1 - yy) * r0[x1] + (1 - xx) * yy * r1[x0] +
         xx * yy * r1[x1];
}

M4d inverseRigid(const M4d &T) {
  M4d inv = M4d::Identity();
  inv.block<3, 3>(0, 0) = T.block<3, 3>(0, 0).transpose();
  inv.block<3, 1>(0, 3) = -T.block<3, 3>(0, 0).transpose() * T.block<3, 1>(0, 3);
  return inv;
}

M3d intrinsicMatrix(const std::vector<double> &k) {
  M3d K;
  K << k[0], 0, k[2], 0, k[1], k[3], 0, 0, 1;
  return K;
}

}  // namespace

void TrackBackend::configure(const ros::NodeHandle &n) {
  std::string update, features;
  n.param<std::string>("/envio_node/kosha/update", update, "reprojection");
  n.param<std::string>("/envio_node/kosha/features", features, "all");
  if (update != "reprojection" && update != "photometric")
    throw std::runtime_error("kosha/update must be reprojection or photometric, not " + update);
  if (features != "all" && features != "stereo")
    throw std::runtime_error("kosha/features must be all or stereo, not " + features);
  photometric_ = update == "photometric";
  use_mono_ = features == "all";

  n.param<bool>("/envio_node/kosha/patch_check", patch_check_, photometric_);
  n.param<double>("/envio_node/kosha/ncc_min", ncc_min_, 0.80);
  n.param<double>("/envio_node/kosha/px_std", px_std_, 1.5);
  n.param<double>("/envio_node/kosha/chi2_gate", chi2_gate_, 9.21);
  n.param<double>("/envio_node/kosha/gate_max_fraction", gate_max_fraction_, 0.5);
  n.param<double>("/envio_node/kosha/mono_depth", mono_depth_, 3.0);
  n.param<double>("/envio_node/kosha/mono_idepth_std", mono_idepth_std_, 0.3);
  n.param<int>("/envio_node/kosha/mono_min_obs", mono_min_obs_, 2);
  n.param<int>("/envio_node/kosha/max_rejects", max_rejects_, 2);

  // The same names and defaults as vision_meas::LoadParameters.
  n.param<double>("/envio_node/min_depth", min_depth_, 0.3);
  n.param<double>("/envio_node/max_depth", max_depth_, 20);
  n.param<double>("/envio_node/min_parallax", min_parallax_, 1);

  if (!(px_std_ > 0)) throw std::runtime_error("kosha/px_std must be positive");
  if (!(mono_depth_ > 0) || !(mono_idepth_std_ > 0))
    throw std::runtime_error("kosha/mono_depth and kosha/mono_idepth_std must be positive");
  if (use_mono_ && !f_.is_idepth_)
    throw std::runtime_error("features=all needs inverse_depth=true: a feature without stereo "
                             "depth starts from a prior on the inverse depth");

  // Cameras. The images are undistorted pinhole images, so the intrinsics
  // are used as they are (vision_meas::LoadParameters would first build
  // undistortion maps and derive a new camera matrix).
  std::vector<double> k0, k1;
  std::vector<int> resolution;
  n.getParam("/envio_node/cam0/intrinsics", k0);
  n.getParam("/envio_node/cam1/intrinsics", k1);
  n.getParam("/envio_node/cam0/resolution", resolution);
  if (k0.size() != 4 || k1.size() != 4 || resolution.size() != 2)
    throw std::runtime_error("configuration: malformed camera intrinsics or resolution");
  Kl_ = intrinsicMatrix(k0);
  Kr_ = intrinsicMatrix(k1);
  Kl_inv_ = Kl_.inverse();
  Kr_inv_ = Kr_.inverse();
  width_ = resolution[0];
  height_ = resolution[1];

  // T_cn_cnm1 maps a point of the camera-0 frame into the camera-1 frame
  // (vision_meas calls it T_rl_).
  const Eigen::Isometry3d T_rl = utils::getSE3matrix(n, "/envio_node/cam1/T_cn_cnm1");
  T_rl_ = M4d::Identity();
  T_rl_.block<3, 3>(0, 0) = T_rl.linear();
  T_rl_.block<3, 1>(0, 3) = T_rl.translation();
  T_lr_ = inverseRigid(T_rl_);

  // EnVIO keeps features marg_size_ pixels away from the border because its
  // update samples the image pyramid around them. Without image sampling the
  // whole image can be used.
  margin_ = photometric_ ? f_.marg_size_ : 0.0;
}

std::string TrackBackend::describe() const {
  std::ostringstream ss;
  ss << "update " << (photometric_ ? "photometric" : "reprojection") << ", features "
     << (use_mono_ ? "all" : "stereo") << ", patch_check " << patch_check_ << ", px_std " << px_std_
     << ", chi2_gate " << chi2_gate_ << ", inverse_depth " << f_.is_idepth_ << ", thr_num "
     << f_.thr_num_ << ", max_iter " << f_.max_iter_ << ", margin " << margin_ << " px";
  return ss.str();
}

bool TrackBackend::insideMargin(const V2d &px) const {
  return px(0) > margin_ && px(0) < width_ - margin_ && px(1) > margin_ && px(1) < height_ - margin_;
}

// Depths along the optical axes of the two cameras from one left-right pair,
// as vision_meas::TwoViewTriangulation: lambda0 x_l - lambda1 R_lr x_r = t_lr
// in the least-squares sense. No assumption on the orientation of the
// cameras. The parallax test of vision_meas::processStereoImage (pixel
// distance between the left and the right position, > min_parallax) only
// means something for parallel cameras; here the angle between the two
// viewing rays times the focal length takes its place, which is the same
// quantity for parallel cameras.
bool TrackBackend::triangulateStereo(const V2d &px_l, const V2d &px_r, double &depth_l,
                                     double &depth_r) const {
  const V3d xl = Kl_inv_ * V3d(px_l(0), px_l(1), 1.0);
  const V3d xr = Kr_inv_ * V3d(px_r(0), px_r(1), 1.0);
  const V3d xr_l = T_lr_.block<3, 3>(0, 0) * xr;
  Eigen::Matrix<double, 3, 2> A;
  A.col(0) = xl;
  A.col(1) = -xr_l;
  const V3d t_lr = T_lr_.block<3, 1>(0, 3);
  const M2d AtA = A.transpose() * A;
  const V2d lambda = AtA.ldlt().solve(A.transpose() * t_lr);
  depth_l = lambda(0);
  depth_r = lambda(1);
  if (!std::isfinite(depth_l) || !std::isfinite(depth_r)) return false;

  const double sin_angle = xl.cross(xr_l).norm() / (xl.norm() * xr_l.norm());
  const double parallax_px = Kl_(0, 0) * std::asin(std::min(1.0, sin_angle));
  return min_depth_ <= depth_l && depth_l <= max_depth_ && min_depth_ <= depth_r &&
         depth_r <= max_depth_ && parallax_px > min_parallax_;
}

void TrackBackend::fillIntensity(const std::vector<cv::Mat> &pyr, const V2d &px,
                                 std::vector<std::vector<double>> &intensity) const {
  // The patch EnVIO stores for a feature: pattern pad_ on every pyramid level
  // (sl_iekf::initializeFeatures / trackFeatures).
  intensity.clear();
  for (size_t yy = 0; yy < pyr.size(); yy++) {
    const double dfactor = std::pow(2.0, -static_cast<double>(yy));
    std::vector<double> patch;
    for (int l = 0; l < f_.pad_.rows(); l++)
      patch.push_back(samplePixel(pyr[yy], dfactor * px(0) + f_.pad_(l, 0), dfactor * px(1) + f_.pad_(l, 1)));
    intensity.push_back(patch);
  }
}

void TrackBackend::process(const cv::Mat &img_l, const std::vector<kosha::TrackRecord> &records) {
  if (needsImage() && img_l.empty()) throw std::runtime_error("TrackBackend: image missing");
  if (!img_l.empty() && (img_l.cols != width_ || img_l.rows != height_ || img_l.type() != CV_8UC1))
    throw std::runtime_error("TrackBackend: the camera-0 image does not have the configured size "
                             "or is not 8-bit grayscale");

  // Image pyramid as in sl_iekf::processMeasurement.
  std::vector<cv::Mat> pyr;
  if (!img_l.empty()) {
    for (int yy = 0; yy < f_.max_lvl_; yy++) {
      if (yy == 0) {
        pyr.push_back(img_l);
      } else {
        const double dfactor = std::pow(2.0, -yy);
        cv::Mat img_y;
        cv::resize(img_l, img_y,
                   cv::Size(static_cast<int>(img_l.cols * dfactor), static_cast<int>(img_l.rows * dfactor)),
                   0, 0, cv::INTER_LINEAR);
        pyr.push_back(img_y);
      }
    }
  }

  // Track records of this image.
  PixelMap z0, z1;
  for (const kosha::TrackRecord &rec : records) {
    if (!std::isfinite(rec.x) || !std::isfinite(rec.y)) continue;
    if (rec.cam == 0) z0[rec.id] = V2d(rec.x, rec.y);
    else if (rec.cam == 1) z1[rec.id] = V2d(rec.x, rec.y);
  }
  counters_.frames++;
  counters_.track_records += static_cast<long>(records.size());

  // Number of consecutive images each track has been seen in.
  {
    std::unordered_map<int, int> seen_now;
    seen_now.reserve(z0.size());
    for (const auto &kv : z0) {
      auto it = seen_.find(kv.first);
      seen_now[kv.first] = it == seen_.end() ? 1 : it->second + 1;
    }
    seen_.swap(seen_now);
  }

  // 1. A feature whose id is absent from this image has no measurement: it
  //    leaves the state (EnVIO removes a feature when its projection leaves
  //    the image or fails the patch test; here the front end decides).
  {
    std::vector<int> marg_idx;
    for (int j = 0; j < static_cast<int>(f_.photo_map_.size()); j++) {
      if (z0.find(f_.photo_map_[j].id_) == z0.end()) marg_idx.push_back(j);
    }
    if (!marg_idx.empty()) {
      counters_.dropped_track_end += static_cast<long>(marg_idx.size());
      f_.marginalizeFromIndex(marg_idx);
    }
  }

  // 2. Filter update with the features anchored in the previous image.
  std::vector<char> rejected;
  if (!f_.photo_map_.empty()) {
    if (photometric_) {
      // EnVIO's update, unchanged: intensity residuals between the stored
      // patch of each feature and the current image.
      f_.filterUpdate(pyr, Kl_);
      counters_.updates++;
      counters_.measurements += static_cast<long>(f_.photo_map_.size());
    } else {
      reprojectionUpdate(z0, rejected);
    }
  }
  rejected.resize(f_.photo_map_.size(), 0);

  // 3. Move the anchor of every feature to the current image, at the
  //    tracked position (replaces sl_iekf::trackFeatures).
  reanchor(pyr, z0, z1, rejected);

  // 4. The current pose becomes the "previous image" pose of the state.
  f_.stateReplacement();

  // 5. New features from tracks that are not in the state yet (replaces
  //    sl_iekf::initializeFeatures and the detector of vision_meas).
  createFeatures(pyr, records, z1);

  if (!pyr.empty()) f_.uimg_l_prev_ = pyr[0];
  f_.T0_ = f_.Xi_.block<4, 4>(0, 0);

  // Statistics. The photometric update can remove features on its own, so
  // the list of stereo-created ids is rebuilt from the state.
  {
    std::unordered_map<int, char> still;
    for (const auto &m : f_.photo_map_)
      if (stereo_born_.count(m.id_)) still[m.id_] = 1;
    stereo_born_.swap(still);
  }
  counters_.features_sum += static_cast<long>(f_.photo_map_.size());
  counters_.stereo_features_sum += static_cast<long>(stereo_born_.size());
  counters_.cam0_records += static_cast<long>(z0.size());
  counters_.cam1_records += static_cast<long>(z1.size());
}

// Iterated EKF update with the tracked pixel positions as measurements.
//
// It follows sl_iekf::filterUpdate line by line where the two agree: the
// information-form normal equations over [IMU state (15), previous pose (6),
// one depth per feature], the warp of a feature from the previous image into
// the current one, the Jacobians with respect to the two poses (equal and
// opposite) and to the depth, and the retraction X = Exp(-dx) X_prior.
//
// Differences:
//  * the residual of a feature is z - project(warp(anchor, depth)) in pixels
//    (two rows, noise px_std) in place of the intensity differences of its
//    patch. The Jacobian is the one of filterUpdate with the image gradient
//    (dIx, dIy) replaced by (fx, 0) for the first row and (0, fy) for the
//    second;
//  * one image level, since nothing is sampled from an image;
//  * the right-hand side holds the Gauss-Newton term H (x_i - x_prior) of an
//    iterated EKF, and the depths are relinearized in every iteration
//    (filterUpdate omits both; with max_iter = 1 there is no difference);
//  * a chi-square gate on the innovation of each feature before the first
//    iteration (filterUpdate has no gate; its outlier handling is the patch
//    test of trackFeatures).
void TrackBackend::reprojectionUpdate(const PixelMap &z0, std::vector<char> &rejected) {
  std::vector<nesl::sl_iekf::photometric_map> &pm = f_.photo_map_;
  const int Dx = f_.Dx, Ds = f_.Ds;
  const int M = static_cast<int>(pm.size());
  const int N = static_cast<int>(f_.cov_.cols());
  rejected.assign(M, 0);
  if (N != Dx + Ds + M || f_.cov_.rows() != N)
    throw std::runtime_error("TrackBackend: covariance size does not match the feature list");

  Eigen::LLT<Eigen::MatrixXd> llt_p(f_.cov_);
  if (llt_p.info() != Eigen::Success) {
    Eigen::MatrixXd repaired;
    f_.validateCovMtx(f_.cov_, repaired);
    f_.cov_ = repaired;
    llt_p.compute(f_.cov_);
    if (llt_p.info() != Eigen::Success) {
      counters_.update_failures++;
      return;
    }
  }
  const Eigen::MatrixXd Pinv = llt_p.solve(Eigen::MatrixXd::Identity(N, N));

  // Priors
  const M5d X_p = f_.Xi_;
  const M4d T_p = f_.T0_;
  const V3d ba_p = f_.ba_;
  const V3d bg_p = f_.bg_;
  std::vector<double> depth_p(M);
  for (int j = 0; j < M; j++) depth_p[j] = pm[j].depth_l_;

  const double fx = Kl_(0, 0), fy = Kl_(1, 1);
  const double w = 1.0 / (px_std_ * px_std_);

  struct Lin {
    bool valid = false;
    V2d r = V2d::Zero();
    Eigen::Matrix<double, 2, 6> Hp = Eigen::Matrix<double, 2, 6>::Zero();
    V2d h = V2d::Zero();
  };

  // Residual and Jacobians of every feature at the current iterate.
  auto linearize = [&](std::vector<Lin> &lin) {
    const M4d T_gc0 = f_.T0_ * f_.Tbl_;
    const M3d R_gc0 = T_gc0.block<3, 3>(0, 0);
    const V3d p_gc0 = T_gc0.block<3, 1>(0, 3);
    const M4d T_gc1 = f_.Xi_.block<4, 4>(0, 0) * f_.Tbl_;
    const M4d T_c1g = inverseRigid(T_gc1);
    const M3d R_c1g = T_c1g.block<3, 3>(0, 0);
    const M4d T_c10 = T_c1g * T_gc0;
    const M3d R_c10 = T_c10.block<3, 3>(0, 0);
    const V3d p_c10 = T_c10.block<3, 1>(0, 3);

    lin.assign(M, Lin());
    for (int j = 0; j < M; j++) {
      if (rejected[j]) continue;
      const V2d &z = z0.at(pm[j].id_);
      const V3d uv0_h(pm[j].uv_l_(0), pm[j].uv_l_(1), 1.0);
      const V3d uv0_n = Kl_inv_ * uv0_h;
      const V3d pc0_f = pm[j].depth_l_ * uv0_n;
      V3d pg_f = R_gc0 * pc0_f + p_gc0;
      const V3d pc1_f = R_c10 * pc0_f + p_c10;
      const double X1 = pc1_f(0), Y1 = pc1_f(1), Z1 = pc1_f(2);
      if (!pc1_f.allFinite() || !(Z1 > 1e-3)) continue;  // not in front of the camera
      const double inv_Z1 = 1.0 / Z1;
      const V3d uv1_h = Kl_ * (pc1_f * inv_Z1);

      Eigen::Matrix<double, 2, 3> J;  // d(pixel) / d(point in the current camera)
      J << fx * inv_Z1, 0, -fx * X1 * inv_Z1 * inv_Z1, 0, fy * inv_Z1, -fy * Y1 * inv_Z1 * inv_Z1;

      Lin &l = lin[j];
      l.Hp.block<2, 3>(0, 0) = -J * R_c1g * nesl::Vec2SkewMat(pg_f);
      l.Hp.block<2, 3>(0, 3) = J * R_c1g;
      V3d dp_drho;
      if (f_.is_idepth_) dp_drho = -pc0_f(2) * (R_c10 * pc0_f);
      else dp_drho = R_c10 * uv0_n;
      l.h = J * dp_drho;
      l.r = z - uv1_h.head<2>();
      l.valid = true;
    }
  };

  std::vector<Lin> lin;
  linearize(lin);

  // Chi-square gate at the prior: innovation covariance S = H P H^T + R with
  // H = [Hp (current pose), -Hp (previous pose), h (own depth)].
  int considered = 0;
  for (int j = 0; j < M; j++) {
    if (!lin[j].valid) continue;
    considered++;
    counters_.residual_sq_sum += lin[j].r.squaredNorm();
  }
  if (chi2_gate_ > 0 && considered > 0) {
    const Eigen::MatrixXd &P = f_.cov_;
    const M6d P_rel = P.block<6, 6>(0, 0) + P.block<6, 6>(Dx, Dx) - P.block<6, 6>(0, Dx) - P.block<6, 6>(Dx, 0);
    std::vector<int> failed;
    for (int j = 0; j < M; j++) {
      if (!lin[j].valid) continue;
      const int c = Dx + Ds + j;
      const Lin &l = lin[j];
      const V6d p_f = P.block<6, 1>(0, c) - P.block<6, 1>(Dx, c);
      const V2d Hp_pf = l.Hp * p_f;
      M2d S = l.Hp * P_rel * l.Hp.transpose() + Hp_pf * l.h.transpose() + l.h * Hp_pf.transpose() +
              P(c, c) * (l.h * l.h.transpose());
      S(0, 0) += px_std_ * px_std_;
      S(1, 1) += px_std_ * px_std_;
      const double gamma = l.r.dot(S.ldlt().solve(l.r));
      if (!(gamma <= chi2_gate_)) failed.push_back(j);
    }
    if (static_cast<double>(failed.size()) > gate_max_fraction_ * considered) {
      // More rejections than a gate can explain by outliers: the predicted
      // state is off (for example right after the initialization). Use all.
      counters_.gate_overridden++;
    } else {
      for (int j : failed) rejected[j] = 1;
      counters_.gate_rejected += static_cast<long>(failed.size());
    }
  }

  Eigen::VectorXd delx = Eigen::VectorXd::Zero(N);
  Eigen::MatrixXd A;
  Eigen::LLT<Eigen::MatrixXd> llt_a;
  bool solved = false;
  double cost_prev = -1.0;
  long used_last = 0;

  auto restore = [&]() {
    f_.Xi_ = X_p;
    f_.T0_ = T_p;
    for (int j = 0; j < M; j++) pm[j].depth_l_ = depth_p[j];
  };

  const int max_iter = std::max(1, f_.max_iter_);
  for (int iter = 0; iter < max_iter; iter++) {
    if (iter > 0) linearize(lin);

    A = Pinv;
    Eigen::VectorXd b = Eigen::VectorXd::Zero(N);
    double cost = 0;
    long used = 0;
    const V6d d_pose = delx.segment<6>(0) - delx.segment<6>(Dx);
    for (int j = 0; j < M; j++) {
      if (rejected[j] || !lin[j].valid) continue;
      const Lin &l = lin[j];
      const int c = Dx + Ds + j;
      // residual of the linearized measurement about the prior
      const V2d rr = l.r + l.Hp * d_pose + l.h * delx(c);
      const M6d HtH = w * (l.Hp.transpose() * l.Hp);
      const V6d Hth = w * (l.Hp.transpose() * l.h);
      const V6d g = w * (l.Hp.transpose() * rr);

      A.block<6, 6>(0, 0) += HtH;
      A.block<6, 6>(Dx, Dx) += HtH;
      A.block<6, 6>(0, Dx) -= HtH;
      A.block<6, 6>(Dx, 0) -= HtH;
      A.block<6, 1>(0, c) += Hth;
      A.block<6, 1>(Dx, c) -= Hth;
      A.block<1, 6>(c, 0) += Hth.transpose();
      A.block<1, 6>(c, Dx) -= Hth.transpose();
      A(c, c) += w * l.h.dot(l.h);

      b.segment<6>(0) += g;
      b.segment<6>(Dx) -= g;
      b(c) += w * l.h.dot(rr);

      cost += l.r.squaredNorm();
      used++;
    }
    if (used == 0) {
      solved = false;
      break;
    }

    llt_a.compute(A);
    if (llt_a.info() != Eigen::Success) {
      solved = false;
      break;
    }
    const Eigen::VectorXd delx_new = llt_a.solve(b);
    if (!delx_new.allFinite()) {
      solved = false;
      break;
    }
    delx = delx_new;
    solved = true;
    used_last = used;

    // State update, as in filterUpdate: X = Exp(-dx) X_prior.
    M5d del_X;
    const V9d xi_x = -delx.segment<9>(0);
    f_.Exp_sed3(xi_x, del_X);
    f_.Xi_ = del_X * X_p;
    M4d del_T;
    const V6d xi_t = -delx.segment<6>(Dx);
    f_.Exp_se3(xi_t, del_T);
    f_.T0_ = del_T * T_p;
    for (int j = 0; j < M; j++) {
      const double d = delx(Dx + Ds + j);
      if (f_.is_idepth_) pm[j].depth_l_ = 1.0 / (1.0 / depth_p[j] + d);
      else pm[j].depth_l_ = depth_p[j] + d;
    }

    if (cost_prev >= 0 && cost > 0 && std::fabs(cost - cost_prev) / cost < f_.thr_stop_) break;
    cost_prev = cost;
  }

  if (!solved) {
    // No measurement, or the normal matrix was not positive definite: the
    // state and the covariance stay at the prediction.
    restore();
    if (considered > 0) counters_.update_failures++;
    return;
  }

  f_.ba_ = ba_p - delx.segment<3>(9);
  f_.bg_ = bg_p - delx.segment<3>(12);
  const Eigen::MatrixXd cov_new = llt_a.solve(Eigen::MatrixXd::Identity(N, N));
  f_.validateCovMtx(cov_new, f_.cov_);
  counters_.updates++;
  counters_.measurements += used_last;
}

// Replaces sl_iekf::trackFeatures. EnVIO moves the anchor of a feature to the
// pixel its updated 3D position projects to, and keeps the feature if the
// patch there still looks like the patch in the previous image. Here the
// anchor moves to the pixel the front end tracked the feature to; the depth
// along the optical axis is the one of the updated 3D position.
void TrackBackend::reanchor(const std::vector<cv::Mat> &pyr, const PixelMap &z0, const PixelMap &z1,
                            const std::vector<char> &rejected) {
  std::vector<nesl::sl_iekf::photometric_map> &pm = f_.photo_map_;
  const int N_d = static_cast<int>(pm.size());
  if (N_d == 0) return;

  const M4d T_gc0 = f_.T0_ * f_.Tbl_;
  const M4d T_gc1 = f_.Xi_.block<4, 4>(0, 0) * f_.Tbl_;
  const M4d T_c10 = inverseRigid(T_gc1) * T_gc0;
  const M3d R_c10 = T_c10.block<3, 3>(0, 0);
  const V3d p_c10 = T_c10.block<3, 1>(0, 3);

  std::vector<int> marg_idx;
  for (int j = 0; j < N_d; j++) {
    nesl::sl_iekf::photometric_map &m = pm[j];
    const V2d z = z0.at(m.id_);

    // warp the feature with the updated state
    const V3d uv0_h(m.uv_l_(0), m.uv_l_(1), 1.0);
    const V3d pc0_f = m.depth_l_ * (Kl_inv_ * uv0_h);
    const V3d pc1_f = R_c10 * pc0_f + p_c10;
    const double Z1 = pc1_f(2);

    bool keep = true;
    if (rejected[j]) {
      keep = false;  // counted by the gate
    } else if (!pc1_f.allFinite() || !(Z1 > 0)) {
      keep = false;
      counters_.dropped_depth++;
    } else if (!insideMargin(z)) {
      keep = false;
      counters_.dropped_margin++;
    } else if (patch_check_) {
      // The two tests of sl_iekf::trackFeatures, evaluated at the tracked
      // position: intensity change of the centre pixel and normalized cross
      // correlation of the 13 x 13 neighbourhoods in the two images.
      const double intensity_new = samplePixel(pyr[0], z(0), z(1));
      const int patch_size = 6;
      const int n_pixel = (2 * patch_size + 1) * (2 * patch_size + 1);
      Eigen::VectorXd I0(n_pixel), I1(n_pixel);
      int cnt = 0;
      for (int x = -patch_size; x <= patch_size; x++) {
        for (int y = -patch_size; y <= patch_size; y++) {
          I0(cnt) = samplePixel(f_.uimg_l_prev_, uv0_h(0) + x, uv0_h(1) + y);
          I1(cnt) = samplePixel(pyr[0], z(0) + x, z(1) + y);
          cnt++;
        }
      }
      const double I0_mean = I0.mean(), I1_mean = I1.mean();
      const double N0 = (I0.array() - I0_mean).matrix().dot((I1.array() - I1_mean).matrix());
      const double D0 = (I0.array() - I0_mean).square().sum();
      const double D1 = (I1.array() - I1_mean).square().sum();
      const double ncc = N0 / std::sqrt(D0 * D1);
      const bool same_patch = std::fabs(intensity_new - m.intensity_[0][f_.idx_center_]) < f_.max_diff_ &&
                              ncc > ncc_min_;  // false for NaN (flat patch)
      if (!same_patch) {
        keep = false;
        counters_.dropped_patch++;
      }
    }

    if (!keep) {
      marg_idx.push_back(j);
      rejects_[m.id_]++;
      continue;
    }

    // 3D position with the anchor at the tracked pixel
    const V3d pc1_z = Z1 * (Kl_inv_ * V3d(z(0), z(1), 1.0));
    const V3d pr1_f = T_rl_.block<3, 3>(0, 0) * pc1_z + T_rl_.block<3, 1>(0, 3);

    m.depth_l_ = Z1;
    m.depth_r_ = pr1_f(2);
    if (!pyr.empty()) fillIntensity(pyr, z, m.intensity_);
    m.life_time_ += 1;
    m.uv_l_ = z;
    auto it1 = z1.find(m.id_);
    if (it1 != z1.end()) {
      m.uv_r_ = it1->second;
    } else {
      const V3d uv_r1_h = Kr_ * (pr1_f / pr1_f(2));
      m.uv_r_ = uv_r1_h.head<2>();
    }
    m.pg_f_ = T_gc1.block<3, 3>(0, 0) * pc1_z + T_gc1.block<3, 1>(0, 3);
  }

  if (!marg_idx.empty()) f_.marginalizeFromIndex(marg_idx);
}

// Replaces vision_meas::processStereoImage (where features come from) and
// sl_iekf::initializeFeatures (how they enter the state).
//
// EnVIO creates a feature only with a depth triangulated from the two
// cameras. A track with a camera-1 record is handled the same way. A track
// without one (the majority on a rig whose cameras share only a strip of
// their views) enters, if features=all, with a prior on its inverse depth:
// the median depth of the features in the state and a standard deviation
// wide enough to reach from about one metre to infinity. Its depth then
// becomes observable through the motion between images, by the same update
// as every other feature.
void TrackBackend::createFeatures(const std::vector<cv::Mat> &pyr,
                                  const std::vector<kosha::TrackRecord> &records, const PixelMap &z1) {
  std::vector<nesl::sl_iekf::photometric_map> &pm = f_.photo_map_;
  int capacity = f_.thr_num_ - static_cast<int>(pm.size());

  std::unordered_set<int> in_state;
  in_state.reserve(pm.size() * 2 + 1);
  for (const auto &m : pm) in_state.insert(m.id_);

  struct Candidate {
    int id;
    V2d uv_l, uv_r;
    double depth_l, depth_r, variance;
    bool stereo;
  };
  std::vector<Candidate> stereo_c, mono_c;

  // Prior depth of a feature without stereo: median over the features that
  // have been in the state for at least three images.
  double prior_depth = mono_depth_;
  {
    std::vector<double> depths;
    for (const auto &m : pm)
      if (m.life_time_ >= 3 && std::isfinite(m.depth_l_) && m.depth_l_ > 0) depths.push_back(m.depth_l_);
    if (depths.size() >= 5) {
      std::nth_element(depths.begin(), depths.begin() + depths.size() / 2, depths.end());
      prior_depth = depths[depths.size() / 2];
    }
  }
  prior_depth = std::min(std::max(prior_depth, min_depth_), max_depth_);
  const double prior_rho = 1.0 / prior_depth;
  const double mono_std = std::max(mono_idepth_std_, 0.5 * prior_rho);

  for (const kosha::TrackRecord &rec : records) {
    if (rec.cam != 0 || !std::isfinite(rec.x) || !std::isfinite(rec.y)) continue;
    if (in_state.count(rec.id)) continue;
    auto rj = rejects_.find(rec.id);
    if (rj != rejects_.end() && rj->second >= max_rejects_) continue;
    const V2d uv(rec.x, rec.y);
    if (!insideMargin(uv)) continue;

    Candidate c;
    c.id = rec.id;
    c.uv_l = uv;
    auto it1 = z1.find(rec.id);
    if (it1 != z1.end()) {
      double d_l = 0, d_r = 0;
      if (triangulateStereo(uv, it1->second, d_l, d_r)) {
        c.uv_r = it1->second;
        c.depth_l = d_l;
        c.depth_r = d_r;
        c.variance = f_.rho_var0_;  // P0/idepth or P0/depth, as EnVIO
        c.stereo = true;
        stereo_c.push_back(c);
        continue;
      }
      if (capacity > 0) counters_.stereo_bad_depth++;
    }
    if (!use_mono_) continue;
    auto seen = seen_.find(rec.id);
    if (seen == seen_.end() || seen->second < mono_min_obs_) continue;
    c.depth_l = prior_depth;
    c.variance = mono_std * mono_std;
    c.stereo = false;
    const V3d pc = prior_depth * (Kl_inv_ * V3d(uv(0), uv(1), 1.0));
    const V3d pr = T_rl_.block<3, 3>(0, 0) * pc + T_rl_.block<3, 1>(0, 3);
    c.depth_r = pr(2);
    const V3d uv_r_h = Kr_ * (pr / pr(2));
    c.uv_r = uv_r_h.head<2>();
    mono_c.push_back(c);
  }

  // Features with a measured depth first; the track files list the tracks
  // of camera 0 in a fixed order, which is kept.
  std::vector<Candidate> chosen;
  for (const Candidate &c : stereo_c)
    if (static_cast<int>(chosen.size()) < capacity) chosen.push_back(c);
  for (const Candidate &c : mono_c)
    if (static_cast<int>(chosen.size()) < capacity) chosen.push_back(c);
  if (chosen.empty()) return;

  const M4d T_gc = f_.Xi_.block<4, 4>(0, 0) * f_.Tbl_;
  for (const Candidate &c : chosen) {
    nesl::sl_iekf::photometric_map feature;
    feature.life_time_ = 1;
    feature.uv_l_ = c.uv_l;
    feature.uv_r_ = c.uv_r;
    feature.depth_l_ = c.depth_l;
    feature.depth_r_ = c.depth_r;
    if (!pyr.empty()) fillIntensity(pyr, c.uv_l, feature.intensity_);
    const V3d pc_f = c.depth_l * (Kl_inv_ * V3d(c.uv_l(0), c.uv_l(1), 1.0));
    feature.pg_f_ = T_gc.block<3, 3>(0, 0) * pc_f + T_gc.block<3, 1>(0, 3);
    feature.id_ = c.id;
    pm.push_back(feature);
    if (c.stereo) {
      stereo_born_[c.id] = 1;
      counters_.stereo_inits++;
    } else {
      counters_.mono_inits++;
    }
  }

  // Augment the covariance as sl_iekf::initializeFeatures: the new depths
  // are uncorrelated with the rest of the state.
  const int csize = static_cast<int>(f_.cov_.cols());
  const int M_new = static_cast<int>(chosen.size());
  f_.cov_.conservativeResizeLike(Eigen::MatrixXd::Zero(csize + M_new, csize + M_new));
  for (int i = 0; i < M_new; i++) f_.cov_(csize + i, csize + i) = chosen[i].variance;
}

}  // namespace kosha_envio
