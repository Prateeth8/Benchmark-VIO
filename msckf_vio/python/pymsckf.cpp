// Python bindings of the ROS-free MSCKF (msckf_vio/msckf_core.h).
//
//   import pymsckf
//   vio = pymsckf.Msckf(T_imu_cam0, T_imu_cam1, {"noise_feature": 0.035, ...})
//   vio.feed_imu(t, gyro, accel)          # arrays (N,), (N,3), (N,3)
//   if vio.feed_features(t, ids, obs):    # obs (M,4): u0 v0 u1 v1, NaN = no cam1
//       state = vio.state()

#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

#include <pybind11/eigen.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <msckf_vio/msckf_core.h>

namespace py = pybind11;
using msckf_vio::MsckfConfig;
using msckf_vio::MsckfCore;

namespace {

typedef py::array_t<double, py::array::c_style | py::array::forcecast> ArrayD;
typedef py::array_t<long long, py::array::c_style | py::array::forcecast> ArrayI;

// Rigid transform from a 4x4 matrix; the rotation must be orthonormal.
Eigen::Isometry3d toIsometry(const Eigen::Matrix4d& T, const char* name) {
  const Eigen::Matrix3d R = T.block<3, 3>(0, 0);
  if (!T.allFinite() ||
      (R * R.transpose() - Eigen::Matrix3d::Identity()).norm() > 1e-6 ||
      std::abs(R.determinant() - 1.0) > 1e-6)
    throw std::invalid_argument(std::string(name) + " is not a rigid transform");
  Eigen::Isometry3d out = Eigen::Isometry3d::Identity();
  out.linear() = R;
  out.translation() = T.block<3, 1>(0, 3);
  return out;
}

MsckfConfig makeConfig(const Eigen::Matrix4d& T_imu_cam0,
    const Eigen::Matrix4d& T_imu_cam1, const py::dict& options) {
  MsckfConfig c;
  // T_imu_cam: pose of the camera in the IMU frame (p_imu = T_imu_cam p_cam).
  const Eigen::Isometry3d T_i_c0 = toIsometry(T_imu_cam0, "T_imu_cam0");
  const Eigen::Isometry3d T_i_c1 = toIsometry(T_imu_cam1, "T_imu_cam1");
  c.T_cam0_imu = T_i_c0.inverse();
  c.T_cam1_cam0 = T_i_c1.inverse() * T_i_c0;

  for (auto item : options) {
    const std::string key = py::cast<std::string>(item.first);
    py::handle v = item.second;
    if (key == "position_std_threshold") c.position_std_threshold = py::cast<double>(v);
    else if (key == "rotation_threshold") c.rotation_threshold = py::cast<double>(v);
    else if (key == "translation_threshold") c.translation_threshold = py::cast<double>(v);
    else if (key == "tracking_rate_threshold") c.tracking_rate_threshold = py::cast<double>(v);
    else if (key == "feature_translation_threshold") c.feature_translation_threshold = py::cast<double>(v);
    else if (key == "mono_feature_translation_threshold") c.mono_feature_translation_threshold = py::cast<double>(v);
    else if (key == "noise_gyro") c.noise_gyro = py::cast<double>(v);
    else if (key == "noise_acc") c.noise_acc = py::cast<double>(v);
    else if (key == "noise_gyro_bias") c.noise_gyro_bias = py::cast<double>(v);
    else if (key == "noise_acc_bias") c.noise_acc_bias = py::cast<double>(v);
    else if (key == "noise_feature") c.noise_feature = py::cast<double>(v);
    else if (key == "initial_velocity") c.initial_velocity = py::cast<Eigen::Vector3d>(v);
    else if (key == "initial_cov_velocity") c.initial_cov_velocity = py::cast<double>(v);
    else if (key == "initial_cov_gyro_bias") c.initial_cov_gyro_bias = py::cast<double>(v);
    else if (key == "initial_cov_acc_bias") c.initial_cov_acc_bias = py::cast<double>(v);
    else if (key == "initial_cov_extrinsic_rotation") c.initial_cov_extrinsic_rotation = py::cast<double>(v);
    else if (key == "initial_cov_extrinsic_translation") c.initial_cov_extrinsic_translation = py::cast<double>(v);
    else if (key == "initial_cov_orientation") c.initial_cov_orientation = py::cast<double>(v);
    else if (key == "max_cam_state_size") c.max_cam_state_size = py::cast<int>(v);
    else if (key == "max_jacobian_rows") c.max_jacobian_rows = py::cast<int>(v);
    else if (key == "init_window") c.init_window = py::cast<double>(v);
    else if (key == "init_max_gyro_bias") c.init_max_gyro_bias = py::cast<double>(v);
    else throw std::invalid_argument("unknown MSCKF option '" + key + "'");
  }
  if (c.max_cam_state_size < 5 || c.max_cam_state_size > 90)
    throw std::invalid_argument("max_cam_state_size must be within 5..90");
  if (!(c.init_window > 0.0))
    throw std::invalid_argument("init_window must be positive");
  return c;
}

class PyMsckf {
 public:
  PyMsckf(const Eigen::Matrix4d& T_imu_cam0, const Eigen::Matrix4d& T_imu_cam1,
      const py::dict& options)
    : core_(makeConfig(T_imu_cam0, T_imu_cam1, options)) {}

  void feedImu(const ArrayD& t, const ArrayD& gyro, const ArrayD& accel) {
    if (t.ndim() != 1 || gyro.ndim() != 2 || accel.ndim() != 2 ||
        gyro.shape(1) != 3 || accel.shape(1) != 3 ||
        gyro.shape(0) != t.shape(0) || accel.shape(0) != t.shape(0))
      throw std::invalid_argument("feed_imu expects t (N,), gyro (N,3), accel (N,3)");
    auto tt = t.unchecked<1>();
    auto g = gyro.unchecked<2>();
    auto a = accel.unchecked<2>();
    for (py::ssize_t i = 0; i < t.shape(0); ++i) {
      if (tt(i) <= last_imu_time_)
        throw std::invalid_argument("IMU timestamps must increase");
      last_imu_time_ = tt(i);
      core_.feedImu(tt(i), Eigen::Vector3d(g(i, 0), g(i, 1), g(i, 2)),
          Eigen::Vector3d(a(i, 0), a(i, 1), a(i, 2)));
    }
  }

  bool feedFeatures(double t, const ArrayI& ids, const ArrayD& obs) {
    if (ids.ndim() != 1 || obs.ndim() != 2 || obs.shape(1) != 4 ||
        obs.shape(0) != ids.shape(0))
      throw std::invalid_argument("feed_features expects ids (M,), observations (M,4)");
    auto id = ids.unchecked<1>();
    auto o = obs.unchecked<2>();
    std::vector<msckf_vio::FeatureMeasurement> features;
    features.reserve(ids.shape(0));
    for (py::ssize_t i = 0; i < ids.shape(0); ++i) {
      if (!std::isfinite(o(i, 0)) || !std::isfinite(o(i, 1)))
        throw std::invalid_argument("a cam0 measurement is not finite");
      msckf_vio::FeatureMeasurement m;
      m.id = id(i);
      m.u0 = o(i, 0);
      m.v0 = o(i, 1);
      m.u1 = o(i, 2);
      m.v1 = o(i, 3);
      features.push_back(m);
    }
    py::gil_scoped_release release;
    return core_.feedFeatures(t, features);
  }

  py::dict state() const {
    py::dict d;
    d["initialized"] = core_.isInitialized();
    d["time"] = core_.time();
    d["R_world_imu"] = core_.rotation();
    d["position"] = core_.position();
    d["velocity"] = core_.velocity();
    d["gyro_bias"] = core_.gyroBias();
    d["acc_bias"] = core_.accBias();
    d["R_cam0_imu"] = core_.rotationImuCam0();
    d["p_imu_cam0"] = core_.positionCam0Imu();
    d["position_std"] = core_.positionStd();
    d["orientation_std"] = core_.orientationStd();
    d["gravity"] = core_.gravity();
    d["num_cam_states"] = core_.numCamStates();
    d["num_features"] = core_.numMapFeatures();
    return d;
  }

  py::dict counters() const {
    const MsckfCore::Counters& c = core_.counters();
    py::dict d;
    d["frames"] = c.frames;
    d["imu_samples"] = c.imu_samples;
    d["features_used"] = c.features_used;
    d["features_gated"] = c.features_gated;
    d["features_invalid"] = c.features_invalid;
    d["updates"] = c.updates;
    d["update_rows"] = c.update_rows;
    d["large_updates"] = c.large_updates;
    d["online_resets"] = c.online_resets;
    d["stereo_observations"] = c.stereo_observations;
    d["mono_observations"] = c.mono_observations;
    return d;
  }

  Eigen::MatrixXd featurePositions() const {
    const std::vector<Eigen::Vector3d> points = core_.featurePositions();
    Eigen::MatrixXd out(points.size(), 3);
    for (size_t i = 0; i < points.size(); ++i) out.row(i) = points[i].transpose();
    return out;
  }

 private:
  MsckfCore core_;
  double last_imu_time_ = -1e300;
};

}  // namespace

PYBIND11_MODULE(pymsckf, m) {
  m.doc() = "Stereo MSCKF (KumarRobotics msckf_vio) without ROS";
  py::class_<PyMsckf>(m, "Msckf")
    .def(py::init<const Eigen::Matrix4d&, const Eigen::Matrix4d&, const py::dict&>(),
         py::arg("T_imu_cam0"), py::arg("T_imu_cam1"), py::arg("options") = py::dict(),
         "T_imu_cam: 4x4 pose of the camera in the IMU frame. options: the "
         "fields of msckf_vio::MsckfConfig by name.")
    .def("feed_imu", &PyMsckf::feedImu, py::arg("t"), py::arg("gyro"), py::arg("accel"),
         "Buffer IMU samples: t [s] (N,), gyro [rad/s] (N,3), accel [m/s^2] (N,3).")
    .def("feed_features", &PyMsckf::feedFeatures, py::arg("t"), py::arg("ids"),
         py::arg("observations"),
         "Process one stereo pair: ids (M,), observations (M,4) = u0 v0 u1 v1 in "
         "normalized coordinates, u1 v1 NaN without a cam1 measurement. Returns "
         "False while the filter is not initialized (the frame is ignored).")
    .def("state", &PyMsckf::state)
    .def("counters", &PyMsckf::counters)
    .def("feature_positions", &PyMsckf::featurePositions);
}
