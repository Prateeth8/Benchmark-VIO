/*
 * COPYRIGHT AND PERMISSION NOTICE
 * Penn Software MSCKF_VIO
 * Copyright (C) 2017 The Trustees of the University of Pennsylvania
 * All rights reserved.
 */

// The filter of msckf_vio.h without ROS: parameters come from a struct,
// IMU samples and feature measurements are passed in by function calls and
// the state is read back by accessors. The filter equations are those of
// src/msckf_vio.cpp; the differences are listed in src/msckf_core.cpp.

#ifndef MSCKF_VIO_CORE_H
#define MSCKF_VIO_CORE_H

#include <map>
#include <vector>
#include <Eigen/Dense>
#include <Eigen/Geometry>

#include "imu_state.h"
#include "cam_state.h"
#include "feature.hpp"

namespace msckf_vio {

/*
 * @brief MsckfConfig The parameters msckf_vio.cpp reads from the
 *    ROS parameter server. The defaults are those of
 *    launch/msckf_vio_euroc.launch unless noted.
 */
struct MsckfConfig {
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW

  // Online reset when the standard deviation of the position
  // exceeds this value [m]. Nonpositive: never reset.
  double position_std_threshold = 8.0;

  // Keyframe selection when camera states are pruned.
  double rotation_threshold = 0.2618;
  double translation_threshold = 0.4;
  double tracking_rate_threshold = 0.5;

  // Translation [m] required before a feature is triangulated.
  // Stereo features carry their own baseline (-1: no requirement,
  // as in the launch file). Features seen by cam0 only need
  // motion (0.2 is the default of Feature::OptimizationConfig).
  double feature_translation_threshold = -1.0;
  double mono_feature_translation_threshold = 0.2;

  // Standard deviations of the continuous-time IMU noise and of a
  // normalized feature measurement.
  double noise_gyro = 0.005;
  double noise_acc = 0.05;
  double noise_gyro_bias = 0.001;
  double noise_acc_bias = 0.01;
  double noise_feature = 0.035;

  Eigen::Vector3d initial_velocity = Eigen::Vector3d::Zero();

  // Initial covariances (variances).
  double initial_cov_velocity = 0.25;
  double initial_cov_gyro_bias = 0.01;
  double initial_cov_acc_bias = 0.01;
  double initial_cov_extrinsic_rotation = 3.0462e-4;
  double initial_cov_extrinsic_translation = 2.5e-5;
  // Not a parameter of msckf_vio.cpp, where it is 0 (the start is
  // assumed to be at rest, so that gravity gives roll and pitch
  // exactly).
  double initial_cov_orientation = 0.0;

  int max_cam_state_size = 20;

  // Upper bound on the rows of the measurement Jacobian of one
  // update of lost features (1500 in msckf_vio.cpp).
  int max_jacobian_rows = 1500;

  // T_cam0_imu takes a vector from the IMU frame to the cam0 frame
  // (Kalibr: cam0/T_cam_imu). T_cam1_cam0 takes a vector from the
  // cam0 frame to the cam1 frame (Kalibr: cam1/T_cn_cnm1).
  Eigen::Isometry3d T_cam0_imu = Eigen::Isometry3d::Identity();
  Eigen::Isometry3d T_cam1_cam0 = Eigen::Isometry3d::Identity();

  // Initialization of gravity and gyro bias. msckf_vio.cpp averages
  // the first 200 IMU messages; here the samples of the last
  // `init_window` seconds before a frame are averaged, and the
  // first frame with a full window starts the filter.
  double init_window = 1.0;
  // If the mean angular rate of the window exceeds this value
  // [rad/s], the device was turning: the gyro bias starts at zero
  // instead of at the mean. Nonpositive: always use the mean.
  double init_max_gyro_bias = 0.03;
};

struct ImuSample {
  double time;
  Eigen::Vector3d gyro;
  Eigen::Vector3d acc;
};

/*
 * @brief FeatureMeasurement One feature on the current stereo pair in
 *    normalized coordinates (identity intrinsic matrix). u1 and v1
 *    are NaN if the feature has no cam1 measurement.
 */
struct FeatureMeasurement {
  long long int id;
  double u0, v0, u1, v1;
};

/*
 * @brief MsckfCore Implements the algorithm in
 *    Anatasios I. Mourikis, and Stergios I. Roumeliotis,
 *    "A Multi-State Constraint Kalman Filter for Vision-aided
 *    Inertial Navigation",
 *    http://www.ee.ucr.edu/~mourikis/tech_reports/TR_MSCKF.pdf
 *
 *    The static members of IMUState, CAMState and Feature hold
 *    parameters, so there can be one filter per process.
 */
class MsckfCore {
  public:
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW

    explicit MsckfCore(const MsckfConfig& config);
    MsckfCore(const MsckfCore&) = delete;
    MsckfCore operator=(const MsckfCore&) = delete;

    /*
     * @brief feedImu Buffer one IMU sample (time [s], angular
     *    velocity [rad/s], linear acceleration [m/s^2]). Samples
     *    must arrive in time order.
     */
    void feedImu(const double& time,
        const Eigen::Vector3d& gyro, const Eigen::Vector3d& acc);

    /*
     * @brief feedFeatures Process the features of one stereo pair
     *    taken at `time`. All IMU samples up to that time must have
     *    been fed.
     * @return False while the filter waits for a full window of
     *    IMU samples to initialize gravity; the frame is ignored.
     */
    bool feedFeatures(const double& time,
        const std::vector<FeatureMeasurement>& features);

    bool isInitialized() const { return is_gravity_set; }

    // Pose of the IMU in the world frame (z up): the rotation takes
    // a vector from the IMU frame to the world frame.
    Eigen::Matrix3d rotation() const;
    const Eigen::Vector3d& position() const {
      return state_server.imu_state.position;
    }
    const Eigen::Vector3d& velocity() const {
      return state_server.imu_state.velocity;
    }
    const Eigen::Vector3d& gyroBias() const {
      return state_server.imu_state.gyro_bias;
    }
    const Eigen::Vector3d& accBias() const {
      return state_server.imu_state.acc_bias;
    }
    double time() const { return state_server.imu_state.time; }
    // Estimated extrinsics: rotation taking a vector from the IMU
    // frame to the cam0 frame, and the cam0 position in the IMU frame.
    const Eigen::Matrix3d& rotationImuCam0() const {
      return state_server.imu_state.R_imu_cam0;
    }
    const Eigen::Vector3d& positionCam0Imu() const {
      return state_server.imu_state.t_cam0_imu;
    }
    // Standard deviation of the position [m] and orientation [rad].
    Eigen::Vector3d positionStd() const;
    Eigen::Vector3d orientationStd() const;
    Eigen::Vector3d gravity() const { return IMUState::gravity; }

    int numCamStates() const { return state_server.cam_states.size(); }
    int numMapFeatures() const { return map_server.size(); }
    // World positions of the features that are triangulated.
    std::vector<Eigen::Vector3d> featurePositions() const;

    /*
     * @brief Counters Totals since construction.
     */
    struct Counters {
      long long int frames = 0;            // frames processed
      long long int imu_samples = 0;       // IMU samples propagated
      // Times a feature track entered an update (when it was lost or when
      // camera states it was seen from were pruned) / was rejected by gating.
      long long int features_used = 0;
      long long int features_gated = 0;
      long long int features_invalid = 0;  // too short, no motion, bad triangulation
      long long int updates = 0;           // measurement updates with rows
      long long int update_rows = 0;       // rows of all updates before QR
      long long int large_updates = 0;     // "update change is too large"
      long long int online_resets = 0;
      // Observations added, by kind.
      long long int stereo_observations = 0;
      long long int mono_observations = 0;
    };
    const Counters& counters() const { return counters_; }

  private:
    /*
     * @brief StateServer Store one IMU states and several
     *    camera states for constructing measurement
     *    model.
     */
    struct StateServer {
      IMUState imu_state;
      CamStateServer cam_states;

      // State covariance matrix
      Eigen::MatrixXd state_cov;
      Eigen::Matrix<double, 12, 12> continuous_noise_cov;
    };

    void resetStateCovariance();

    /*
     * @brief initializeGravityAndBias
     *    Initialize the gyro bias and initial orientation
     *    based on the IMU samples of the window before `time`.
     * @return False if the buffer does not yet span the window.
     */
    bool initializeGravityAndBias(const double& time);

    // Filter related functions
    // Propogate the state
    void batchImuProcessing(
        const double& time_bound);
    void processModel(const double& time,
        const Eigen::Vector3d& m_gyro,
        const Eigen::Vector3d& m_acc);
    void predictNewState(const double& dt,
        const Eigen::Vector3d& gyro,
        const Eigen::Vector3d& acc);

    // Measurement update
    void stateAugmentation(const double& time);
    void addFeatureObservations(
        const std::vector<FeatureMeasurement>& features);
    // This function is used to compute the measurement Jacobian
    // for a single feature observed at a single camera frame.
    // The rows of cam1 are zero if the observation has no cam1
    // measurement.
    void measurementJacobian(const StateIDType& cam_state_id,
        const FeatureIDType& feature_id,
        Eigen::Matrix<double, 4, 6>& H_x,
        Eigen::Matrix<double, 4, 3>& H_f,
        Eigen::Vector4d& r);
    // This function computes the Jacobian of all measurements viewed
    // in the given camera states of this feature.
    void featureJacobian(const FeatureIDType& feature_id,
        const std::vector<StateIDType>& cam_state_ids,
        Eigen::MatrixXd& H_x, Eigen::VectorXd& r);
    void measurementUpdate(const Eigen::MatrixXd& H,
        const Eigen::VectorXd& r);
    bool gatingTest(const Eigen::MatrixXd& H,
        const Eigen::VectorXd&r, const int& dof);
    void removeLostFeatures();
    void findRedundantCamStates(
        std::vector<StateIDType>& rm_cam_state_ids);
    void pruneCamStateBuffer();
    // Reset the system online if the uncertainty is too large.
    void onlineReset();

    // Number of measurement rows of the given observations of
    // a feature: 4 with a cam1 measurement, 2 without.
    int measurementRows(const Feature& feature,
        const std::vector<StateIDType>& cam_state_ids) const;
    // Triangulate the feature if it has not been. Features with
    // a cam1 measurement need no motion, the others do.
    bool initializeFeature(Feature& feature);

    MsckfConfig config;

    // Chi squared test table.
    std::map<int, double> chi_squared_test_table;

    // State vector
    StateServer state_server;
    // Maximum number of camera states
    int max_cam_state_size;

    // Features used
    MapServer map_server;

    // IMU data buffer
    // This is buffer is used to handle the unsynchronization or
    // transfer delay between IMU and Image messages.
    std::vector<ImuSample> imu_msg_buffer;

    // Indicate if the gravity vector is set.
    bool is_gravity_set;

    // Indicate if the received image is the first one. The
    // system will start after receiving the first image.
    bool is_first_img;

    // The position uncertainty threshold is used to determine
    // when to reset the system online. Otherwise, the ever-
    // increaseing uncertainty will make the estimation unstable.
    // Note this online reset will be some dead-reckoning.
    // Set this threshold to nonpositive to disable online reset.
    double position_std_threshold;

    // Tracking rate
    double tracking_rate;

    // Threshold for determine keyframes
    double translation_threshold;
    double rotation_threshold;
    double tracking_rate_threshold;

    Counters counters_;
};

} // namespace msckf_vio

#endif
