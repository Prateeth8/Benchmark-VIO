/**
 * @file okvis_app_kosha.cpp
 * @brief OKVIS2 on a dataset folder without a display, optionally with the keypoints and
 *        track ids of the Kosha learned front end (DISK + LightGlue + MAGSAC++).
 *
 * Added for Benchmark-VIO; not part of upstream OKVIS2. It follows okvis_app_synchronous.cpp,
 * with these differences: nothing is displayed (no window system needed), the results go to
 * a folder of their own instead of into the dataset, and a tracks file can be given.
 *
 *   okvis_app_kosha <config.yaml> <dataset folder> <output folder> [tracks file]
 *
 * The dataset folder holds cam0/data.csv, cam0/data/, cam1/..., imu0/data.csv (EuRoC layout).
 * Without a tracks file OKVIS2 runs with its own BRISK front end.
 *
 * Output:
 *   okvis2_trajectory.csv        one state per frame at the time it was estimated (causal)
 *   okvis2_final_trajectory.csv  all states after the last optimisation
 *   okvis2_frames.csv            per frame: keyframe flag, tracking quality, landmarks
 */

#include <iostream>
#include <fstream>
#include <stdlib.h>
#include <memory>
#include <functional>
#include <map>
#include <mutex>
#include <string>

#include <Eigen/Core>

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wnon-virtual-dtor"
#pragma GCC diagnostic ignored "-Woverloaded-virtual"
#include <opencv2/core/core.hpp>
#pragma GCC diagnostic pop
#include <okvis/ViParametersReader.hpp>
#include <okvis/ThreadedSlam.hpp>
#include <okvis/DatasetReader.hpp>
#include <okvis/TrajectoryOutput.hpp>
#include <okvis/ExternalTracks.hpp>
#include <boost/filesystem.hpp>
#include <glog/logging.h>

/// \brief Main
/// \param argc argc.
/// \param argv argv.
int main(int argc, char **argv)
{
  google::InitGoogleLogging(argv[0]);
  FLAGS_stderrthreshold = 0;  // INFO: 0, WARNING: 1, ERROR: 2, FATAL: 3
  FLAGS_colorlogtostderr = 0;

  if (argc != 4 && argc != 5) {
    LOG(ERROR) << "Usage: " << argv[0]
               << " configuration-yaml-file dataset-folder output-folder [tracks-file]";
    return EXIT_FAILURE;
  }
  const std::string configFilename(argv[1]);
  const std::string datasetPath(argv[2]);
  const std::string outputPath(argv[3]);
  std::string tracksFilename;
  if (argc == 5) {
    tracksFilename = std::string(argv[4]);
  }

  // read configuration file
  okvis::ViParametersReader viParametersReader(configFilename);
  okvis::ViParameters parameters;
  viParametersReader.getParameters(parameters);

  // keypoints and track ids of the learned front end
  std::shared_ptr<okvis::ExternalTracks> externalTracks;
  if (!tracksFilename.empty()) {
    externalTracks.reset(new okvis::ExternalTracks());
    if (!externalTracks->load(tracksFilename)) {
      LOG(ERROR) << "Kosha front end: " << externalTracks->error();
      return EXIT_FAILURE;
    }
    if (externalTracks->numCameras() != parameters.nCameraSystem.numCameras()) {
      LOG(ERROR) << "Kosha front end: " << tracksFilename << " has "
                 << externalTracks->numCameras() << " cameras, the configuration has "
                 << parameters.nCameraSystem.numCameras();
      return EXIT_FAILURE;
    }
    LOG(INFO) << "Kosha front end: " << externalTracks->numFrames() << " frames, "
              << externalTracks->numKeypoints() << " keypoints from " << tracksFilename;
  } else {
    LOG(INFO) << "Kosha front end: off (BRISK detection and matching)";
  }

  // dataset reader
  std::shared_ptr<okvis::DatasetReader> datasetReader(
    new okvis::DatasetReader(datasetPath, int(parameters.nCameraSystem.numCameras()),
                             parameters.camera.sync_cameras, okvis::Duration(0.0)));

  // also check DBoW2 vocabulary
  boost::filesystem::path executable(argv[0]);
  std::string dBowVocDir = executable.remove_filename().string();
  if (dBowVocDir.empty()) {
    dBowVocDir = ".";
  }
  std::ifstream infile(dBowVocDir + "/small_voc.yml.gz");
  if (!infile.good()) {
    LOG(ERROR) << "DBoW2 vocabulary " << dBowVocDir << "/small_voc.yml.gz not found.";
    return EXIT_FAILURE;
  }

  boost::filesystem::create_directories(boost::filesystem::path(outputPath));

  okvis::ThreadedSlam estimator(parameters, dBowVocDir);
  estimator.setBlocking(true);
  if (externalTracks) {
    estimator.setExternalTracks(externalTracks);
  }

  // write logs
  okvis::TrajectoryOutput writer(outputPath + "/okvis2_trajectory.csv", false, false);
  std::ofstream framesFile((outputPath + "/okvis2_frames.csv").c_str());
  framesFile << "timestamp,state_id,keyframe,tracking_quality,recognised_place,landmarks"
             << std::endl;
  std::mutex framesMutex;
  estimator.setOptimisedGraphCallback(
    [&writer, &framesFile, &framesMutex](const okvis::State & state,
                                         const okvis::TrackingState & trackingState,
                                         auto updatedStates, auto landmarks) {
      writer.processState(state, trackingState, updatedStates, landmarks);
      int quality = 0; // good
      if (trackingState.trackingQuality == okvis::TrackingQuality::Marginal) {
        quality = 1;
      } else if (trackingState.trackingQuality == okvis::TrackingQuality::Lost) {
        quality = 2;
      }
      size_t numLandmarks = 0;
      if (landmarks) {
        numLandmarks = landmarks->size();
      }
      std::lock_guard<std::mutex> lock(framesMutex);
      framesFile << state.timestamp.toNSec() << "," << state.id.value() << ","
                 << (trackingState.isKeyframe ? 1 : 0) << "," << quality << ","
                 << (trackingState.recognisedPlace ? 1 : 0) << "," << numLandmarks << "\n";
    });
  estimator.setFinalTrajectoryCsvFile(outputPath + "/okvis2_final_trajectory.csv");
  estimator.setMapCsvFile(outputPath + "/okvis2_final_map.csv");

  // connect reader to estimator
  datasetReader->setImuCallback(
        std::bind(&okvis::ThreadedSlam::addImuMeasurement, &estimator,
                  std::placeholders::_1, std::placeholders::_2, std::placeholders::_3));
  datasetReader->setImagesCallback(
        std::bind(&okvis::ThreadedSlam::addImages, &estimator, std::placeholders::_1,
                  std::placeholders::_2, std::placeholders::_3));

  // start
  okvis::Time startTime = okvis::Time::now();
  datasetReader->startStreaming();
  int progress = 0;
  while (true) {
    estimator.processFrame();
    std::map<std::string, cv::Mat> images;
    estimator.display(images); // empties the visualisation queues; nothing is shown

    // check if done
    if (!datasetReader->isStreaming()) {
      estimator.stopThreading();
      LOG(INFO) << "Finished!";
      if (parameters.estimator.do_final_ba) {
        LOG(INFO) << "final full BA...";
        estimator.doFinalBa();
      }
      estimator.writeFinalTrajectoryCsv();
      if (parameters.estimator.do_final_ba) {
        estimator.saveMap();
      }
      framesFile.flush();
#ifndef DEACTIVATE_TIMERS
      LOG(INFO) << okvis::timing::Timing::print();
#endif
      LOG(INFO) << "total processing time " << (okvis::Time::now() - startTime) << " s";
      break;
    }

    // display progress
    int newProgress = int(datasetReader->completion() * 100.0);
    if (newProgress >= progress + 5) {
      progress = newProgress;
      LOG(INFO) << "Progress: " << progress << "% ";
    }
  }
  return EXIT_SUCCESS;
}
