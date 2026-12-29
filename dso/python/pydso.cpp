/**
 * pydso: Python bindings for DSO (Direct Sparse Odometry) with an external
 * front end.
 *
 * One image at a time goes in, together with what a learned front end (DISK +
 * LightGlue + MAGSAC++) found in it:
 *   - keypoints: the new points of a keyframe are placed on them
 *     (FullSystem::setExternalKeypoints, setting_extPointMode);
 *   - the motion since the previous image: the start of DSO's coarse image
 *     alignment (FullSystem::setMotionPrior).
 * What comes back is DSO's pose of the image, whether it became a keyframe,
 * and the poses of all keyframes in the optimization window.
 *
 * DSO runs sequentially (FullSystem::linearizeOperation): tracking and mapping
 * of an image are finished when add_frame returns, so results are repeatable.
 *
 * DSO keeps its calibration and settings in global variables, so only one
 * DsoSystem can exist in a process.
 */

#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <vector>

#include "FullSystem/FullSystem.h"
#include "FullSystem/HessianBlocks.h"
#include "IOWrapper/Output3DWrapper.h"
#include "util/FrameShell.h"
#include "util/ImageAndExposure.h"
#include "util/NumType.h"
#include "util/globalCalib.h"
#include "util/settings.h"

namespace py = pybind11;
using namespace dso;

namespace {

// A 4x4 matrix without Eigen's alignment requirement: it is kept in
// std::vector and in plain structs, which do not over-align before C++17.
typedef Eigen::Matrix<double, 4, 4, Eigen::DontAlign> Mat4u;

struct WindowEntry {
    int frame_id;       // id given to add_frame
    Mat4u T_w_c;
    int num_points;     // active points hosted by this keyframe
    int num_immature;   // candidate points hosted by this keyframe
};

/** Receives what FullSystem publishes while it processes one image. */
class Collector : public IOWrap::Output3DWrapper {
public:
    std::vector<WindowEntry> window;      // keyframes of the last optimization
    bool window_updated = false;          // ... made during the current add_frame
    std::vector<int> marginalized;        // frame ids marginalized during add_frame
    FrameShell* tracked_shell = nullptr;  // shell of the image just tracked

    void begin_frame() {
        window_updated = false;
        marginalized.clear();
        tracked_shell = nullptr;
    }

    void publishKeyframes(std::vector<FrameHessian*>& frames, bool final,
                          CalibHessian*) override {
        if (final) {
            for (FrameHessian* f : frames) marginalized.push_back(f->shell->incoming_id);
            return;
        }
        window.clear();
        for (FrameHessian* f : frames) {
            WindowEntry e;
            e.frame_id = f->shell->incoming_id;
            e.T_w_c = f->shell->camToWorld.matrix();
            e.num_points = (int)f->pointHessians.size();
            e.num_immature = (int)f->immaturePoints.size();
            window.push_back(e);
        }
        window_updated = true;
    }

    void publishCamPose(FrameShell* frame, CalibHessian*) override { tracked_shell = frame; }

    void reset() override {
        window.clear();
        window_updated = false;
        marginalized.clear();
        tracked_shell = nullptr;
    }
};

bool g_instance_exists = false;

py::array_t<double> to_numpy(const Mat4u& T) {
    py::array_t<double> out({4, 4});
    auto r = out.mutable_unchecked<2>();
    for (int i = 0; i < 4; i++)
        for (int j = 0; j < 4; j++) r(i, j) = T(i, j);
    return out;
}

}  // namespace

class DsoSystem {
public:
    /**
     * width, height: image size; both must be divisible by 16 so that DSO can
     *   build its image pyramid (the Python wrapper crops the images).
     * fx, fy, cx, cy: pinhole intrinsics of that image.
     * point_mode: 0 DSO's own pixel selector, 1 external keypoints,
     *   2 external keypoints filled up with the selector.
     * preset: 0 DSO's default settings (2000 points, 5-7 keyframes), 2 its
     *   fast settings (800 points, 4-6 keyframes).
     */
    DsoSystem(int width, int height, double fx, double fy, double cx, double cy,
              int point_mode, int preset, bool quiet) {
        if (g_instance_exists)
            throw std::runtime_error("only one DsoSystem can exist in a process "
                                     "(DSO keeps its state in global variables)");
        if (width % 16 != 0 || height % 16 != 0 || width < 160 || height < 128)
            throw std::invalid_argument("image width and height must be multiples of 16");
        if (point_mode < 0 || point_mode > 2)
            throw std::invalid_argument("point_mode must be 0, 1 or 2");
        w_ = width;
        h_ = height;

        // --- settings: no photometric calibration, no display, no log files
        setting_photometricCalibration = 0;
        setting_affineOptModeA = 0;  // brightness transfer is estimated per frame
        setting_affineOptModeB = 0;
        setting_useExposure = false;
        setting_logStuff = false;  // (the log directory is created with "rm -rf logs")
        setting_debugout_runquiet = quiet;
        disableAllDisplay = true;
        setting_render_display3D = false;
        setting_render_displayDepth = false;
        setting_render_displayVideo = false;
        setting_render_displayResidual = false;
        setting_render_renderWindowFrames = false;
        setting_render_plotTrackingFull = false;
        setting_render_displayCoarseTrackingFull = false;
        multiThreading = true;
        if (preset == 2) {
            setting_desiredImmatureDensity = 600;
            setting_desiredPointDensity = 800;
            setting_minFrames = 4;
            setting_maxFrames = 6;
            setting_maxOptIterations = 4;
            setting_minOptIterations = 1;
        } else {
            setting_desiredImmatureDensity = 1500;
            setting_desiredPointDensity = 2000;
            setting_minFrames = 5;
            setting_maxFrames = 7;
            setting_maxOptIterations = 6;
            setting_minOptIterations = 1;
        }
        setting_extPointMode = point_mode;

        Eigen::Matrix3f K = Eigen::Matrix3f::Identity();
        K(0, 0) = (float)fx;
        K(1, 1) = (float)fy;
        K(0, 2) = (float)cx;
        K(1, 2) = (float)cy;
        setGlobalCalib(w_, h_, K);
        if (pyrLevelsUsed < 3)
            throw std::invalid_argument("the image is too small for DSO's image pyramid");

        std::srand(0);  // DSO subsamples the points of its initializer with rand()
        make_system();
        g_instance_exists = true;
    }

    ~DsoSystem() {
        {
            py::gil_scoped_release release;
            system_.reset();
        }
        g_instance_exists = false;
    }

    /**
     * image: (H,W) float32, values 0..255.
     * keypoints: (N,2) float32 pixel positions (may be empty).
     * prior_R: (3,3) rotation R_cur_prev of the camera since the previous
     *   image, or None. prior_t: (3,) direction of t_cur_prev, or None.
     */
    py::dict add_frame(py::array_t<float, py::array::c_style | py::array::forcecast> image,
                       int frame_id, double timestamp,
                       py::array_t<float, py::array::c_style | py::array::forcecast> keypoints,
                       py::object prior_R, py::object prior_t) {
        if (image.ndim() != 2 || image.shape(0) != h_ || image.shape(1) != w_)
            throw std::invalid_argument("image must have shape (height, width) of the system");
        if (keypoints.size() > 0 && (keypoints.ndim() != 2 || keypoints.shape(1) != 2))
            throw std::invalid_argument("keypoints must have shape (N, 2)");

        std::unique_ptr<ImageAndExposure> img(new ImageAndExposure(w_, h_, timestamp));
        std::memcpy(img->image, image.data(), sizeof(float) * (size_t)w_ * (size_t)h_);
        img->exposure_time = 1.0f;

        std::vector<Eigen::Vector2f> kps;
        if (keypoints.size() > 0) {
            auto k = keypoints.unchecked<2>();
            kps.reserve((size_t)k.shape(0));
            for (py::ssize_t i = 0; i < k.shape(0); i++) kps.emplace_back(k(i, 0), k(i, 1));
        }

        bool has_prior = !prior_R.is_none();
        bool has_dir = has_prior && !prior_t.is_none();
        Mat33 R = Mat33::Identity();
        Vec3 t = Vec3::Zero();
        if (has_prior) {
            auto Ra = prior_R.cast<py::array_t<double, py::array::c_style | py::array::forcecast>>();
            if (Ra.ndim() != 2 || Ra.shape(0) != 3 || Ra.shape(1) != 3)
                throw std::invalid_argument("prior_R must have shape (3, 3)");
            auto r = Ra.unchecked<2>();
            for (int i = 0; i < 3; i++)
                for (int j = 0; j < 3; j++) R(i, j) = r(i, j);
        }
        if (has_dir) {
            auto ta = prior_t.cast<py::array_t<double, py::array::c_style | py::array::forcecast>>();
            if (ta.size() != 3) throw std::invalid_argument("prior_t must have 3 elements");
            for (int i = 0; i < 3; i++) t[i] = ta.data()[i];
        }

        const bool was_initialized = system_->initialized;
        collector_.begin_frame();
        {
            py::gil_scoped_release release;
            system_->setExternalKeypoints(kps);
            if (has_prior && was_initialized) system_->setMotionPrior(R, t, has_dir);
            system_->addActiveFrame(img.get(), frame_id);
        }
        num_frames_++;

        py::dict out;
        out["epoch"] = epoch_;
        out["initialized"] = (bool)system_->initialized;
        out["lost"] = (bool)system_->isLost;
        out["init_failed"] = (bool)system_->initFailed;

        // --- pose of this image -------------------------------------------
        bool is_keyframe = false;
        bool tracked = false;
        Mat4u T_w_c = Mat4u::Identity();
        if (collector_.window_updated)
            for (const WindowEntry& e : collector_.window)
                if (e.frame_id == frame_id) {
                    is_keyframe = true;
                    tracked = true;
                    T_w_c = e.T_w_c;
                }
        FrameShell* shell = collector_.tracked_shell;
        int ref_id = -1;
        Mat4u T_ref_c = Mat4u::Identity();
        if (shell != nullptr && shell->incoming_id == frame_id && shell->poseValid
            && !system_->isLost) {
            tracked = true;
            T_w_c = shell->camToWorld.matrix();
            if (shell->trackingRef != nullptr) {
                ref_id = shell->trackingRef->incoming_id;
                T_ref_c = shell->camToTrackingRef.matrix();
            }
        }
        if (!T_w_c.allFinite()) tracked = false;
        out["tracked"] = tracked;
        out["is_keyframe"] = is_keyframe && tracked;
        out["T_w_c"] = to_numpy(T_w_c);
        out["ref_frame_id"] = ref_id;
        out["T_ref_c"] = to_numpy(T_ref_c);

        // --- keyframe window ------------------------------------------------
        out["window_updated"] = collector_.window_updated;
        const size_t n = collector_.window.size();
        py::array_t<int> ids((py::ssize_t)n);
        py::array_t<double> poses({(py::ssize_t)n, (py::ssize_t)4, (py::ssize_t)4});
        int num_points = 0, num_immature = 0;
        {
            auto idv = ids.mutable_unchecked<1>();
            auto pv = poses.mutable_unchecked<3>();
            for (size_t k = 0; k < n; k++) {
                const WindowEntry& e = collector_.window[k];
                idv((py::ssize_t)k) = e.frame_id;
                for (int i = 0; i < 4; i++)
                    for (int j = 0; j < 4; j++) pv((py::ssize_t)k, i, j) = e.T_w_c(i, j);
                num_points += e.num_points;
                num_immature += e.num_immature;
            }
        }
        out["window_ids"] = ids;
        out["window_T_w_c"] = poses;
        out["marginalized_ids"] = collector_.marginalized;
        out["num_points"] = num_points;
        out["num_immature"] = num_immature;

        // --- start again after a failure, as DSO's own dataset runner does ---
        bool reset = false;
        if (system_->isLost || system_->initFailed) {
            reset = true;
            num_resets_++;
            add_statistics();
            {
                py::gil_scoped_release release;
                system_.reset();
            }
            collector_.reset();
            make_system();
            epoch_++;
        }
        out["reset"] = reset;
        return out;
    }

    py::dict statistics() const {
        py::dict s;
        s["frames"] = num_frames_;
        s["resets"] = num_resets_;
        s["prior_used"] = prior_used_ + (system_ ? system_->statistics_extPriorUsed : 0);
        s["prior_won"] = prior_won_ + (system_ ? system_->statistics_extPriorWon : 0);
        s["points_on_keypoints"] = ext_points_ + (system_ ? system_->statistics_extPoints : 0);
        s["points_by_selector"] =
            selector_points_ + (system_ ? system_->statistics_selectorPoints : 0);
        return s;
    }

    int width() const { return w_; }
    int height() const { return h_; }
    int pyramid_levels() const { return pyrLevelsUsed; }

private:
    void make_system() {
        system_.reset(new FullSystem());
        system_->setGammaFunction(nullptr);
        system_->linearizeOperation = true;
        system_->outputWrapper.push_back(&collector_);
    }

    void add_statistics() {
        prior_used_ += system_->statistics_extPriorUsed;
        prior_won_ += system_->statistics_extPriorWon;
        ext_points_ += system_->statistics_extPoints;
        selector_points_ += system_->statistics_selectorPoints;
    }

    int w_ = 0, h_ = 0;
    int epoch_ = 0;
    long num_frames_ = 0, num_resets_ = 0;
    long prior_used_ = 0, prior_won_ = 0, ext_points_ = 0, selector_points_ = 0;
    Collector collector_;
    std::unique_ptr<FullSystem> system_;
};

PYBIND11_MODULE(pydso, m) {
    m.doc() = "DSO (Direct Sparse Odometry) with an external keypoint front end";

    py::class_<DsoSystem>(m, "DsoSystem")
        .def(py::init<int, int, double, double, double, double, int, int, bool>(),
             py::arg("width"), py::arg("height"), py::arg("fx"), py::arg("fy"),
             py::arg("cx"), py::arg("cy"), py::arg("point_mode") = 1,
             py::arg("preset") = 0, py::arg("quiet") = true)
        .def("add_frame", &DsoSystem::add_frame, py::arg("image"), py::arg("frame_id"),
             py::arg("timestamp"), py::arg("keypoints"), py::arg("prior_R") = py::none(),
             py::arg("prior_t") = py::none())
        .def("statistics", &DsoSystem::statistics)
        .def_property_readonly("width", &DsoSystem::width)
        .def_property_readonly("height", &DsoSystem::height)
        .def_property_readonly("pyramid_levels", &DsoSystem::pyramid_levels);
}
