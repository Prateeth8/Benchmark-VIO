#include "kornia_frontend.h"

#include <cstdlib>
#include <cstring>
#include <iostream>
#include <mutex>

#include <pybind11/embed.h>
#include <pybind11/numpy.h>

namespace py = pybind11;

namespace {

typedef py::array_t<float, py::array::c_style | py::array::forcecast> FloatArray;
typedef py::array_t<int, py::array::c_style | py::array::forcecast> IntArray;

// Keypoints (N, 2) in pixels and descriptors (N, dim) of the features. The interpreter lock must be held.
void FeaturesToArrays(const Eigen::Matrix<float, 259, Eigen::Dynamic>& features, int dim, 
    py::array_t<float>& keypoints, py::array_t<float>& descriptors){
  const py::ssize_t n = static_cast<py::ssize_t>(features.cols());
  const std::vector<py::ssize_t> keypoint_shape = {n, static_cast<py::ssize_t>(2)};
  const std::vector<py::ssize_t> descriptor_shape = {n, static_cast<py::ssize_t>(dim)};
  keypoints = py::array_t<float>(keypoint_shape);
  descriptors = py::array_t<float>(descriptor_shape);
  float* k = keypoints.mutable_data();
  float* d = descriptors.mutable_data();
  for(py::ssize_t i = 0; i < n; i++){
    k[2 * i] = features(1, i);
    k[2 * i + 1] = features(2, i);
    for(int j = 0; j < dim; j++){
      d[i * dim + j] = features(3 + j, i);
    }
  }
}

// Puts the packages of the active virtual environment in front of the module search path (an embedded interpreter
// starts with the packages of the Python installation it was built with) and adds the folder of airslam_kornia.
const char* kPathSetup = R"PY(
import os, site, sys
if _airslam_venv:
    _site_dir = os.path.join(_airslam_venv, "lib", "python%d.%d" % sys.version_info[:2], "site-packages")
    if os.path.isdir(_site_dir):
        _before = list(sys.path)
        site.addsitedir(_site_dir)
        sys.path[:] = [p for p in sys.path if p not in _before] + _before
    else:
        print("KorniaFrontend: %s does not exist. This program was built with Python %d.%d; build it inside the "
              "virtual environment that is active when it runs." % ((_site_dir,) + tuple(sys.version_info[:2])))
if _airslam_python_dir:
    sys.path.insert(0, _airslam_python_dir)
)PY";

}  // namespace

struct KorniaFrontend::Impl{
  py::object frontend;  // airslam_kornia.disk_lightglue.Frontend
};

std::shared_ptr<KorniaFrontend> KorniaFrontend::Get(const KorniaFrontendConfig& config){
  static std::mutex mutex;
  // never deleted: the interpreter lives until the process ends
  static std::shared_ptr<KorniaFrontend>* instance = nullptr;
  std::lock_guard<std::mutex> lock(mutex);
  if(instance == nullptr){
    instance = new std::shared_ptr<KorniaFrontend>(new KorniaFrontend(config));
  }
  return *instance;
}

KorniaFrontend::KorniaFrontend(const KorniaFrontendConfig& config): _impl(new Impl){
  std::string python_dir = config.python_dir;
  if(python_dir.empty()){
    const char* env = std::getenv("AIRSLAM_PYTHON_DIR");
    if(env != nullptr) python_dir = env;
  }
#ifdef AIRSLAM_PYTHON_DIR
  if(python_dir.empty()) python_dir = AIRSLAM_PYTHON_DIR;
#endif
  const char* venv = std::getenv("VIRTUAL_ENV");
  std::cout << "KorniaFrontend: starting Python, package folder " << python_dir 
            << ", virtual environment " << (venv != nullptr ? venv : "(none)") << std::endl;

  // no Python signal handlers: Ctrl+C stops the program as usual
  py::initialize_interpreter(false);
  try{
    py::dict scope = py::globals();
    scope["_airslam_venv"] = std::string(venv != nullptr ? venv : "");
    scope["_airslam_python_dir"] = python_dir;
    py::exec(kPathSetup, scope);

    py::dict options;
    options["device"] = config.device;
    options["disk_weights"] = config.disk_weights;
    options["max_keypoints"] = config.max_keypoints;
    options["detection_window"] = config.detection_window;
    options["score_threshold"] = config.score_threshold;
    options["border"] = config.border;
    options["amp"] = (config.amp != 0);
    options["lg_filter_threshold"] = config.lg_filter_threshold;
    options["lg_depth_confidence"] = config.lg_depth_confidence;
    options["lg_width_confidence"] = config.lg_width_confidence;
    options["vpr"] = (config.vpr != 0);
    options["vpr_weights"] = config.vpr_weights;
    options["vpr_rotate_deg"] = config.vpr_rotate_deg;

    py::module_ module = py::module_::import("airslam_kornia.disk_lightglue");
    _impl->frontend = module.attr("Frontend")(options);
    _descriptor_dim = _impl->frontend.attr("descriptor_dim").cast<int>();
    _place_dim = _impl->frontend.attr("place_dim").cast<int>();
  }catch(const std::exception& e){
    std::cerr << "KorniaFrontend: cannot start the DISK + LightGlue front end:\n" << e.what() << std::endl;
    std::exit(1);
  }
  if(_descriptor_dim < 1 || _descriptor_dim > 256){
    std::cerr << "KorniaFrontend: descriptors with " << _descriptor_dim << " values do not fit (1 to 256)" << std::endl;
    std::exit(1);
  }
  std::cout << "KorniaFrontend: DISK + LightGlue are loaded, descriptor size " << _descriptor_dim << std::endl;

  // This thread holds the interpreter lock since initialize_interpreter. Give it up for good (the object is never
  // destroyed); every call below takes the lock for its own duration.
  new py::gil_scoped_release();
}

KorniaFrontend::~KorniaFrontend(){
  if(_impl){
    py::gil_scoped_acquire gil;
    _impl.reset();
  }
}

bool KorniaFrontend::Detect(const cv::Mat& image, Eigen::Matrix<float, 259, Eigen::Dynamic>& features){
  features.resize(259, 0);
  if(image.empty() || image.type() != CV_8UC1){
    std::cerr << "KorniaFrontend::Detect: the image has to be an 8-bit gray image" << std::endl;
    return false;
  }

  py::gil_scoped_acquire gil;
  try{
    const std::vector<py::ssize_t> shape = {static_cast<py::ssize_t>(image.rows), static_cast<py::ssize_t>(image.cols)};
    py::array_t<unsigned char> array(shape);
    unsigned char* data = array.mutable_data();
    for(int r = 0; r < image.rows; r++){
      std::memcpy(data + static_cast<size_t>(r) * image.cols, image.ptr<unsigned char>(r), image.cols);
    }

    py::tuple result = _impl->frontend.attr("detect")(array);
    FloatArray keypoints = result[0].cast<FloatArray>();
    FloatArray scores = result[1].cast<FloatArray>();
    FloatArray descriptors = result[2].cast<FloatArray>();

    const py::ssize_t n = keypoints.shape(0);
    if(n == 0) return true;
    if(keypoints.ndim() != 2 || keypoints.shape(1) != 2 || scores.ndim() != 1 || scores.shape(0) != n ||
        descriptors.ndim() != 2 || descriptors.shape(0) != n || descriptors.shape(1) != _descriptor_dim){
      std::cerr << "KorniaFrontend::Detect: unexpected array shapes from Python" << std::endl;
      return false;
    }

    const float* k = keypoints.data();
    const float* s = scores.data();
    const float* d = descriptors.data();
    features = Eigen::Matrix<float, 259, Eigen::Dynamic>::Zero(259, n);
    for(py::ssize_t i = 0; i < n; i++){
      features(0, i) = s[i];
      features(1, i) = k[2 * i];
      features(2, i) = k[2 * i + 1];
      for(int j = 0; j < _descriptor_dim; j++){
        features(3 + j, i) = d[i * _descriptor_dim + j];
      }
    }
  }catch(const std::exception& e){
    std::cerr << "KorniaFrontend::Detect failed:\n" << e.what() << std::endl;
    features.resize(259, 0);
    return false;
  }
  return true;
}

bool KorniaFrontend::DescribePlace(const cv::Mat& image, Eigen::VectorXf& descriptor){
  descriptor.resize(0);
  if(_place_dim <= 0 || image.empty() || image.type() != CV_8UC1) return false;

  py::gil_scoped_acquire gil;
  try{
    const std::vector<py::ssize_t> shape = {static_cast<py::ssize_t>(image.rows), static_cast<py::ssize_t>(image.cols)};
    py::array_t<unsigned char> array(shape);
    unsigned char* data = array.mutable_data();
    for(int r = 0; r < image.rows; r++){
      std::memcpy(data + static_cast<size_t>(r) * image.cols, image.ptr<unsigned char>(r), image.cols);
    }

    FloatArray result = _impl->frontend.attr("describe_place")(array).cast<FloatArray>();
    if(result.ndim() != 1 || result.shape(0) != _place_dim){
      std::cerr << "KorniaFrontend::DescribePlace: unexpected array shape from Python" << std::endl;
      return false;
    }
    const float* values = result.data();
    descriptor.resize(_place_dim);
    for(int i = 0; i < _place_dim; i++){
      descriptor(i) = values[i];
    }
  }catch(const std::exception& e){
    std::cerr << "KorniaFrontend::DescribePlace failed:\n" << e.what() << std::endl;
    descriptor.resize(0);
    return false;
  }
  return true;
}

bool KorniaFrontend::Match(const Eigen::Matrix<float, 259, Eigen::Dynamic>& features0, 
    const Eigen::Matrix<float, 259, Eigen::Dynamic>& features1, int image_width, int image_height, 
    std::vector<std::pair<int, int>>& matches, std::vector<float>& scores){
  matches.clear();
  scores.clear();
  const int n0 = static_cast<int>(features0.cols());
  const int n1 = static_cast<int>(features1.cols());
  if(n0 < 1 || n1 < 1) return true;

  py::gil_scoped_acquire gil;
  try{
    py::array_t<float> keypoints0, descriptors0, keypoints1, descriptors1;
    FeaturesToArrays(features0, _descriptor_dim, keypoints0, descriptors0);
    FeaturesToArrays(features1, _descriptor_dim, keypoints1, descriptors1);

    py::tuple result = _impl->frontend.attr("match")(keypoints0, descriptors0, keypoints1, descriptors1, 
        image_width, image_height);
    IntArray index0 = result[0].cast<IntArray>();
    IntArray index1 = result[1].cast<IntArray>();
    FloatArray match_scores = result[2].cast<FloatArray>();

    const py::ssize_t m = index0.shape(0);
    if(index0.ndim() != 1 || index1.ndim() != 1 || match_scores.ndim() != 1 || index1.shape(0) != m || 
        match_scores.shape(0) != m){
      std::cerr << "KorniaFrontend::Match: unexpected array shapes from Python" << std::endl;
      return false;
    }
    const int* i0 = index0.data();
    const int* i1 = index1.data();
    const float* s = match_scores.data();
    matches.reserve(m);
    scores.reserve(m);
    for(py::ssize_t i = 0; i < m; i++){
      if(i0[i] < 0 || i0[i] >= n0 || i1[i] < 0 || i1[i] >= n1) continue;
      matches.emplace_back(i0[i], i1[i]);
      scores.push_back(s[i]);
    }
  }catch(const std::exception& e){
    std::cerr << "KorniaFrontend::Match failed:\n" << e.what() << std::endl;
    matches.clear();
    scores.clear();
    return false;
  }
  return true;
}
