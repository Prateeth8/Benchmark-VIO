// Force-included (-include) in every OpenVINS translation unit and in the
// runner. A precaution, not a fix of a known error: OpenVINS is written for
// C++14 and older compilers, and newer versions of libstdc++ (GCC 13) no
// longer pull in <cstdint>, <thread> and similar headers indirectly. Should
// an upstream file rely on such an indirect include, it still compiles.
#pragma once

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>
