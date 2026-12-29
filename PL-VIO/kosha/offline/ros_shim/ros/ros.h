// Stand-in for the few pieces of ROS that the PL-VIO estimator sources use, so
// that they compile unchanged without a ROS installation (offline runner,
// kosha/offline/plvio_offline.cpp). Not a ROS replacement: only logging
// macros, assertions, ros::Time, a parameter-only ros::NodeHandle.
//
// Log level: environment variable PLVIO_LOG = 0 (errors), 1 (warnings,
// default), 2 (info), 3 (debug).
#pragma once

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <fstream>
#include <iostream>
#include <list>
#include <map>
#include <memory>
#include <queue>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace ros_shim
{
inline int &logLevel()
{
    static int level = [] {
        const char *env = std::getenv("PLVIO_LOG");
        return env ? std::atoi(env) : 1;
    }();
    return level;
}

inline void logf(const char *tag, const char *fmt, ...)
{
    std::fprintf(stderr, "[%s] ", tag);
    va_list args;
    va_start(args, fmt);
    std::vfprintf(stderr, fmt, args);
    va_end(args);
    std::fprintf(stderr, "\n");
}

inline std::map<std::string, std::string> &params()
{
    static std::map<std::string, std::string> values;
    return values;
}

[[noreturn]] inline void assertionFailed(const char *file, int line, const char *cond)
{
    std::fprintf(stderr, "[FATAL] %s:%d: assertion failed: %s\n", file, line, cond);
    std::fflush(nullptr);
    std::abort();
}
} // namespace ros_shim

#define ROS_SHIM_LOG(level, tag, ...)                    \
    do                                                   \
    {                                                    \
        if (::ros_shim::logLevel() >= (level))           \
            ::ros_shim::logf(tag, __VA_ARGS__);          \
    } while (0)

#define ROS_SHIM_LOG_STREAM(level, tag, args)                        \
    do                                                               \
    {                                                                \
        if (::ros_shim::logLevel() >= (level))                       \
        {                                                            \
            std::ostringstream ros_shim_stream;                      \
            ros_shim_stream << args;                                 \
            ::ros_shim::logf(tag, "%s", ros_shim_stream.str().c_str()); \
        }                                                            \
    } while (0)

#define ROS_ERROR(...) ROS_SHIM_LOG(0, "ERROR", __VA_ARGS__)
#define ROS_WARN(...) ROS_SHIM_LOG(1, "WARN", __VA_ARGS__)
#define ROS_INFO(...) ROS_SHIM_LOG(2, "INFO", __VA_ARGS__)
#define ROS_DEBUG(...) ROS_SHIM_LOG(3, "DEBUG", __VA_ARGS__)
#define ROS_ERROR_STREAM(args) ROS_SHIM_LOG_STREAM(0, "ERROR", args)
#define ROS_WARN_STREAM(args) ROS_SHIM_LOG_STREAM(1, "WARN", args)
#define ROS_INFO_STREAM(args) ROS_SHIM_LOG_STREAM(2, "INFO", args)
#define ROS_DEBUG_STREAM(args) ROS_SHIM_LOG_STREAM(3, "DEBUG", args)

// As in ROS, assertions stay active in optimized builds.
#define ROS_ASSERT(cond)                                              \
    do                                                                \
    {                                                                 \
        if (!(cond))                                                  \
            ::ros_shim::assertionFailed(__FILE__, __LINE__, #cond);   \
    } while (0)
#define ROS_BREAK() ::ros_shim::assertionFailed(__FILE__, __LINE__, "ROS_BREAK()")

namespace ros
{
struct Time
{
    uint32_t sec = 0;
    uint32_t nsec = 0;

    Time() = default;
    explicit Time(double t)
    {
        sec = static_cast<uint32_t>(std::floor(t));
        nsec = static_cast<uint32_t>(std::llround((t - sec) * 1e9));
        if (nsec >= 1000000000u)
        {
            sec += 1;
            nsec -= 1000000000u;
        }
    }
    double toSec() const { return static_cast<double>(sec) + 1e-9 * static_cast<double>(nsec); }
    bool operator<(const Time &o) const { return sec < o.sec || (sec == o.sec && nsec < o.nsec); }
    bool operator>(const Time &o) const { return o < *this; }
    bool operator<=(const Time &o) const { return !(o < *this); }
    bool operator>=(const Time &o) const { return !(*this < o); }
    bool operator==(const Time &o) const { return sec == o.sec && nsec == o.nsec; }
};

// Only private parameters, filled by the program before readParameters().
class NodeHandle
{
  public:
    NodeHandle() = default;
    explicit NodeHandle(const std::string &) {}

    static void setParam(const std::string &name, const std::string &value)
    {
        ::ros_shim::params()[name] = value;
    }

    template <typename T>
    bool getParam(const std::string &name, T &value) const
    {
        auto it = ::ros_shim::params().find(name);
        if (it == ::ros_shim::params().end())
            return false;
        std::istringstream in(it->second);
        in >> value;
        return !in.fail();
    }

    bool getParam(const std::string &name, std::string &value) const
    {
        auto it = ::ros_shim::params().find(name);
        if (it == ::ros_shim::params().end())
            return false;
        value = it->second; // whole string: paths may contain spaces
        return true;
    }

    void shutdown() { ok_ = false; }
    bool ok() const { return ok_; }

  private:
    bool ok_ = true;
};
} // namespace ros
