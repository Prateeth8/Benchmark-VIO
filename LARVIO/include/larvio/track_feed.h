//
// Feature tracks from an external front end (DISK + LightGlue + MAGSAC++,
// see learned_frontend/) as input to the LARVIO estimator, in place of
// ImageProcessor (optical flow + ORB descriptor check + RANSAC).
//
// TrackFileReader reads the track file the front end writes.
// TrackFeed turns the tracks of consecutive images into the feature message
// ImageProcessor::getFeatureMsg produced, with the same publishing rule.
//
// Only the standard library and feature_msg.h are used here.
//

#ifndef LARVIO_TRACK_FEED_H
#define LARVIO_TRACK_FEED_H

#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <map>
#include <set>
#include <string>
#include <vector>

#include <larvio/feature_msg.h>

namespace larvio {

// One track in one image. In a track file x, y are pixels of the image the
// front end saw; TrackFeed expects undistorted coordinates on the z = 1 plane.
struct TrackPoint {
    unsigned long long id;
    double x;
    double y;
};

struct TrackFrame {
    long long t_ns;
    std::vector<TrackPoint> points;
};

/*
 * Track file (little-endian), written by learned_frontend/tracks_io.py:
 *
 *   header   char[8] "LVTRACK1", int32 image width, int32 image height,
 *            int64 number of frames
 *   frame    int64 timestamp [ns], int32 number of records n, int32 0
 *            n records: int32 track id, float32 x [px], float32 y [px]
 *
 * A track id denotes one landmark over the images. Frames are ordered by
 * time and a track id appears at most once per frame.
 */
class TrackFileReader {
public:
    TrackFileReader() : width_(0), height_(0), num_frames_(0), frames_read_(0), last_t_ns_(0) {}

    bool open(const std::string& path, std::string& error) {
        in_.open(path.c_str(), std::ios::in | std::ios::binary);
        if (!in_.is_open()) {
            error = "cannot open " + path;
            return false;
        }
        char magic[8];
        in_.read(magic, 8);
        if (in_.gcount() != 8 || std::memcmp(magic, "LVTRACK1", 8) != 0) {
            error = path + " is not a track file (bad magic)";
            return false;
        }
        std::int32_t w = 0, h = 0;
        std::int64_t n = 0;
        if (!readValue(w) || !readValue(h) || !readValue(n) || w <= 0 || h <= 0 || n < 0) {
            error = path + ": malformed header";
            return false;
        }
        width_ = w;
        height_ = h;
        num_frames_ = n;
        return true;
    }

    int width() const { return width_; }
    int height() const { return height_; }
    // Number of frames the header announces.
    long long numFrames() const { return num_frames_; }
    long long framesRead() const { return frames_read_; }

    // 1: a frame was read, 0: end of the file, -1: malformed file (see error).
    int next(TrackFrame& frame, std::string& error) {
        std::int64_t t_ns = 0;
        in_.read(reinterpret_cast<char*>(&t_ns), sizeof(t_ns));
        if (in_.gcount() == 0) {
            if (frames_read_ != num_frames_) {
                error = "the file ends after " + std::to_string(frames_read_) + " frames, the header announces "
                        + std::to_string(num_frames_) + " (was the front end interrupted?)";
                return -1;
            }
            return 0;
        }
        std::int32_t n = 0, reserved = 0;
        if (in_.gcount() != static_cast<std::streamsize>(sizeof(t_ns)) || !readValue(n) || !readValue(reserved)
                || n < 0 || n > 1000000) {
            error = "malformed frame header at frame " + std::to_string(frames_read_);
            return -1;
        }
        if (frames_read_ > 0 && t_ns <= last_t_ns_) {
            error = "timestamps are not increasing at frame " + std::to_string(frames_read_);
            return -1;
        }
        frame.t_ns = t_ns;
        frame.points.clear();
        frame.points.reserve(n);
        std::set<std::int32_t> seen;
        for (std::int32_t i = 0; i < n; ++i) {
            std::int32_t id = 0;
            float x = 0.0f, y = 0.0f;
            if (!readValue(id) || !readValue(x) || !readValue(y)) {
                error = "the file ends inside frame " + std::to_string(frames_read_);
                return -1;
            }
            if (id < 0 || !std::isfinite(x) || !std::isfinite(y) || !seen.insert(id).second) {
                error = "invalid or repeated track record in frame " + std::to_string(frames_read_);
                return -1;
            }
            TrackPoint p;
            p.id = static_cast<unsigned long long>(id);
            p.x = x;
            p.y = y;
            frame.points.push_back(p);
        }
        last_t_ns_ = t_ns;
        ++frames_read_;
        return 1;
    }

private:
    template <typename T>
    bool readValue(T& value) {
        in_.read(reinterpret_cast<char*>(&value), sizeof(T));
        return in_.gcount() == static_cast<std::streamsize>(sizeof(T));
    }

    std::ifstream in_;
    int width_;
    int height_;
    long long num_frames_;
    long long frames_read_;
    long long last_t_ns_;
};

/*
 * Builds the feature messages of the estimator from the tracks of every
 * image, as ImageProcessor does from its own tracks:
 *
 *   - a message is due when 0.9 / pub_frequency has passed since the last one
 *     (the first image only starts the clock);
 *   - a message holds the tracks seen in the current and in the previous
 *     image; their velocity is the difference between the two;
 *   - a track that started in the image of the last message is announced with
 *     its position there (u_init, v_init) and the velocity it had then, so the
 *     estimator gets both observations at once. Every other feature carries
 *     u_init = v_init = -1.
 */
class TrackFeed {
public:
    explicit TrackFeed(double pub_frequency)
        : pub_period_(1.0 / pub_frequency), have_prev_(false), prev_time_(0.0), last_pub_time_(0.0) {}

    /*
     * @param t timestamp of the image [s]
     * @param points tracks of the image, undistorted, on the z = 1 plane
     * @param msg filled if a message is due
     * @return true if msg was filled (it may hold no feature)
     */
    bool addFrame(double t, const std::vector<TrackPoint>& points, MonoCameraMeasurement* msg) {
        Points cur;
        for (std::size_t i = 0; i < points.size(); ++i)
            cur[points[i].id] = Point(points[i].x, points[i].y);

        bool publish = false;
        if (!have_prev_) {
            // as ImageProcessor::initializeFirstFrame
            last_pub_time_ = t;
            have_prev_ = true;
        } else {
            // tracks that ended before they were announced
            for (Points::iterator it = started_.begin(); it != started_.end();) {
                if (cur.find(it->first) == cur.end())
                    started_.erase(it++);
                else
                    ++it;
            }

            if (t - last_pub_time_ >= 0.9 * pub_period_) {
                publish = true;
                // time interval between current and previous image
                const double dt_1 = t - prev_time_;
                const bool prev_is_last = (prev_time_ == last_pub_time_);
                const double dt_2 = (prev_is_last ? dt_1 : prev_time_ - last_pub_time_);

                msg->timeStampToSec = t;
                msg->features.clear();
                Points born;
                for (Points::const_iterator it = cur.begin(); it != cur.end(); ++it) {
                    const Point& c = it->second;
                    Points::const_iterator pit = prev_.find(it->first);
                    if (pit == prev_.end()) {
                        born[it->first] = c;
                        continue;
                    }
                    const Point& p = pit->second;
                    MonoFeatureMeasurement f;
                    f.id = it->first;
                    f.u = c.x;
                    f.v = c.y;
                    f.u_vel = (c.x - p.x) / dt_1;
                    f.v_vel = (c.y - p.y) / dt_1;
                    f.u_init = -1;
                    f.v_init = -1;
                    Points::const_iterator sit = started_.find(it->first);
                    if (sit != started_.end()) {
                        const Point& s = sit->second;
                        f.u_init = s.x;
                        f.v_init = s.y;
                        if (prev_is_last) {
                            f.u_init_vel = (c.x - s.x) / dt_2;
                            f.v_init_vel = (c.y - s.y) / dt_2;
                        } else {
                            f.u_init_vel = (p.x - s.x) / dt_2;
                            f.v_init_vel = (p.y - s.y) / dt_2;
                        }
                    }
                    msg->features.push_back(f);
                }
                last_pub_time_ = t;
                started_.swap(born);
            }
        }

        prev_.swap(cur);
        prev_time_ = t;
        return publish;
    }

private:
    struct Point {
        Point() : x(0.0), y(0.0) {}
        Point(double x_, double y_) : x(x_), y(y_) {}
        double x;
        double y;
    };
    typedef std::map<unsigned long long, Point> Points;

    double pub_period_;
    bool have_prev_;
    double prev_time_;
    double last_pub_time_;
    // tracks of the previous image
    Points prev_;
    // tracks that started in the image of the last message: position there
    Points started_;
};

} // namespace larvio

#endif // LARVIO_TRACK_FEED_H
