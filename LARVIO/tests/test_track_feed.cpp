// Test of larvio/track_feed.h: the track file reader and the feature messages
// TrackFeed builds. Needs nothing but the standard library.
//
//   ./test_track_feed [dir]         prints "track feed: all checks passed"
//                                   (dir: where to write a temporary file)
//   ./test_track_feed --read FILE   prints the totals of a track file

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include <larvio/track_feed.h>

using larvio::MonoCameraMeasurement;
using larvio::MonoFeatureMeasurement;
using larvio::TrackFeed;
using larvio::TrackFileReader;
using larvio::TrackFrame;
using larvio::TrackPoint;

static int failures = 0;

#define CHECK(cond) \
    do { \
        if (!(cond)) { \
            std::cerr << "FAILED line " << __LINE__ << ": " #cond << std::endl; \
            ++failures; \
        } \
    } while (0)

static bool near(double a, double b) { return std::fabs(a - b) < 1e-9; }

static TrackPoint pt(unsigned long long id, double x, double y) {
    TrackPoint p;
    p.id = id;
    p.x = x;
    p.y = y;
    return p;
}

static const MonoFeatureMeasurement* find(const MonoCameraMeasurement& msg, unsigned long long id) {
    for (size_t i = 0; i < msg.features.size(); ++i)
        if (msg.features[i].id == id) return &msg.features[i];
    return 0;
}

// Images at 20 Hz, messages at 10 Hz: the setup of config/euroc.yaml.
static void testHalfRate() {
    TrackFeed feed(10.0);
    MonoCameraMeasurement msg;
    std::vector<TrackPoint> pts;

    // image 0: starts the clock, no message
    pts.push_back(pt(1, 0.10, 0.20));
    pts.push_back(pt(2, 0.50, 0.50));
    CHECK(!feed.addFrame(0.00, pts, &msg));

    // image 1 (0.05 s): not due yet. Track 3 starts here.
    pts.clear();
    pts.push_back(pt(1, 0.11, 0.20));
    pts.push_back(pt(2, 0.50, 0.51));
    pts.push_back(pt(3, 0.30, 0.30));
    CHECK(!feed.addFrame(0.05, pts, &msg));

    // image 2 (0.10 s): message. Tracks 1, 2, 3 were in the previous image;
    // none is announced with an initial position (no message at image 0).
    // Track 4 starts in this image.
    pts.clear();
    pts.push_back(pt(1, 0.12, 0.20));
    pts.push_back(pt(2, 0.50, 0.52));
    pts.push_back(pt(3, 0.31, 0.30));
    pts.push_back(pt(4, 0.70, 0.10));
    CHECK(feed.addFrame(0.10, pts, &msg));
    CHECK(near(msg.timeStampToSec, 0.10));
    CHECK(msg.features.size() == 3);
    const MonoFeatureMeasurement* f = find(msg, 1);
    CHECK(f && near(f->u, 0.12) && near(f->v, 0.20));
    CHECK(f && near(f->u_vel, 0.01 / 0.05) && near(f->v_vel, 0.0));
    CHECK(f && f->u_init == -1 && f->v_init == -1);
    f = find(msg, 3);
    CHECK(f && f->u_init == -1 && f->v_init == -1);
    CHECK(find(msg, 4) == 0);

    // image 3 (0.15 s): not due. Track 2 ends.
    pts.clear();
    pts.push_back(pt(1, 0.13, 0.20));
    pts.push_back(pt(3, 0.32, 0.30));
    pts.push_back(pt(4, 0.72, 0.10));
    CHECK(!feed.addFrame(0.15, pts, &msg));

    // image 4 (0.20 s): message. Track 4 is announced with its position in
    // image 2 and the velocity between images 2 and 3.
    pts.clear();
    pts.push_back(pt(1, 0.14, 0.20));
    pts.push_back(pt(3, 0.33, 0.30));
    pts.push_back(pt(4, 0.73, 0.10));
    CHECK(feed.addFrame(0.20, pts, &msg));
    CHECK(msg.features.size() == 3);
    f = find(msg, 4);
    CHECK(f && near(f->u, 0.73) && near(f->u_vel, 0.01 / 0.05));
    CHECK(f && near(f->u_init, 0.70) && near(f->v_init, 0.10));
    CHECK(f && near(f->u_init_vel, 0.02 / 0.05) && near(f->v_init_vel, 0.0));
    f = find(msg, 1);
    CHECK(f && f->u_init == -1);

    // images 5, 6: track 4 is not announced again
    CHECK(!feed.addFrame(0.25, pts, &msg));
    CHECK(feed.addFrame(0.30, pts, &msg));
    f = find(msg, 4);
    CHECK(f && f->u_init == -1 && near(f->u_vel, 0.0));
}

// Messages at the image rate: a new track is announced one image later.
static void testFullRate() {
    TrackFeed feed(20.0);
    MonoCameraMeasurement msg;
    std::vector<TrackPoint> pts;

    pts.push_back(pt(7, 0.0, 0.0));
    CHECK(!feed.addFrame(1.00, pts, &msg));

    pts.clear();
    pts.push_back(pt(7, 0.01, 0.0));
    pts.push_back(pt(8, -0.2, 0.4));
    CHECK(feed.addFrame(1.05, pts, &msg));
    CHECK(msg.features.size() == 1 && msg.features[0].id == 7 && msg.features[0].u_init == -1);

    pts.clear();
    pts.push_back(pt(7, 0.02, 0.0));
    pts.push_back(pt(8, -0.2, 0.42));
    CHECK(feed.addFrame(1.10, pts, &msg));
    CHECK(msg.features.size() == 2);
    const MonoFeatureMeasurement* f = find(msg, 8);
    CHECK(f && near(f->u_init, -0.2) && near(f->v_init, 0.4));
    CHECK(f && near(f->v_init_vel, 0.02 / 0.05) && near(f->v_vel, 0.02 / 0.05));

    // a track that ends before it is announced is forgotten; an empty image
    // still gives a message, so that the filter keeps propagating
    pts.clear();
    pts.push_back(pt(9, 0.3, 0.3));
    CHECK(feed.addFrame(1.15, pts, &msg));
    CHECK(msg.features.empty());
    pts.clear();
    CHECK(feed.addFrame(1.20, pts, &msg));
    CHECK(msg.features.empty());
    pts.push_back(pt(9, 0.3, 0.3));
    CHECK(feed.addFrame(1.25, pts, &msg));
    CHECK(msg.features.empty());
}

template <typename T>
static void put(std::ofstream& out, T value) {
    out.write(reinterpret_cast<const char*>(&value), sizeof(T));
}

static void writeFile(const std::string& path, std::int64_t announced, bool repeat_id) {
    std::ofstream out(path.c_str(), std::ios::binary | std::ios::trunc);
    out.write("LVTRACK1", 8);
    put<std::int32_t>(out, 758);
    put<std::int32_t>(out, 572);
    put<std::int64_t>(out, announced);
    // frame 0: two records
    put<std::int64_t>(out, 1389350666375LL);
    put<std::int32_t>(out, 2);
    put<std::int32_t>(out, 0);
    put<std::int32_t>(out, 5);
    put<float>(out, 100.5f);
    put<float>(out, 20.25f);
    put<std::int32_t>(out, repeat_id ? 5 : 6);
    put<float>(out, 7.0f);
    put<float>(out, 8.0f);
    // frame 1: empty
    put<std::int64_t>(out, 1389400666375LL);
    put<std::int32_t>(out, 0);
    put<std::int32_t>(out, 0);
}

static void testReader(const std::string& dir) {
    const std::string path = dir + "/test_tracks.bin";
    std::string error;
    TrackFrame frame;

    writeFile(path, 2, false);
    {
        TrackFileReader reader;
        CHECK(reader.open(path, error));
        CHECK(reader.width() == 758 && reader.height() == 572 && reader.numFrames() == 2);
        CHECK(reader.next(frame, error) == 1);
        CHECK(frame.t_ns == 1389350666375LL && frame.points.size() == 2);
        CHECK(frame.points[0].id == 5 && near(frame.points[0].x, 100.5) && near(frame.points[0].y, 20.25));
        CHECK(frame.points[1].id == 6);
        CHECK(reader.next(frame, error) == 1);
        CHECK(frame.t_ns == 1389400666375LL && frame.points.empty());
        CHECK(reader.next(frame, error) == 0);
    }

    // the header announces more frames than the file holds
    writeFile(path, 3, false);
    {
        TrackFileReader reader;
        CHECK(reader.open(path, error));
        CHECK(reader.next(frame, error) == 1);
        CHECK(reader.next(frame, error) == 1);
        CHECK(reader.next(frame, error) == -1);
    }

    // a track id twice in one frame
    writeFile(path, 2, true);
    {
        TrackFileReader reader;
        CHECK(reader.open(path, error));
        CHECK(reader.next(frame, error) == -1);
    }

    {
        TrackFileReader reader;
        CHECK(!reader.open(dir + "/does_not_exist.bin", error));
    }
    std::remove(path.c_str());
}

// --read <track file>: totals of the file, for the comparison with the Python
// writer (tests/test_frontend_io.py).
static int readFile(const std::string& path) {
    TrackFileReader reader;
    std::string error;
    if (!reader.open(path, error)) {
        std::cerr << error << std::endl;
        return 1;
    }
    TrackFrame frame;
    long long frames = 0, records = 0, id_sum = 0, last_t_ns = 0;
    double x_sum = 0.0;
    int status = 0;
    while ((status = reader.next(frame, error)) == 1) {
        ++frames;
        last_t_ns = frame.t_ns;
        for (size_t i = 0; i < frame.points.size(); ++i) {
            ++records;
            id_sum += static_cast<long long>(frame.points[i].id);
            x_sum += frame.points[i].x;
        }
    }
    if (status < 0) {
        std::cerr << error << std::endl;
        return 1;
    }
    std::printf("frames=%lld records=%lld width=%d height=%d last_t_ns=%lld id_sum=%lld x_sum=%.6f\n",
                frames, records, reader.width(), reader.height(), last_t_ns, id_sum, x_sum);
    return 0;
}

int main(int argc, char** argv) {
    if (argc == 3 && std::string(argv[1]) == "--read") return readFile(argv[2]);
    testHalfRate();
    testFullRate();
    testReader(argc > 1 ? argv[1] : ".");
    if (failures) {
        std::cerr << "track feed: " << failures << " checks FAILED" << std::endl;
        return 1;
    }
    std::cout << "track feed: all checks passed" << std::endl;
    return 0;
}
