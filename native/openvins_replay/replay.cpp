#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <thread>
#include <stdexcept>

#include "core/VioManager.h"
#include "state/State.h"
#include <opencv2/imgcodecs.hpp>

using Clock = std::chrono::steady_clock;
using Milliseconds = std::chrono::duration<double, std::milli>;

int main(int argc, char **argv) try {
  const bool paced = argc == 4 && std::string(argv[3]) == "--paced";
  if (argc != 3 && !paced) throw std::runtime_error("usage: replay PREPARED_CAPTURE OUTPUT_CSV [--paced]");
  const std::string dir = argv[1];
  auto parser = std::make_shared<ov_core::YamlParser>(dir + "/estimator_config.yaml");
  ov_msckf::VioManagerOptions options;
  options.print_and_load(parser);
  if (!parser->successful()) throw std::runtime_error("invalid estimator calibration");
  options.use_multi_threading_subs = false;
  options.use_multi_threading_pubs = false;
  ov_msckf::VioManager vio(options);
  std::ifstream imu(dir + "/imu.txt"), cams(dir + "/camera.txt");
  std::ofstream out(argv[2]);
  if (!imu || !cams || !out) throw std::runtime_error("cannot open input or output");
  out << std::setprecision(17) << "timestamp_s,lineage,process_ms,completion_lag_ms,tx,ty,tz,qx,qy,qz,qw\n";
  ov_core::ImuData sample;
  auto read_imu = [&]() {
    return bool(imu >> sample.timestamp >> sample.wm.x() >> sample.wm.y() >> sample.wm.z()
                    >> sample.am.x() >> sample.am.y() >> sample.am.z());
  };
  bool have_imu = read_imu();
  std::string filename;
  double stamp;
  const auto start = Clock::now();
  double first_stamp = -1;
  while (cams >> stamp >> filename) {
    if (first_stamp < 0) first_stamp = stamp;
    auto deadline = start + std::chrono::duration<double>(stamp - first_stamp);
    if (paced) std::this_thread::sleep_until(deadline);
    auto begin = Clock::now();
    while (have_imu && sample.timestamp <= stamp + 1e-10) {
      vio.feed_measurement_imu(sample);
      have_imu = read_imu();
    }
    ov_core::CameraData cam;
    cam.timestamp = stamp;
    cam.sensor_ids = {0};
    cam.images = {cv::imread(dir + "/" + filename, cv::IMREAD_GRAYSCALE)};
    if (cam.images[0].empty()) throw std::runtime_error("failed to read " + filename);
    cam.masks = {cv::Mat::zeros(cam.images[0].size(), CV_8UC1)};
    vio.feed_measurement_camera(cam);
    auto state = vio.get_state();
    const bool valid = vio.initialized() && std::abs(state->_timestamp - stamp) < 1e-7;
    const auto end = Clock::now();
    out << stamp << ',' << (valid ? 0 : -1) << ',' << Milliseconds(end - begin).count() << ','
        << (paced ? Milliseconds(end - deadline).count() : std::numeric_limits<double>::quiet_NaN()) << ',';
    if (valid) {
      const auto extr = state->_calib_IMUtoCAM.at(0);
      const Eigen::Matrix3d R_WC = state->_imu->Rot().transpose() * extr->Rot().transpose();
      const Eigen::Vector3d p_WC = state->_imu->pos() - R_WC * extr->pos();
      const Eigen::Quaterniond q(R_WC);
      out << p_WC.x() << ',' << p_WC.y() << ',' << p_WC.z() << ',' << q.x() << ',' << q.y() << ',' << q.z() << ',' << q.w();
    } else out << "nan,nan,nan,nan,nan,nan,nan";
    out << '\n';
  }
  if (!cams.eof() || (!imu.eof() && imu.fail()) || !out) throw std::runtime_error("malformed stream or output failure");
  std::cerr << std::setprecision(12) << "replay_wall_s=" << Milliseconds(Clock::now() - start).count() / 1000 << '\n';
} catch (const std::exception &error) {
  std::cerr << error.what() << '\n';
  return 1;
}
