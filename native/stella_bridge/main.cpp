#include <stella_vslam/config.h>
#include <stella_vslam/data/keyframe.h>
#include <stella_vslam/data/landmark.h>
#include <stella_vslam/publish/frame_publisher.h>
#include <stella_vslam/publish/map_publisher.h>
#include <stella_vslam/system.h>

#include <opencv2/core/utility.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <memory>
#include <optional>
#include <set>
#include <stdexcept>
#include <vector>
#include <unistd.h>

namespace {
const std::uint32_t max_points = 200000;
static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);
static_assert(sizeof(double) == 8 && std::numeric_limits<double>::is_iec559);

template <typename T>
void write_items(FILE* pipe, const T* items, std::size_t count) {
    if (count && std::fwrite(items, sizeof(T), count, pipe) != count) {
        throw std::runtime_error("failed to write bridge response");
    }
}

template <typename Value, typename Select>
auto snapshot(const std::vector<std::shared_ptr<Value>>& values, Select select) {
    std::vector<std::array<float, 3>> result;
    result.reserve(std::min<std::size_t>(values.size(), max_points));
    for (const auto& item : values) {
        if (!item || item->will_be_erased()) {
            continue;
        }
        const stella_vslam::Vec3_t xyz = select(*item);
        if (xyz.allFinite() && xyz.cwiseAbs().maxCoeff() < 1e8) {
            result.push_back({static_cast<float>(xyz.x()), static_cast<float>(xyz.y()),
                              static_cast<float>(xyz.z())});
        }
        if (result.size() == max_points) {
            break;
        }
    }
    return result;
}

void run(FILE* pipe, const char* calibration, const char* vocabulary) {
    const auto config = std::make_shared<stella_vslam::config>(calibration);
    const auto camera = config->yaml_node_["Camera"];
    const auto bridge = config->yaml_node_["DroneBridge"];
    const double anchor_timeout = bridge ? bridge["initialization_anchor_seconds"].as<double>(0.0) : 0.0;
    const double reset_after_loss = bridge ? bridge["reset_after_tracking_loss_seconds"].as<double>(0.0) : 0.0;
    const unsigned int confirmation_frames = bridge ? bridge["tracking_confirmation_frames"].as<unsigned int>(1) : 1;
    if (!std::isfinite(anchor_timeout) || anchor_timeout < 0
        || !std::isfinite(reset_after_loss) || reset_after_loss < 0 || confirmation_frames == 0) {
        throw std::runtime_error("invalid bridge recovery settings");
    }
    cv::setNumThreads(1);
    cv::Mat rgb(camera["rows"].as<int>(), camera["cols"].as<int>(), CV_8UC3);
    stella_vslam::system slam(config, vocabulary);
    slam.startup();

    const std::array<char, 8> magic = {'S', 'T', 'E', 'L', 'L', 'A', '0', '2'};
    const auto frame = slam.get_frame_publisher();
    const auto map = slam.get_map_publisher();
    try {
        write_items(pipe, magic.data(), magic.size());
        if (std::fflush(pipe) != 0) {
            throw std::runtime_error("failed to flush bridge startup handshake");
        }

        const bool report_features = std::getenv("STELLA_SLAM_REPORT_FEATURES") != nullptr;
        std::size_t frame_index = 0;
        bool native_tracked_in_lineage = false;
        bool lineage_confirmed = false;
        bool had_confirmed_map = false;
        std::uint32_t lineage = 0;
        unsigned int tracked_run = 0;
        std::optional<double> loss_since;
        double anchor_timestamp = 0.0;
        double timestamp;
        while (const auto timestamp_bytes = std::fread(&timestamp, 1, sizeof(timestamp), stdin)) {
            const auto frame_bytes = rgb.total() * rgb.elemSize();
            if (timestamp_bytes != sizeof(timestamp) || !std::isfinite(timestamp)
                || std::fread(rgb.data, 1, frame_bytes, stdin) != frame_bytes) {
                throw std::runtime_error("incomplete or invalid stamped RGB frame");
            }
            if (frame_index == 0) {
                anchor_timestamp = timestamp;
            } else if (loss_since && reset_after_loss > 0 && timestamp - *loss_since + 1e-9 >= reset_after_loss) {
                // End the old coordinate frame after allowing native relocalization.
                slam.request_reset();
                ++lineage;
                native_tracked_in_lineage = false;
                lineage_confirmed = false;
                tracked_run = 0;
                loss_since.reset();
                anchor_timestamp = timestamp;
            } else if (!native_tracked_in_lineage && anchor_timeout > 0 && timestamp - anchor_timestamp >= anchor_timeout) {
                // A window can retain too many stale matches for Stella's native re-anchor threshold.
                // Give the next frame a fresh anchor until the first valid map exists.
                slam.request_reset();
                anchor_timestamp = timestamp;
            }
            const auto pose = slam.feed_monocular_frame(rgb, timestamp);
            const auto tracking_state = frame->get_tracking_state();
            const bool native_tracked = tracking_state == "Tracking" && pose && pose->allFinite();
            if (native_tracked) {
                native_tracked_in_lineage = true;
                loss_since.reset();
                if (!lineage_confirmed && ++tracked_run >= confirmation_frames) {
                    lineage_confirmed = true;
                    had_confirmed_map = true;
                }
            } else {
                tracked_run = 0;
                if (native_tracked_in_lineage && !loss_since) {
                    loss_since = timestamp;
                }
            }
            const bool tracked = native_tracked && lineage_confirmed;
            const std::uint32_t state = tracked ? 1 : (had_confirmed_map || lineage > 0 ? 2 : 0);
            std::array<float, 12> transform{};
            std::vector<std::array<float, 3>> global, observed, keyframe_positions;

            if (tracked) {
                for (int row = 0; row < 3; ++row) {
                    for (int col = 0; col < 4; ++col) {
                        transform[row * 4 + col] = static_cast<float>((*pose)(row, col));
                    }
                }
                std::vector<std::shared_ptr<stella_vslam::data::landmark>> all_landmarks;
                std::set<std::shared_ptr<stella_vslam::data::landmark>> local_landmarks;
                std::vector<std::shared_ptr<stella_vslam::data::keyframe>> keyframes;
                map->get_landmarks(all_landmarks, local_landmarks);
                map->get_keyframes(keyframes);
                const auto point = [](auto& item) { return item.get_pos_in_world(); };
                global = snapshot(all_landmarks, point);
                observed = snapshot(frame->get_landmarks(), point);
                keyframe_positions = snapshot(keyframes, [](auto& item) -> stella_vslam::Vec3_t {
                    return item.get_pose_wc().template block<3, 1>(0, 3);
                });
            }

            if (report_features && frame_index % 20 == 0) {
                std::fprintf(stderr, "stella features frame=%zu stamp=%.6f status=%s keypoints=%zu associated=%zu lineage=%u\n",
                             frame_index, timestamp, tracking_state.c_str(), frame->get_keypoints().size(),
                             observed.size(), lineage);
            }
            ++frame_index;

            const std::uint32_t header[] = {state, static_cast<std::uint32_t>(global.size()),
                                            static_cast<std::uint32_t>(observed.size()),
                                            static_cast<std::uint32_t>(keyframe_positions.size()), lineage};
            write_items(pipe, header, 5);
            write_items(pipe, transform.data(), transform.size());
            write_items(pipe, global.data(), global.size());
            write_items(pipe, observed.data(), observed.size());
            write_items(pipe, keyframe_positions.data(), keyframe_positions.size());
            if (std::fflush(pipe) != 0) {
                throw std::runtime_error("failed to flush bridge response");
            }
        }
        if (std::ferror(stdin)) {
            throw std::runtime_error("failed to read bridge request");
        }
    } catch (...) {
        slam.shutdown();
        throw;
    }
    slam.shutdown();
}
} // namespace

int main(int argc, char** argv) {
    if (argc != 3) {
        std::fprintf(stderr, "Usage: drone-stella-bridge CALIBRATION_YAML FBOW_VOCABULARY\n");
        return 2;
    }
    // Stella logs through stdout. Preserve the original stream for protocol data.
    FILE* pipe = fdopen(dup(STDOUT_FILENO), "wb");
    if (!pipe || dup2(STDERR_FILENO, STDOUT_FILENO) < 0) {
        std::perror("failed to open bridge protocol stream");
        return 1;
    }
    try {
        run(pipe, argv[1], argv[2]);
        std::fclose(pipe);
        return 0;
    } catch (const std::exception& err) {
        std::fprintf(stderr, "drone-stella-bridge: %s\n", err.what());
        std::fclose(pipe);
        return 1;
    }
}
