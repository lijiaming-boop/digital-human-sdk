// Optional end-to-end check. No chat service, TTS or audio device required.
#include "digital_human_sdk.h"
#include <opencv2/imgcodecs.hpp>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <stdexcept>

using namespace digital_human;
using Clock = std::chrono::steady_clock;

int main(int argc, char** argv) {
    if (argc != 4 && argc != 6) {
        std::cerr << "Usage: musetalk_smoke <face_model_dir> <avatar> <port> [audio new_frames_dir]\n";
        return 2;
    }
    SDKConfig config;
    const auto end = argv[3] + std::strlen(argv[3]);
    auto parsed = std::from_chars(argv[3], end, config.musetalk_port);
    if (parsed.ec != std::errc{} || parsed.ptr != end || config.musetalk_port <= 0) return 2;
    config.face_model_dir = argv[1];
    config.musetalk_timeout_ms = 30000;  // Allow a CPU diagnostic run.
    config.enable_frame_pacing = false;
    DigitalHumanSDK sdk;
    if (sdk.Init(config) != SDKError::OK || sdk.Start() != SDKError::OK) {
        std::cerr << sdk.GetLastError() << '\n';
        return 1;
    }

    if (argc == 6) {
        // Keep original-resolution PNGs for inspecting the mouth before video encoding.
        const std::filesystem::path output(argv[5]);
        std::error_code error;
        if (!std::filesystem::create_directories(output, error)) {
            std::cerr << "Use a new, writable directory for the frames\n";
            return 2;
        }
        int64_t count = 0;
        auto status = sdk.ProcessFile(argv[4], argv[2], [&](const cv::Mat& frame, int64_t pts) {
            if (pts != 40 * count) throw std::runtime_error("unexpected output timestamp");
            if (!cv::imwrite((output / (std::to_string(count) + ".png")).string(), frame))
                throw std::runtime_error("failed to write frame");
            ++count;
        });
        const auto metrics = sdk.GetMetrics();
        std::cout << "frames=" << count << " failures=" << metrics.frames_skipped
                  << " mean_infer_ms=" << metrics.avg_inference_ms << '\n';
        if (status != SDKError::OK) std::cerr << sdk.GetLastError() << '\n';
        return status == SDKError::OK && count && metrics.frames_skipped == 0
            && metrics.inference_count == count ? 0 : 1;
    }
    const auto avatar = cv::imread(argv[2]);
    if (avatar.empty()) return 2;
    constexpr int count = 8;
    const auto start = Clock::now();
    for (int i = 0; i < count; ++i) {
        std::vector<float> block(640);
        if (i >= 4) {
            for (size_t n = 0; n < block.size(); ++n)
                block[n] = static_cast<float>(.2 * std::sin(2 * CV_PI * 250 * n / 16000));
        }
        if (sdk.PushAudio(block, i * 40) != SDKError::OK ||
            sdk.PushVideo(avatar, i * 40) != SDKError::OK) return 1;
    }
    sdk.MarkAudioEOS();
    sdk.MarkVideoEOS();
    cv::Mat first;
    double first_ms = 0, peak_change = 0;
    for (int i = 0; i < count; ++i) {
        cv::Mat frame;
        int64_t pts = -1;
        auto status = sdk.GetOutputFrame(frame, pts, 35000);
        if (status != SDKError::OK || pts != 40 * i || frame.size() != avatar.size()) {
            std::cerr << "Missing frame or invalid PTS at " << i << ": "
                      << SDKErrorToString(status) << '\n';
            return 1;
        }
        if (i == 0) {
            first_ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
            first = frame;
        }
        peak_change = std::max(peak_change, cv::norm(first, frame, cv::NORM_INF));
    }
    const double seconds = std::chrono::duration<double>(Clock::now() - start).count();
    cv::Mat unused;
    int64_t pts = -1;
    if (sdk.GetOutputFrame(unused, pts, 2000) != SDKError::NOT_RUNNING) return 1;
    const auto metrics = sdk.GetMetrics();
    if (sdk.Stop() != SDKError::OK) return 1;
    std::cout << "frames=" << metrics.total_frames_out << " failures=" << metrics.frames_skipped
              << " first_ms=" << first_ms << " mean_infer_ms=" << metrics.avg_inference_ms
              << " throughput_fps=" << count / seconds
              << " peak_pixel_change=" << peak_change << '\n';
    return (metrics.inference_count == count && metrics.frames_skipped == 0
            && metrics.total_frames_out == count && peak_change > 0) ? 0 : 1;
}
