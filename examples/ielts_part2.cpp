// Local bridge for the Part 2 practice page. Only examiner audio goes to the
// renderer. Candidate PCM is read from stdin and never written to disk here.
#include "dialog/sherpa_asr.h"
#include "digital_human_sdk.h"
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif

using namespace digital_human;

namespace {
void transcribe(const std::string& model_dir, bool check) {
    dialog::SherpaASRConfig config{model_dir};
    config.model_type = dialog::SherpaCTCModel::NeMo;
    std::string error;
    auto asr = dialog::CreateSherpaASR(config, error);
    if (!asr) throw std::runtime_error(error);
    if (check) return;
#ifdef _WIN32
    _setmode(_fileno(stdin), _O_BINARY);
#endif
    // Multiple final endpoints are expected, including pauses for thought.
    // End of input alone commits this attempt. Keep legitimate repetitions.
    auto segment = [](const dialog::Transcript& t) {
        if (!t.is_final) return;
        auto text = t.text;
        std::replace_if(text.begin(), text.end(),
            [](char c) { return c == '\n' || c == '\r' || c == '\t'; }, ' ');
        std::cout << t.start_ms << '\t' << t.end_ms << '\t' << text << '\n';
    };
    if (!asr->Start(segment, {}, error)) throw std::runtime_error(error);
    std::array<unsigned char, 640> bytes{};
    std::array<float, 320> pcm{};
    size_t total = 0;
    while (std::cin.read(reinterpret_cast<char*>(bytes.data()), bytes.size()) || std::cin.gcount()) {
        const auto count = static_cast<size_t>(std::cin.gcount());
        if (count % 2 || total + count > 120 * 16000 * 2)
            throw std::runtime_error("Expected at most 120 seconds of PCM16LE");
        total += count;
        for (size_t i = 0; i < count / 2; ++i) {
            const int v = bytes[2*i] | (bytes[2*i+1] << 8);
            pcm[i] = (v >= 32768 ? v - 65536 : v) / 32768.f;
        }
        if (!asr->PushAudio(pcm.data(), count / 2, error)) throw std::runtime_error(error);
    }
    if (!total || !std::cin.eof()) throw std::runtime_error("Missing or unreadable audio");
    if (!asr->Stop(error)) throw std::runtime_error(error);
}

void render(char** argv) {
    SDKConfig cfg;
    cfg.face_model_dir = argv[2];
    cfg.lipsync_model_dir = argv[3];
    cfg.wav2lip_bbox_bgr = true;
    cfg.enable_frame_pacing = false;
    cfg.inference_threads = 3;
    DigitalHumanSDK sdk;
    if (sdk.Init(cfg) != SDKError::OK) throw std::runtime_error(sdk.GetLastError());
    std::ofstream out(argv[6], std::ios::binary);
    if (!out) throw std::runtime_error("Cannot create examiner video");
    int64_t frames = 0;
    std::vector<unsigned char> jpeg;
    auto status = sdk.ProcessFile(argv[5], argv[4], [&](const cv::Mat& frame, int64_t pts) {
        if (pts != frames * 40) throw std::runtime_error("Unexpected video timestamp");
        cv::Mat scaled = frame;
        if (frame.cols > 768) {
            cv::resize(frame, scaled, {768, cvRound(frame.rows * 768.0 / frame.cols)},
                       0, 0, cv::INTER_AREA);
        }
        if (!cv::imencode(".jpg", scaled, jpeg, {cv::IMWRITE_JPEG_QUALITY, 94}) ||
            !out.write(reinterpret_cast<const char*>(jpeg.data()), jpeg.size()))
            throw std::runtime_error("Cannot write examiner frame");
        ++frames;
    });
    out.close();
    if (status != SDKError::OK) throw std::runtime_error(sdk.GetLastError());
    const auto metrics = sdk.GetMetrics();
    if (!out || !frames || metrics.frames_skipped || !metrics.inference_count)
        throw std::runtime_error("Missing examiner lip frames. Check avatar and model files.");
    std::cerr << "Rendered " << frames << " examiner frames\n";
}
}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc == 3 && (std::string(argv[1]) == "transcribe" || std::string(argv[1]) == "check"))
            transcribe(argv[2], std::string(argv[1]) == "check");
        else if (argc == 7 && std::string(argv[1]) == "render")
            render(argv);
        else {
            std::cerr << "ielts_part2 check|transcribe <nemo-en-dir>\n"
                         "ielts_part2 render <face-dir> <wav2lip-dir> <avatar> <wav> <mjpeg>\n";
            return 2;
        }
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "Part 2: " << e.what() << '\n';
        return 1;
    }
}
