#include "model/musetalk_client.h"
#include "core/musetalk_pcm.h"
#include "network/http_client.h"
#include <algorithm>
#include <utility>

namespace digital_human::model {
namespace {
constexpr size_t kPixels = kMuseSide * kMuseSide;
constexpr size_t kImageBytes = kPixels * 3;
constexpr char kHello[] = "MuseTalk/1.5 PCM16LE-16000-840-160 BGR8-256";

bool Exchange(int port, int timeout_ms, const char* path, std::string body,
              size_t expected, const std::function<bool()>& cancelled,
              std::string& reply, std::string& error) {
#ifdef DH_MUSETALK_HTTP
    network::HttpRequest request;
    request.url = "http://127.0.0.1:" + std::to_string(port) + path;
    request.disable_proxy = true;
    request.headers = {"Content-Type: application/octet-stream", "Expect:"};
    request.body = std::move(body);
    request.connect_timeout_ms = std::min(500, timeout_ms);
    request.request_timeout_ms = timeout_ms;
    request.max_response_bytes = static_cast<int64_t>(expected);
    network::HttpResponseInfo response;
    reply.reserve(expected);
    auto receive = [&](const uint8_t* data, size_t size) {
        if (size > expected - reply.size()) return false;
        reply.append(reinterpret_cast<const char*>(data), size);
        return true;
    };
    if (!network::HttpClient().Post(request, receive, cancelled, response, error)) return false;
    if (response.status_code != 200 || response.content_type != "application/octet-stream"
        || reply.size() != expected) {
        error = "unexpected MuseTalk response size, status or content type";
        return false;
    }
    return true;
#else
    error = "MuseTalk needs DIGITAL_HUMAN_ENABLE_HTTP and libcurl";
    return false;
#endif
}
}  // namespace

bool MuseTalkReady(int port, int timeout_ms, std::string& error) {
    std::string reply;
    if (!Exchange(port, timeout_ms, "/v1/ready", {}, sizeof(kHello) - 1, {}, reply, error))
        return false;
    if (reply == kHello) return true;
    error = "incompatible MuseTalk protocol";
    return false;
}

ncnn::Mat MuseTalkInfer(int port, int timeout_ms, const cv::Mat& bgr,
                        const std::vector<int16_t>& pcm,
                        const std::function<bool()>& cancelled, std::string& error) {
    if (bgr.size() != cv::Size(kMuseSide, kMuseSide) || bgr.type() != CV_8UC3
        || pcm.size() != core::MuseTalkPcm::kWindow) {
        error = "invalid MuseTalk image or PCM dimensions";
        return {};
    }
    std::string body;
    body.reserve(kImageBytes + 2 * pcm.size());
    for (int y = 0; y < bgr.rows; ++y)
        body.append(bgr.ptr<char>(y), kMuseSide * 3);
    for (uint16_t sample : pcm) {
        body.push_back(static_cast<char>(sample & 255));
        body.push_back(static_cast<char>(sample >> 8));
    }
    std::string reply;
    if (!Exchange(port, timeout_ms, "/v1/frame", std::move(body), kImageBytes,
                  cancelled, reply, error)) return {};
    auto result = ncnn::Mat::from_pixels(reinterpret_cast<const unsigned char*>(reply.data()),
                                         ncnn::Mat::PIXEL_BGR2RGB, kMuseSide, kMuseSide);
    const float norm[] = {1.f / 255, 1.f / 255, 1.f / 255};
    result.substract_mean_normalize(nullptr, norm);
    return result;
}
}  // namespace digital_human::model
