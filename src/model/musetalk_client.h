#pragma once

#include <cstdint>
#include <functional>
#include <string>
#include <vector>
#include <mat.h>
#include <opencv2/core.hpp>

namespace digital_human::model {
constexpr int kMuseSide = 256;
bool MuseTalkReady(int port, int timeout_ms, std::string& error);
ncnn::Mat MuseTalkInfer(int port, int timeout_ms, const cv::Mat& bgr,
                        const std::vector<int16_t>& pcm,
                        const std::function<bool()>& cancelled, std::string& error);
}  // namespace digital_human::model
