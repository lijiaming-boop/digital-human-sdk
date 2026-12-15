#include <algorithm>
#include <iostream>
#include <vector>
#include <cmath>
#include <opencv2/imgproc.hpp>

#include "core/face_mask_generator.h"
#include "digital_human/log_macros.h"

namespace digital_human {
namespace core {

struct FaceMaskGenerator::Impl {

cv::Mat generateMouthMask(const cv::Size& image_size,
                                             const std::vector<cv::Point>& landmarks,
                                             int dilate_radius,
                                             int blur_sigma)
{
    // 1. 先初始化为空白图像
    cv::Mat mask = cv::Mat::zeros(image_size, CV_8UC1);

    // 2. 检查关键点个数
    if (landmarks.size() < 68) {
        DH_LOG_ERROR("face_mask") << "Error: Invalid landmarks count: "
                  << landmarks.size();
        return mask;
    }

    // 3. 提取嘴唇外轮廓关键点 48~67
    std::vector<cv::Point> mouth_points;
    mouth_points.reserve(20);
    for (int i = 48; i <= 67; ++i) {
        mouth_points.push_back(landmarks[i]);
    }

    // 4. 绘制嘴部区域，这里是一个闭合多边形
    const cv::Point* ppt[1] = { mouth_points.data() };
    int npt[] = { static_cast<int>(mouth_points.size()) };
    cv::fillPoly(mask, ppt, npt, 1, cv::Scalar(255));

    // 5. 区域膨胀，增加嘴部覆盖范围
    if (dilate_radius > 0) {
        int k_size = dilate_radius * 2 + 1;
        cv::Mat kernel = cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(k_size, k_size));
        cv::dilate(mask, mask, kernel);
    }

    // 6. 让边界柔和，无需锐边
    if (blur_sigma > 0) {
        if (blur_sigma % 2 == 0) {
            blur_sigma++;
        }
        cv::GaussianBlur(mask, mask, cv::Size(blur_sigma, blur_sigma), 0);
    }

    // 7. 归一化成浮点型 (0~255 -> 0~1.0)
    cv::Mat mask_float;
    mask.convertTo(mask_float, CV_32FC1, 1.0 / 255.0);
    return mask_float;
}

cv::Mat to3ChannelMask(const cv::Mat& alpha_mask) const {
    if (alpha_mask.empty()) {
        return cv::Mat();
    }

    cv::Mat alpha_f;

    // 如果输入是 8 位图，先归一化到 0.0-1.0。
    if (alpha_mask.type() != CV_32FC1) {
        alpha_mask.convertTo(alpha_f, CV_32FC1, 1.0 / 255.0);
    } else {
        alpha_f = alpha_mask;
    }

    std::vector<cv::Mat> channels(3, alpha_f);

    cv::Mat mask_3c;
    cv::merge(channels, mask_3c);

    return mask_3c;
}
};

FaceMaskGenerator::FaceMaskGenerator() : impl_(std::make_unique<Impl>()) {}
FaceMaskGenerator::~FaceMaskGenerator() = default;

FaceMaskGenerator::FaceMaskGenerator(FaceMaskGenerator&&) noexcept = default;
FaceMaskGenerator& FaceMaskGenerator::operator=(FaceMaskGenerator&&) noexcept = default;

// 外部调用接口
cv::Mat FaceMaskGenerator::generateMouthMask(const cv::Size& image_size,
                                             const std::vector<cv::Point>& landmarks,
                                             int dilate_radius,
                                             int blur_kernel_size) {
    return impl_->generateMouthMask(image_size, landmarks, dilate_radius,
                                    blur_kernel_size);
}

cv::Mat FaceMaskGenerator::generatePreciseMouthAlphaMask96(
    const std::vector<cv::Point2f>& landmarks_96
) {
    return generateMouthAlpha(landmarks_96, 96);
}

cv::Mat FaceMaskGenerator::generateMouthAlpha(
    const std::vector<cv::Point2f>& landmarks, int side) {
    if (side < 1 || side > 1024) return {};
    cv::Mat alpha = cv::Mat::zeros(side, side, CV_32F);
    if (landmarks.size() < 68) return alpha;

    std::vector<cv::Point> mouth;
    for (int i = 48; i < 68; ++i) {
        const auto& pt = landmarks[i];
        if (!std::isfinite(pt.x) || !std::isfinite(pt.y)
            || std::abs(pt.x) > 2 * side || std::abs(pt.y) > 2 * side)
            return alpha;
        mouth.emplace_back(cvRound(pt.x), cvRound(pt.y));
    }
    std::vector<cv::Point> hull;
    cv::convexHull(mouth, hull);
    if (hull.size() < 3) return alpha;

    // Keep the interior opaque, including space for a closed mouth to open.
    // Only feather outside the lips. Scale the transition with mouth width.
    cv::Mat outside(side, side, CV_8U, cv::Scalar(255));
    cv::fillConvexPoly(outside, hull, cv::Scalar(0));
    cv::Mat distance;
    cv::distanceTransform(outside, distance, cv::DIST_L2, 5);
    const float width = static_cast<float>(cv::boundingRect(hull).width);
    const float core = std::max(1.f, width * .09f);
    const float feather = std::max(2.f, width * .18f);
    for (int y = 0; y < side; ++y) {
        auto* row = alpha.ptr<float>(y);
        const auto* dist = distance.ptr<float>(y);
        for (int x = 0; x < side; ++x) {
            const float t = std::clamp((dist[x] - core) / feather, 0.f, 1.f);
            const int edge = std::min({x, y, side - 1 - x, side - 1 - y});
            row[x] = (1.f - t * t * (3.f - 2.f * t))
                   * std::min(1.f, edge / (0.5f * feather));
        }
    }
    return alpha;
}

cv::Mat FaceMaskGenerator::to3ChannelMask(const cv::Mat& alpha_mask) const {
    return impl_->to3ChannelMask(alpha_mask);
}

} // namespace core
} // namespace digital_human