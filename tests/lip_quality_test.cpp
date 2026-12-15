#include "test_support.h"
#include "core/face_mask_generator.h"
#include "model/model_inferencer.h"
#include "model/output_processor.h"

#include <opencv2/imgproc.hpp>
#include <cmath>
#include <filesystem>

using namespace digital_human;

int main(int argc, char** argv) {
    TestSuite test;
    cv::setNumThreads(2);
    core::FaceMaskGenerator masks;
    model::OutputProcessor renderer;
    test.Check(!renderer.ConfigureSuperResolution("missing-fsrcnn.pb"),
               "explicit bad SR model must fail");

    // A tiny weightless ncnn graph exercises native-side warmup and output validation.
    // It copies channels 3..5 and deliberately does not simulate lip motion.
    const auto fixture = std::filesystem::path(PROJECT_SOURCE_DIR) /
                         "tests/fixtures/face_crop.txt";
    model::ModelInferencer net;
    test.Check(net.SetFaceSize(192) && net.Init(fixture.string(), fixture.string()),
               "192px ncnn warmup");
    test.Check(!net.SetFaceSize(96), "initialized network cannot change shape");
    ncnn::Mat audio(16, 80, 1), input(192, 192, 6);
    audio.fill(0.f);
    input.fill(.5f);
    auto output = net.Infer(audio, input);
    test.Check(output.w == 192 && output.h == 192 && output.c == 3,
               "native output reaches renderer");
    test.Check(net.Infer(audio, ncnn::Mat(96, 96, 6)).empty(), "reject off-size input");

    for (int side : {96, 192, 256}) {
        const float scale = side / 96.f;
        std::vector<cv::Point2f> landmarks(68);
        for (int k = 0; k < 20; ++k) {
            const double angle = k * CV_PI / 10;
            landmarks[48 + k] = cv::Point2f(48 + 17 * std::cos(angle),
                                            70 + 4 * std::sin(angle)) * scale;
        }
        const auto mask = masks.generateMouthAlpha(landmarks, side);
        test.Check(mask.size() == cv::Size(side, side) && mask.type() == CV_32F,
                   "native mask grid");
        test.Check(mask.at<float>(cvRound(70 * scale), side / 2) == 1.f &&
                   cv::countNonZero(mask.row(1)) == 0, "opaque lips, clear background");
        test.Check(cv::countNonZero((mask > .05) & (mask < .95)) > 0, "soft boundary");

        const int width = side == 96 ? 448 : side;
        ncnn::Mat frame(width, side, 3);
        frame.fill(0.f);
        for (int y = 0; y < side; ++y) {
            float* r = frame.channel(0).row(y);
            std::fill(r + (width - side) / 2, r + (width + side) / 2, 1.f);
        }
        cv::Mat original(640, 800, CV_8UC3, cv::Scalar(250, 20, 0));
        cv::Mat inverse = (cv::Mat_<double>(2,3) << 2./scale, 0., 300., 0., 2./scale, 200.);
        auto full = renderer.Process(frame, original, mask, inverse);
        auto roi = renderer.ProcessROI(frame, original, mask, inverse);
        test.Check(!roi.empty() && !full.empty(), "rendered image");
        if (roi.empty() || full.empty()) return 1;
        test.Near(cv::norm(full, roi, cv::NORM_INF), 0., 1., "ROI and full agree");
        auto centre = roi.at<cv::Vec3b>(340, 396);
        test.Check(centre[2] >= 242 && centre[0] <= 13, "no old mouth ghost at core");
        test.Check(roi.at<cv::Vec3b>(260, 396) == original.at<cv::Vec3b>(260, 396),
                   "non-mouth pixels preserved");
        cv::Mat screen_mask = cv::Mat::ones(original.size(), CV_32F);
        auto clipped = renderer.ProcessROI(frame, original, screen_mask, inverse);
        test.Check(clipped.at<cv::Vec3b>(199, 300) == original.at<cv::Vec3b>(199, 300),
                   "screen-space alpha cannot paint outside inverse warp");
        if (side == 96) {
            // Two grey patches 153 levels apart, projected at 3x magnification.
            ncnn::Mat chart(96, 96, 3);
            chart.fill(.5f);
            for (int c = 0; c < 3; ++c)
                for (int y = 67; y <= 73; ++y)
                    for (int x = 35; x <= 60; ++x)
                        chart.channel(c).row(y)[x] = x < 48 ? .2f : .8f;
            cv::Mat neutral(original.size(), CV_8UC3, cv::Scalar::all(128));
            cv::Mat project = (cv::Mat_<double>(2,3) << 3,0,200,0,3,100);
            auto check_contrast = [&] {
                auto rendered = renderer.ProcessROI(chart, neutral, mask, project);
                double dark = cv::mean(rendered(cv::Rect(324,307,12,7)))[0];
                double bright = cv::mean(rendered(cv::Rect(352,307,12,7)))[0];
                std::cout << "Mouth patch contrast: " << bright - dark << " / 153\n";
                test.Near(bright - dark, 153., 8., "retain local contrast at 3x");
            };
            check_contrast();
            if (argc <= 1) continue;
            test.Check(renderer.ConfigureSuperResolution(argv[1], side), "FSRCNN x2 warmup");
            check_contrast();
            auto hd = renderer.ProcessROI(frame, original, mask, inverse);
            test.Check(!hd.empty() && hd.at<cv::Vec3b>(340, 396)[2] > 220 &&
                       hd.at<cv::Vec3b>(260, 396) == original.at<cv::Vec3b>(260, 396),
                       "SR preserves affine registration");
            test.Check(renderer.ConfigureSuperResolution(""), "disable SR");
        }
    }
    return test.Finish("lip_quality");
}
