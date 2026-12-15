#include "core/inference_worker.h"
#include "core/musetalk_pcm.h"
#include "core/render_thread.h"
#include "digital_human_sdk.h"
#include "model/output_processor.h"
#include "test_support.h"

using namespace digital_human;
using namespace digital_human::core;

int main(int argc, char** argv) {
    if (argc != 3) return 2;
    TestSuite t;
    SDKConfig cfg;
    cfg.musetalk_port = std::stoi(argv[1]);
    DigitalHumanSDK sdk;
    t.Check(sdk.Init(cfg) == SDKError::OK, "ready service, no Wav2Lip");
    t.Check(sdk.LoadLipSyncModel("other") == SDKError::INVALID_CONFIG, "reject backend change");
    t.Check(sdk.Start() == SDKError::FACE_MODEL_LOAD_FAILED, "still need detector");
    DigitalHumanSDK wrong;
    cfg.musetalk_port = std::stoi(argv[2]);
    t.Check(wrong.Init(cfg) == SDKError::MODEL_LOAD_FAILED, "reject wrong protocol");

    ThreadSafeQueue<InferenceTask> jobs;
    ThreadSafeQueue<InferenceOutputPacket> generated;
    ThreadSafeQueue<OutputFramePacket> frames;
    model::OutputProcessor processor;
    RenderThread render;
    RenderConfig rc;
    rc.enable_frame_pacing = false;
    rc.target_fps = 25;
    render.SetConfig(rc);
    render.SetInputQueue(&generated);
    render.SetOutputQueue(&frames);
    render.SetOutputProcessor(&processor);
    InferenceWorker worker;
    InferenceWorkerConfig wc;
    wc.musetalk_port = std::stoi(argv[1]);
    wc.musetalk_timeout_ms = 300;
    worker.SetConfig(wc);
    worker.SetInputQueue(&jobs);
    worker.SetOutputQueue(&generated);
    if (!render.Start() || !worker.Start()) return 1;
    cv::Mat source(256, 272, CV_8UC3, cv::Scalar(15, 25, 35));
    for (int i = 0; i < 5; ++i) {
        InferenceTask job;
        job.face.header.pts_ms = 40 * i;
        job.face.header.seq_id = i + 1;
        job.mel.InheritHeader(job.face.header);
        auto& face = job.face.payload;
        face.aligned_face = source(cv::Rect(8, 0, 256, 256));  // padded row stride
        face.original_face = face.aligned_face;
        face.M_inv = cv::Mat::eye(2, 3, CV_64F);
        face.face_mask = cv::Mat::zeros(256, 256, CV_32F);
        face.face_mask(cv::Rect(100, 150, 56, 35)).setTo(1);
        job.pcm_window.assign(MuseTalkPcm::kWindow, 0);
        job.pcm_window[MuseTalkPcm::kPast] = -1234 + i;
        jobs.Push(std::move(job));
    }
    jobs.Push(InferenceTask::EOS());
    for (int i = 0; i < 5; ++i) {
        OutputFramePacket frame;
        if (!frames.WaitAndPop(frame, 3000) || frame.payload.empty()) return 1;
        t.Check(frame.header.pts_ms == i * 40 && frame.header.seq_id == i + 1,
                "same frame metadata");
        const auto centre = frame.payload.at<cv::Vec3b>(160, 125);
        t.Check(frame.payload.at<cv::Vec3b>(50, 50) == cv::Vec3b(15, 25, 35),
                "face outside mask is unchanged");
        if (i == 0 || i == 4) {
            t.Check(centre == cv::Vec3b(31, 72, 220), "BGR round trip and recovery");
        } else {
            t.Check(centre == cv::Vec3b(15, 25, 35), "invalid response passes original through");
        }
    }
    OutputFramePacket eos;
    t.Check(frames.WaitAndPop(eos, 1000) && eos.header.IsEOS(), "EOS reaches renderer");
    t.Check(worker.Wait(1000) && render.Wait(1000), "clean exit");
    const auto stats = worker.GetMetrics();
    t.Check(stats.total_success == 2 && stats.total_failures == 3 && stats.total_retries == 0,
            "failures counted exactly once");
    return t.Finish("musetalk_transport");
}
