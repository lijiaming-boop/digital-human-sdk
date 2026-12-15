#include "core/musetalk_pcm.h"
#include "digital_human_sdk.h"
#include "test_support.h"

#include <chrono>
#include <future>
#include <limits>

using namespace digital_human;
using namespace std::chrono_literals;

int main() {
    using Pcm = core::MuseTalkPcm;
    TestSuite t;
    Pcm pcm;
    std::vector<int16_t> buf;
    t.Check(!pcm.Push({1}, -1), "reject negative timestamp");
    t.Check(pcm.Push(std::vector<float>(200, .5f), 0), "12.5 ms chunk");
    t.Check(pcm.Push(std::vector<float>(200, -.5f), 12), "preserve fractional time");
    t.Check(!pcm.Push({1}, 0), "reject stale packet");
    auto first = std::async(std::launch::async, [&] { return pcm.Read(0, buf); });
    t.Check(first.wait_for(10ms) == std::future_status::timeout, "await lookahead");
    t.Check(pcm.Push(std::vector<float>(2160, 1.f), 25), "reach 160 ms");
    t.Check(first.get() == Pcm::Result::Ready && buf.size() == 16000, "one second");
    t.Check(buf[13439] == 0 && buf[13440] == 16384 && buf[13639] == 16384
            && buf[13640] == -16384 && buf[13840] == 32767, "exact centre and padding");
    t.Check(pcm.Push({2.f, -2.f, std::numeric_limits<float>::quiet_NaN()}, 180),
            "gap and out-of-range samples");
    pcm.End();
    t.Check(!pcm.Push({1}, 200), "no input after EOS");
    t.Check(pcm.Read(180, buf) == Pcm::Result::Ready && buf[13439] == 0 &&
            buf[13440] == 32767 && buf[13441] == -32767 && buf[13442] == 0 &&
            buf.back() == 0, "gap, clipping, tail padding");
    Pcm long_run;
    t.Check(long_run.Push({1.f}, 90000) && long_run.Read(0, buf) == Pcm::Result::Expired,
            "bounded history, no allocation for timestamp jump");
    auto waiting = std::async(std::launch::async, [&] { return long_run.Read(90000, buf); });
    long_run.End(true);
    t.Check(waiting.get() == Pcm::Result::Stopped, "stop wakes blocked matcher");

    SDKConfig cfg;
    cfg.musetalk_port = 65536;
    DigitalHumanSDK sdk;
    t.Check(sdk.Init(cfg) == SDKError::INVALID_CONFIG, "reject port overflow");
    cfg.musetalk_port = 18765;
    cfg.lipsync_model_dir = "conflicting-wav2lip";
    t.Check(sdk.Init(cfg) == SDKError::INVALID_CONFIG, "reject mixed model settings");
    cfg.lipsync_model_dir.clear();
    cfg.audio_sample_rate = 48000;
    t.Check(sdk.Init(cfg) == SDKError::INVALID_CONFIG, "require 16 kHz");
    cfg.audio_sample_rate = 16000;
    cfg.target_fps = 30;
    t.Check(sdk.Init(cfg) == SDKError::INVALID_CONFIG, "require 25 fps");
    return t.Finish("musetalk_pcm");
}
