#include "audio/streaming_vad.h"
#include "dialog/conversation_session.h"
#include "dialog/sherpa_asr.h"
#include "test_support.h"
#include <atomic>
#include <chrono>
#include <future>
#include <thread>

using namespace digital_human;
using namespace std::chrono_literals;

namespace {
struct ASR final : dialog::IASRClient {
    dialog::TranscriptCallback emit;
    bool Start(const dialog::TranscriptCallback& cb, const dialog::ASRCancelCheck&,
               std::string&) override { emit = cb; return true; }
    bool PushAudio(const float*, size_t, std::string&) override { return true; }
    bool Stop(std::string&) override { emit = {}; return true; }
};

struct Model final : dialog::ITextGenerationClient {
    std::vector<dialog::GenerateRequest> requests;
    bool Generate(const dialog::GenerateRequest& req, const dialog::TextDeltaCallback& send,
                  const dialog::CancelCheck&, std::string&) override {
        requests.push_back(req);
        send(req.user_text == "first" ? "long." : "short.");
        return true;
    }
};

struct TTS final : tts::ITTSClient {
    bool Synthesize(const std::string& text, const tts::PCMCallback& send,
                    const tts::CancelCheck&, std::string&) override {
        tts::PCMChunk chunk;
        const bool first = text == "long.";
        chunk.samples.assign(first ? 16000 * 4 : 1600, first ? .1f : .2f);
        return send(std::move(chunk));
    }
};

struct Output final : dialog::IDigitalHumanSink {
    std::promise<void> playing;
    int first_samples = 0;
    int second_samples = 0;
    int64_t end = 0;
    int64_t next_video = 0;
    bool valid = true;
    bool PushAudio(const std::vector<float>& pcm, int64_t pts, std::string&) override {
        valid &= pts == end && pcm.size() <= 320;
        end += pcm.size() / 16;
        if (pcm.front() == .1f) {
            first_samples += static_cast<int>(pcm.size());
            valid &= second_samples == 0;
            if (first_samples == 3200) playing.set_value();
        }
        if (pcm.front() == .2f) second_samples += static_cast<int>(pcm.size());
        return true;
    }
    bool PushVideo(const cv::Mat&, int64_t pts, std::string&) override {
        if (pts != next_video) return false;
        next_video += 40;
        return true;
    }
    void Finish() override {}
};
}  // namespace

int main() {
    TestSuite t;
    std::string error;
    t.Check(!dialog::CreateSherpaASR({"missing-asr-dir"}, error) && !error.empty(),
            "fail fast without model or runtime");
    ASR asr;
    auto vad = audio::create_streaming_vad({});
    Model model;
    TTS tts;
    Output output;
    dialog::ConversationSession session(model, tts, output);
    session.SetASRClient(&asr);
    session.SetStreamingVAD(vad.get());
    dialog::ConversationConfig cfg;
    cfg.enable_barge_in = cfg.auto_submit_asr = cfg.pace_audio = true;
    cfg.max_pending_audio_chunks = 2;
    std::atomic<int> turns{0}, errors{0};
    dialog::ConversationCallbacks cb;
    cb.on_turn_complete = [&](uint64_t) { ++turns; };
    cb.on_error = [&](uint64_t, const auto&) { ++errors; };
    if (!session.Start(cfg, cv::Mat::zeros(16,16,CV_8UC3), cb) || !session.VoiceInputReady())
        return 1;
    auto ready = output.playing.get_future();
    auto start = std::chrono::steady_clock::now();
    asr.emit({"first", true, 1., 0, 500});
    if (ready.wait_for(2s) != std::future_status::ready) return 1;
    t.Check(std::chrono::steady_clock::now() - start >= 130ms,
            "sentence buffered by TTS is paced");
    std::vector<float> speech(480, .4f);
    for (int i = 0; i < 2; ++i)
        t.Check(session.PushUserAudio(speech.data(), speech.size(), error), "feed voice");
    t.Check(session.IsBusy(), "60 ms is below the VoiceStart threshold");
    start = std::chrono::steady_clock::now();
    session.PushUserAudio(speech.data(), speech.size(), error);
    t.Check(session.WaitUntilIdle(300ms), "90 ms of speech interrupts a blocked TTS producer");
    std::cout << "VAD event to idle (ms): " << std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - start).count() << '\n';
    asr.emit({"part", false, 1., 700, 900});
    t.Check(!session.IsBusy(), "partial transcript stays out of LLM");
    asr.emit({"second", true, 1., 700, 1000});
    if (!session.WaitUntilIdle(2s)) return 1;
    asr.emit({"third", true, 1., 1300, 1800});
    t.Check(session.WaitUntilIdle(2s), "follow-up drains");
    t.Check(session.Stop(true) == dialog::StopResult::Stopped && !session.VoiceInputReady(),
            "capture consumer stopped");
    t.Check(errors == 0 && turns == 3 && model.requests.size() == 3, "one event per turn");
    if (model.requests.size() == 3) {
        const auto& history = model.requests[2].history;
        t.Check(model.requests[1].history.empty() && history.size() == 2 &&
                history[0].content == "second", "interrupted reply absent from memory");
    }
    t.Check(output.valid && output.next_video > 0 && output.first_samples < 8000 &&
            output.second_samples == 3200, "bounded audio and monotonic media across barge-in");
    return t.Finish("voice_interrupt");
}
