#include "dialog/conversation_session.h"
#include "test_support.h"

#include <atomic>
#include <chrono>
#include <future>
#include <thread>

using namespace digital_human;
using namespace std::chrono_literals;

struct ASR : dialog::IASRClient {
    dialog::TranscriptCallback emit;
    bool Start(const dialog::TranscriptCallback& cb, const dialog::ASRCancelCheck&,
               std::string&) override {
        emit = cb;
        return true;
    }
    bool PushAudio(const float*, size_t, std::string&) override {
        emit({"部分", false});
        emit({"忽略", true, .2});
        emit({"你好", true, .95, 100, 800});
        emit({"你好", true, .95, 100, 800});
        return true;
    }
    bool Stop(std::string&) override { emit = {}; return true; }
};

struct Text : dialog::ITextGenerationClient {
    std::vector<dialog::GenerateRequest> seen;
    bool Generate(const dialog::GenerateRequest& request, const dialog::TextDeltaCallback& delta,
                  const dialog::CancelCheck&, std::string&) override {
        seen.push_back(request);
        delta(request.user_text == "打断" ? "等待。" : "好的。");
        return true;
    }
};

struct Speech : tts::ITTSClient {
    std::promise<void> speaking;
    std::atomic<bool> fail{false};
    bool Synthesize(const std::string& text, const tts::PCMCallback& send,
                    const tts::CancelCheck& cancelled, std::string&) override {
        if (fail.exchange(false)) return false;
        tts::PCMChunk pcm;
        pcm.samples.assign(3200, .1f);
        if (!send(std::move(pcm))) return false;
        if (text == "等待。") {
            speaking.set_value();
            while (!cancelled()) std::this_thread::sleep_for(1ms);
            return false;
        }
        return true;
    }
};

struct Sink : dialog::IDigitalHumanSink {
    std::vector<int64_t> audio, video;
    bool PushAudio(const std::vector<float>&, int64_t pts, std::string&) override {
        audio.push_back(pts);
        return true;
    }
    bool PushVideo(const cv::Mat&, int64_t pts, std::string&) override {
        video.push_back(pts);
        return true;
    }
    void Finish() override {}
};

int main() {
    TestSuite test;
    ASR asr;
    Text text;
    Speech speech;
    Sink sink;
    dialog::ConversationSession session(text, speech, sink);
    dialog::ConversationConfig config;
    config.auto_submit_asr = true;
    config.enable_barge_in = true;
    config.max_history_chars = 7;  // One 2-character question plus 3-character answer.
    config.system_prompt = "口语";
    std::atomic<int> transcripts{0}, errors{0}, completed{0};
    dialog::ConversationCallbacks cb;
    cb.on_transcript = [&](const auto&) { ++transcripts; (void)session.State(); };
    cb.on_error = [&](uint64_t, const auto&) { ++errors; };
    cb.on_turn_complete = [&](uint64_t) { ++completed; };
    cv::Mat avatar(64, 64, CV_8UC3, cv::Scalar::all(100));
    session.SetASRClient(&asr);
    if (!session.Start(config, avatar, cb) || !asr.emit) return 1;
    std::string error;
    float samples[160]{};
    test.Check(session.PushUserAudio(samples, 160, error) && session.WaitUntilIdle(2s),
               "ASR bound before Start can create a turn");
    test.Check(transcripts == 4, "deliver partial, rejected and repeated results to user");
    test.Check(session.SubmitUserText("追问") && session.WaitUntilIdle(2s), "follow-up");
    speech.fail = true;
    test.Check(session.SubmitUserText("失败") && session.WaitUntilIdle(2s), "failed TTS drains");
    test.Check(session.SubmitUserText("打断") && speech.speaking.get_future().wait_for(2s)
               == std::future_status::ready, "active reply");
    test.Check(!session.ClearHistory(), "reject reset in flight");
    asr.emit({"换题", true, .9, 1000, 1400});
    test.Check(session.WaitUntilIdle(2s), "barge-in followed by new reply");
    test.Check(session.ClearHistory(), "reset memory while idle");
    test.Check(session.SubmitUserText("重新") && session.WaitUntilIdle(2s), "fresh turn");
    session.Stop(true);
    test.Check(completed == 6 && errors == 1 && text.seen.size() == 6,
               "one completion per turn, no duplicate ASR submissions");
    if (text.seen.size() != 6) return 1;
    const auto& requests = text.seen;
    test.Check(requests[0].user_text == "你好" && requests[0].system_prompt == "口语"
               && requests[1].history.size() == 2 && requests[1].history[0].content == "你好",
               "UTF-8 character budget and system prompt");
    for (int i : {2, 3, 4}) {
        const auto& h = requests[i].history;
        test.Check(h.size() == 2 && h[0].role == "user" && h[0].content == "追问"
                   && h[1].role == "assistant" && h[1].content == "好的。",
                   "keep only a complete, successful pair");
    }
    test.Check(requests[4].user_text == "换题" && requests[5].history.empty(),
               "new transcript delivered and reset takes effect");
    for (const auto* stream : {&sink.audio, &sink.video}) {
        bool monotone = !stream->empty();
        for (size_t i = 1; i < stream->size(); ++i)
            monotone &= stream->at(i) > stream->at(i - 1);
        test.Check(monotone, "media timestamps advance across interruptions");
    }
    return test.Finish("conversation_turn");
}
