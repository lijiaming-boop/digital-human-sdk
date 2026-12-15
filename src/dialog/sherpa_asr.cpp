#include "dialog/sherpa_asr.h"

#ifdef DH_HAS_SHERPA
#include <sherpa-onnx/c-api/c-api.h>
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <utility>
#endif

namespace digital_human::dialog {
#ifdef DH_HAS_SHERPA
namespace {
using Recognizer = std::unique_ptr<const SherpaOnnxOnlineRecognizer,
                                  decltype(&SherpaOnnxDestroyOnlineRecognizer)>;
using Stream = std::unique_ptr<const SherpaOnnxOnlineStream,
                              decltype(&SherpaOnnxDestroyOnlineStream)>;
using Result = std::unique_ptr<const SherpaOnnxOnlineRecognizerResult,
                              decltype(&SherpaOnnxDestroyOnlineRecognizerResult)>;

class SherpaASR final : public IASRClient {
public:
    SherpaASR(Recognizer recognizer, int tail_samples)
        : recognizer_(std::move(recognizer)), tail_samples_(tail_samples) {}

    bool Start(const TranscriptCallback& cb, const ASRCancelCheck& cancelled,
               std::string& error) override {
        error.clear();
        if (!cb || stream_) {
            error = "ASR requires a callback and a stopped stream";
            return false;
        }
        stream_.reset(SherpaOnnxCreateOnlineStream(recognizer_.get()));
        if (!stream_) {
            error = "sherpa-onnx failed to create an online stream";
            return false;
        }
        callback_ = cb;
        cancelled_ = cancelled;
        segment_start_ = received_ = 0;
        partial_.clear();
        return true;
    }

    bool PushAudio(const float* pcm, size_t count, std::string& error) override {
        error.clear();
        if (!stream_ || !pcm || !count) {
            error = "ASR requires a running stream and nonempty mono audio";
            return false;
        }
        // Bound the distance between endpoint checks even for file producers.
        while (count) {
            if (cancelled_ && cancelled_()) {
                error = "ASR cancelled";
                return false;
            }
            const auto n = static_cast<int32_t>(std::min<size_t>(320, count));
            SherpaOnnxOnlineStreamAcceptWaveform(stream_.get(), 16000, pcm, n);
            received_ += n;
            pcm += n;
            count -= n;
            if (!Decode(false, error)) return false;
        }
        return true;
    }

    bool Stop(std::string& error) override {
        error.clear();
        bool ok = true;
        if (stream_ && (!cancelled_ || !cancelled_())) {
            // The last utterance may not have a natural endpoint at EOF.
            // Allow for the English encoder's lookahead. Padding is never
            // included in received_, recordings or transcript timestamps.
            static const float tail[24000]{};
            SherpaOnnxOnlineStreamAcceptWaveform(stream_.get(), 16000, tail, tail_samples_);
            SherpaOnnxOnlineStreamInputFinished(stream_.get());
            ok = Decode(true, error);
        }
        stream_.reset();
        callback_ = {};
        cancelled_ = {};
        return ok;
    }

private:
    bool Decode(bool flush, std::string& error) {
        const auto* rec = recognizer_.get();
        const auto* stream = stream_.get();
        if (!flush && !SherpaOnnxIsOnlineStreamReady(rec, stream)) return true;
        while (SherpaOnnxIsOnlineStreamReady(rec, stream))
            SherpaOnnxDecodeOnlineStream(rec, stream);
        Result result(SherpaOnnxGetOnlineStreamResult(rec, stream),
                      SherpaOnnxDestroyOnlineRecognizerResult);
        if (!result || !result->text) {
            error = "sherpa-onnx returned no recognition result";
            return false;
        }
        const bool final = flush || SherpaOnnxOnlineStreamIsEndpoint(rec, stream);
        std::string text(result->text);
        const auto first = text.find_first_not_of(" \r\n\t");
        if (first != std::string::npos && (final || text != partial_)) {
            partial_ = text;
            text.erase(0, first);
            // Greedy CTC exposes no calibrated probability. Use Transcript's
            // accepted-result default, and never submit an empty endpoint.
            callback_({std::move(text), final, 1.0, segment_start_ / 16, received_ / 16});
        }
        if (final) {
            if (!flush) SherpaOnnxOnlineStreamReset(rec, stream);
            segment_start_ = received_;
            partial_.clear();
        }
        return true;
    }

    Recognizer recognizer_;
    const int tail_samples_;
    Stream stream_{nullptr, SherpaOnnxDestroyOnlineStream};
    TranscriptCallback callback_;
    ASRCancelCheck cancelled_;
    std::string partial_;
    int64_t segment_start_ = 0;
    int64_t received_ = 0;
};
}  // namespace
#endif

std::unique_ptr<IASRClient> CreateSherpaASR(const SherpaASRConfig& config, std::string& error) {
#ifndef DH_HAS_SHERPA
    (void)config;
    error = "Rebuild with -DDIGITAL_HUMAN_SHERPA_ROOT=<sherpa-onnx shared SDK>";
    return nullptr;
#else
    error.clear();
    if (config.model_dir.empty() || config.num_threads < 1 || config.num_threads > 64 ||
        !std::isfinite(config.endpoint_seconds) || config.endpoint_seconds < .1f ||
        config.endpoint_seconds > 2.f) {
        error = "Invalid ASR model directory, thread count or endpoint threshold";
        return nullptr;
    }
    const std::filesystem::path root(config.model_dir);
    const auto model = (root / "model.int8.onnx").string();
    const auto tokens = (root / "tokens.txt").string();
    for (const auto* file : {&model, &tokens}) {
        std::error_code ec;
        if (!std::filesystem::is_regular_file(*file, ec) ||
            std::filesystem::file_size(*file, ec) == 0 || ec) {
            error = "Missing or empty ASR file: " + *file;
            return nullptr;
        }
    }
    SherpaOnnxOnlineRecognizerConfig cfg{};
    cfg.feat_config = {16000, 80};
    const bool nemo = config.model_type == SherpaCTCModel::NeMo;
    if (nemo) cfg.model_config.nemo_ctc.model = model.c_str();
    else cfg.model_config.zipformer2_ctc.model = model.c_str();
    cfg.model_config.tokens = tokens.c_str();
    cfg.model_config.provider = "cpu";
    cfg.model_config.num_threads = config.num_threads;
    cfg.decoding_method = "greedy_search";
    cfg.enable_endpoint = 1;
    cfg.rule1_min_trailing_silence = 2.4f;
    cfg.rule2_min_trailing_silence = config.endpoint_seconds;
    cfg.rule3_min_utterance_length = 20.f;
    Recognizer rec(SherpaOnnxCreateOnlineRecognizer(&cfg), SherpaOnnxDestroyOnlineRecognizer);
    if (!rec) {
        error = "Could not load the online CTC recognizer";
        return nullptr;
    }
    return std::make_unique<SherpaASR>(std::move(rec), nemo ? 24000 : 8000);
#endif
}
}  // namespace digital_human::dialog
