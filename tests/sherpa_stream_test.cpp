// Real, optional offline recognizer check. Replays a recording twice.
#include "audio/audio_loader.h"
#include "dialog/sherpa_asr.h"
#include <algorithm>
#include <iostream>

using namespace digital_human;

int main(int argc, char** argv) {
    if (argc != 3) return 2;
    std::string error;
    auto asr = dialog::CreateSherpaASR({argv[1]}, error);
    if (!asr) { std::cerr << error << '\n'; return 1; }
    auto wav = audio::AudioLoader().load(argv[2]);
    if (wav.sampleRate != 16000 || wav.channels != 1 || wav.samples.empty()) return 1;
    int partials = 0, finals = 0;
    bool valid = true;
    int64_t end = 0;
    auto result = [&](const dialog::Transcript& t) {
        valid &= t.start_ms >= end && t.end_ms > t.start_ms && !t.text.empty();
        if (t.is_final) { ++finals; end = t.end_ms; }
        else ++partials;
        std::cout << (t.is_final ? "final" : "partial") << " " << t.start_ms
                  << ".." << t.end_ms << " " << t.text << '\n';
    };
    if (!asr->Start(result, {}, error)) return 1;
    const std::vector<float> silence(24000, 0.f);
    for (int n = 0; n < 2; ++n) {
        int before = finals;
        for (size_t i = 0; i < wav.samples.size(); i += 320) {
            if (!asr->PushAudio(wav.samples.data() + i,
                                std::min<size_t>(320, wav.samples.size() - i), error)) return 1;
        }
        if (!asr->PushAudio(silence.data(), silence.size(), error) || finals == before) return 1;
    }
    if (!asr->Stop(error) || asr->PushAudio(silence.data(), 320, error)) return 1;
    std::cout << "partials=" << partials << " finals=" << finals << '\n';
    return valid && partials && finals >= 2 ? 0 : 1;
}
