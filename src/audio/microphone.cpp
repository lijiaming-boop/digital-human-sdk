#include "audio/microphone.h"

#include <array>
#include <atomic>
#include <chrono>
#include <cstring>
#include <mutex>
#include <thread>
#include <utility>
#include <portaudio.h>
extern "C" {
#include <libavutil/channel_layout.h>
#include <libswresample/swresample.h>
}

namespace digital_human::audio {
struct Microphone::Impl {
    static constexpr unsigned kBlocks = 16;
    struct Block { std::array<float, 960> data; size_t count; };
    std::array<Block, kBlocks> ring;
    std::atomic<unsigned> write{0}, read{0}, dropped{0};
    std::atomic<bool> stop{false};
    PaStream* stream = nullptr;
    bool initialized = false;
    SwrContext* resampler = nullptr;
    Consumer consumer;
    std::thread worker;
    std::mutex mutex;
    std::string error;

    // One writer and one reader. Never wait, allocate, log or call ASR here.
    static int Capture(const void* input, void*, unsigned long n,
                       const PaStreamCallbackTimeInfo*, PaStreamCallbackFlags flags,
                       void* arg) {
        auto& self = *static_cast<Impl*>(arg);
        if (self.stop.load(std::memory_order_relaxed)) return paComplete;
        unsigned pos = self.write.load(std::memory_order_relaxed);
        auto& block = self.ring[pos % kBlocks];
        if (!input || n == 0 || n > block.data.size() ||
            pos - self.read.load(std::memory_order_acquire) >= kBlocks) {
            ++self.dropped;
            return paContinue;
        }
        if (flags & paInputOverflow) ++self.dropped;
        std::memcpy(block.data.data(), input, n * sizeof(float));
        block.count = n;
        self.write.store(pos + 1, std::memory_order_release);
        return paContinue;
    }

    void Fail(const std::string& message) {
        std::lock_guard<std::mutex> lock(mutex);
        error = message;
        stop = true;
    }

    void Run() {
        std::array<float, 512> mono{};
        while (!stop.load()) {
            const unsigned pos = read.load(std::memory_order_relaxed);
            if (pos == write.load(std::memory_order_acquire)) {
                if (Pa_IsStreamActive(stream) <= 0 && !stop.load()) {
                    Fail("Microphone stream is no longer active");
                    return;
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(2));
                continue;
            }
            const auto& block = ring[pos % kBlocks];
            const auto* input = reinterpret_cast<const uint8_t*>(block.data.data());
            auto* output = reinterpret_cast<uint8_t*>(mono.data());
            const int n = swr_convert(resampler, &output, static_cast<int>(mono.size()),
                                      &input, static_cast<int>(block.count));
            read.store(pos + 1, std::memory_order_release);
            if (n < 0) { Fail("Cannot resample microphone audio"); return; }
            std::string reason;
            if (n && !consumer(mono.data(), n, reason)) {
                Fail(reason.empty() ? "Microphone consumer failed" : reason);
                return;
            }
        }
    }
};

Microphone::Microphone() : impl_(std::make_unique<Impl>()) {}
Microphone::~Microphone() { Stop(); }

bool Microphone::ListDevices(std::vector<Device>& devices, std::string& error) {
    devices.clear();
    error.clear();
    const auto init = Pa_Initialize();
    if (init != paNoError) { error = Pa_GetErrorText(init); return false; }
    struct Cleanup { ~Cleanup() { Pa_Terminate(); } } cleanup;
    const auto n = Pa_GetDeviceCount();
    if (n < 0) { error = Pa_GetErrorText(n); return false; }
    const auto selected = Pa_GetDefaultInputDevice();
    for (int i = 0; i < n; ++i) {
        const auto* info = Pa_GetDeviceInfo(i);
        if (info && info->maxInputChannels > 0)
            devices.push_back({i, info->name ? info->name : "", i == selected});
    }
    if (devices.empty()) error = "No microphone devices found";
    return !devices.empty();
}

bool Microphone::Start(int device, Consumer consume, std::string& error) {
    auto& m = *impl_;
    error.clear();
    if (!consume || device < -1 || m.initialized) {
        error = "Invalid microphone consumer, device or state";
        return false;
    }
    auto fail = [&](const std::string& reason) {
        error = reason;
        Stop();
        return false;
    };
    auto result = Pa_Initialize();
    if (result != paNoError) return fail(Pa_GetErrorText(result));
    m.initialized = true;
    PaStreamParameters params{};
    params.device = device < 0 ? Pa_GetDefaultInputDevice() : device;
    const auto* info = Pa_GetDeviceInfo(params.device);
    if (!info || info->maxInputChannels < 1) return fail("No usable microphone input device");
    params.channelCount = 1;
    params.sampleFormat = paFloat32;
    params.suggestedLatency = info->defaultLowInputLatency;
    int rate = 0;
    for (int candidate : {16000, 48000, 44100}) {
        if (Pa_IsFormatSupported(&params, nullptr, candidate) == paFormatIsSupported) {
            rate = candidate;
            break;
        }
    }
    if (!rate) return fail("Need a mono microphone supporting 16, 44.1 or 48 kHz");
#if LIBAVUTIL_VERSION_MAJOR >= 57
    AVChannelLayout mono = AV_CHANNEL_LAYOUT_MONO;
    if (swr_alloc_set_opts2(&m.resampler, &mono, AV_SAMPLE_FMT_FLT, 16000,
                           &mono, AV_SAMPLE_FMT_FLT, rate, 0, nullptr) < 0)
        return fail("Cannot allocate microphone resampler");
#else
    m.resampler = swr_alloc_set_opts(nullptr, AV_CH_LAYOUT_MONO, AV_SAMPLE_FMT_FLT, 16000,
                                     AV_CH_LAYOUT_MONO, AV_SAMPLE_FMT_FLT, rate, 0, nullptr);
#endif
    if (!m.resampler || swr_init(m.resampler) < 0) return fail("Cannot init microphone resampler");
    m.consumer = std::move(consume);
    m.stop = false;
    m.read = m.write = m.dropped = 0;
    {
        std::lock_guard<std::mutex> lock(m.mutex);
        m.error.clear();
    }
    result = Pa_OpenStream(&m.stream, &params, nullptr, rate, rate / 50, paNoFlag,
                           Impl::Capture, &m);
    if (result != paNoError) { m.stream = nullptr; return fail(Pa_GetErrorText(result)); }
    result = Pa_StartStream(m.stream);
    if (result != paNoError) return fail(Pa_GetErrorText(result));
    m.worker = std::thread([&m] {
        try { m.Run(); }
        catch (const std::exception& e) { m.Fail(e.what()); }
        catch (...) { m.Fail("Unexpected microphone worker error"); }
    });
    return true;
}

void Microphone::Stop() {
    auto& m = *impl_;
    m.stop = true;
    if (m.worker.joinable()) m.worker.join();
    if (m.stream) {
        Pa_AbortStream(m.stream);
        Pa_CloseStream(m.stream);
        m.stream = nullptr;
    }
    if (m.initialized) { Pa_Terminate(); m.initialized = false; }
    swr_free(&m.resampler);
    m.consumer = {};
}

std::string Microphone::GetLastError() const {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    return impl_->error;
}

uint64_t Microphone::DroppedBlocks() const { return impl_->dropped.load(); }
}  // namespace digital_human::audio
