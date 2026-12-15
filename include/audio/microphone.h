#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>
#include "digital_human/export.h"

namespace digital_human::audio {

// Built with PortAudio and FFmpeg. The consumer runs on a dedicated thread,
// never in the audio callback. Stop it before detaching the ASR or VAD.
class DH_API Microphone {
public:
    using Consumer = std::function<bool(const float*, size_t, std::string&)>;
    Microphone();
    ~Microphone();
    Microphone(const Microphone&) = delete;
    Microphone& operator=(const Microphone&) = delete;

    struct Device {
        int index;
        std::string name;
        bool is_default;
    };
    static bool ListDevices(std::vector<Device>& devices, std::string& error);

    // -1 selects the default input device. Output: mono 16 kHz float PCM.
    bool Start(int device, Consumer consume, std::string& error);
    // Call from the thread that started capture, not the consumer callback.
    void Stop();
    std::string GetLastError() const;
    uint64_t DroppedBlocks() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace digital_human::audio
