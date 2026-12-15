#pragma once

#include <algorithm>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <limits>
#include <mutex>
#include <vector>

namespace digital_human::core {

// The model consumes 50 audio positions per second. At 25 fps, ten adjacent
// positions cover [t-80, t+120) ms. Keep additional context for the encoder.
class MuseTalkPcm {
public:
    static constexpr int kRate = 16000;
    static constexpr int kLookaheadMs = 160;
    static constexpr int kWindow = kRate;
    static constexpr int kPast = kWindow - kLookaheadMs * 16;
    enum class Result { Ready, Expired, Stopped };

    // Bounded even if detection fails for an entire video. Only the matcher
    // waits for data, so the PCM producer cannot block waiting for a face.
    bool Push(const std::vector<float>& samples, int64_t pts_ms) {
        if (samples.empty() || !ValidPts(pts_ms) || samples.size() > kCapacity)
            return false;
        std::lock_guard<std::mutex> lock(mutex_);
        if (ended_ || stopped_) return false;
        int64_t start = pts_ms * 16;
        // SDK file input truncates fractional ms. Preserve every sample when
        // a packet starts within one timestamp tick of the previous end.
        if (have_data_ && std::abs(start - end_) < 16) start = end_;
        if (start < end_) return false;
        if (start - end_ >= kCapacity) {
            std::fill(ring_.begin(), ring_.end(), 0);
        } else {
            for (auto n = end_; n < start; ++n) ring_[n % kCapacity] = 0;
        }
        end_ = start;
        for (float value : samples) {
            const float safe = std::isfinite(value) ? std::clamp(value, -1.f, 1.f) : 0.f;
            ring_[end_++ % kCapacity] = static_cast<int16_t>(std::lround(safe * 32767.f));
        }
        have_data_ = true;
        cv_.notify_all();
        return true;
    }

    Result Read(int64_t pts_ms, std::vector<int16_t>& window) {
        if (!ValidPts(pts_ms)) return Result::Expired;
        const int64_t start = pts_ms * 16 - kPast;
        std::unique_lock<std::mutex> lock(mutex_);
        cv_.wait(lock, [&] { return stopped_ || ended_ || end_ >= start + kWindow; });
        if (stopped_) return Result::Stopped;
        if (std::max<int64_t>(0, start) < end_ - kCapacity) return Result::Expired;
        window.assign(kWindow, 0);
        for (int64_t n = std::max<int64_t>(0, start); n < std::min(start + kWindow, end_); ++n)
            window[n - start] = ring_[n % kCapacity];
        return Result::Ready;
    }

    void End(bool stop = false) {
        std::lock_guard<std::mutex> lock(mutex_);
        ended_ = true;
        stopped_ |= stop;
        cv_.notify_all();
    }

private:
    static constexpr int64_t kCapacity = 60 * kRate;
    static bool ValidPts(int64_t pts_ms) {
        return pts_ms >= 0 && pts_ms < (std::numeric_limits<int64_t>::max() - kCapacity) / 16;
    }
    std::mutex mutex_;
    std::condition_variable cv_;
    std::vector<int16_t> ring_ = std::vector<int16_t>(kCapacity);
    int64_t end_ = 0;
    bool ended_ = false, stopped_ = false, have_data_ = false;
};
}  // namespace digital_human::core
