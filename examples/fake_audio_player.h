#pragma once

#include "audio/audio_player.h"

namespace digital_human::testing {

// The tests advance the playback clock explicitly, independently of device timing.
class FakeAudioPlayer final : public digital_human::audio::IAudioPlayer {
public:
    bool Init(int sample_rate, int, int) override {
        sample_rate_ = sample_rate;
        initialized_ = true;
        return true;
    }
    void Destroy() override { initialized_ = false; }
    bool IsInitialized() const override { return initialized_; }
    bool LoadAudio(const float*, int num_samples, int channels) override {
        duration_ms_ = channels > 0
            ? static_cast<double>(num_samples / channels) * 1000.0
                / sample_rate_
            : 0.0;
        return true;
    }
    bool LoadAudio(const std::vector<float>& samples, int channels) override {
        return LoadAudio(samples.data(), static_cast<int>(samples.size()),
                         channels);
    }
    bool Play() override { state_ = digital_human::audio::AudioPlayerState::PLAYING; return true; }
    bool Pause() override { state_ = digital_human::audio::AudioPlayerState::PAUSED; return true; }
    bool Resume() override { return Play(); }
    bool Stop() override { state_ = digital_human::audio::AudioPlayerState::STOPPED; consumed_ = 0; return true; }
    digital_human::audio::AudioPlayerState GetState() const override { return state_; }
    bool IsPlaying() const override { return state_ == digital_human::audio::AudioPlayerState::PLAYING; }
    bool IsPaused() const override { return state_ == digital_human::audio::AudioPlayerState::PAUSED; }
    bool IsStopped() const override { return state_ == digital_human::audio::AudioPlayerState::STOPPED; }
    bool IsFinished() const override { return false; }
    void AdvanceFrames(int64_t frames) { consumed_ += frames; }
    int64_t GetConsumedFrames() const override { return consumed_; }
    double GetPlaybackPositionMs() const override { return static_cast<double>(consumed_) * 1000.0 / sample_rate_; }
    double GetDacTimeMs() const override { return GetPlaybackPositionMs(); }
    double GetTotalDurationMs() const override { return duration_ms_; }
    std::string GetLastErrorMsg() const override { return {}; }

private:
    int sample_rate_ = 48000;
    int64_t consumed_ = 0;
    double duration_ms_ = 0.0;
    bool initialized_ = false;
    digital_human::audio::AudioPlayerState state_ =
        digital_human::audio::AudioPlayerState::IDLE;
};

}  // namespace digital_human::testing
