#pragma once

#include <memory>
#include "dialog/asr_client.h"

namespace digital_human::dialog {

enum class SherpaCTCModel { Zipformer, NeMo };

// Stream 16 kHz mono floats from one producer. Stop the producer before
// stopping/replacing the client. Callbacks run on the producer's thread.
struct SherpaASRConfig {
    std::string model_dir;  // Online CTC: model.int8.onnx + tokens.txt
    int num_threads = 2;
    float endpoint_seconds = 1.0f;
    SherpaCTCModel model_type = SherpaCTCModel::Zipformer;
};

// Validate assets and load the recognizer before opening the microphone.
// Returns nullptr with an actionable error in builds without sherpa-onnx.
DH_API std::unique_ptr<IASRClient> CreateSherpaASR(
    const SherpaASRConfig& config, std::string& error);

}  // namespace digital_human::dialog
