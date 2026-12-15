# 口型清晰度与实时对话

已有 96×96 模型的用户可以先用默认配置重新编译。默认回贴保留生成嘴唇的完整像素，在口周做渐变和有限的肤色校正。若放大到高清头像后仍缺少细节，可以单独启用 FSRCNN x2，对比画质和渲染耗时。

## 1. 编译和验证

按 [README](../../README.md) 安装 ncnn、OpenCV、FFmpeg、PortAudio 和 libcurl。CPU 构建示例使用以下命令。由于 C++ 配置结构增加了字段，调用方也要重新编译。

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DDIGITAL_HUMAN_REQUIRE_NCNN_VULKAN=OFF
cmake --build build --parallel 4
ctest --test-dir build -L unit --output-on-failure
```

如需超分，OpenCV 构建要包含 contrib 的 `dnn_superres`。下面的下载脚本只获取 [FSRCNN x2](https://github.com/Saafke/FSRCNN_Tensorflow/tree/master/models)，校验 SHA-256 后写入本地。它不会覆盖已有的不同文件。

```bash
python3 tools/fetch_lip_sr.py
./build/bin/lip_quality_test models/FSRCNN_x2.pb
```

测试会故意加载一次不存在的文件和传入一次错误尺寸，最后以退出码和失败数判定结果。测试中的 ncnn 图只取输入的后三个通道，不需要 Wav2Lip 权重。它验证 192 像素的张量传递，另外用合成数据验证 96、192、256 三种回贴尺寸。

## 2. 模型和画质

| 配置 | 默认值 | 用途 |
| --- | --- | --- |
| `SDKConfig::face_size` | 96 | 与实际 ncnn 权重的输入边长一致，示例读取 `DH_FACE_SIZE` |
| `SDKConfig::lipsync_model_dir` | 示例使用 `models/` | 可用 `DH_LIPSYNC_DIR` 选择另一套同接口的权重 |
| `SDKConfig::lip_super_resolution_model` | 空 | 示例读取 `DH_LIP_SR_MODEL`，指定 FSRCNN x2 的 .pb 文件 |
| `SDKConfig::face_model_dir` | 示例使用 `models/face/` | 按[人脸模型说明](../models/face_models.md)放置 SCRFD 和 2D106 |

口型目录内的文件名为 `Wav2Lip-SD-GAN-opt.param` 和 `Wav2Lip-SD-GAN-opt.bin`。使用其他名称时，可直接调用 `Pipeline::InitModelInferencer(param, bin)`。接口沿用 ncnn 的 `audio_sequences`（16×80×1）、`face_sequences`（边长×边长×6，遮下半脸 RGB 加完整 RGB）和 `output`（浮点 RGB，值域 0 到 1）。输出高度应等于配置边长，宽图取中央方形区域。支持边长 32 到 1024。模型的预处理和输出布局必须匹配。

**现有 96 权重请保持 96。** 调大参数无法增加学到的细节。启用 FSRCNN 时，96 输入可以产生 192 的回贴图，遮罩继续使用原坐标。配置了错误的超分模型会导致初始化失败。运行中超分失败会记日志并切回普通渲染。超分增加 CPU 开销，也可能放大伪影，部署前建议比较同一段音视频的清晰度、嘴型同步、帧率和丢帧数。

## 3. 启动实时示例

准备好以上口型和人脸权重，再按[实时会话指南](realtime_avatar_conversation.md)启动模型服务和 TTS。在项目根目录运行以下命令，将最后的模型名换成服务实际加载的名称。

```bash
mkdir -p artifacts
export DH_LIP_SR_MODEL="$PWD/models/FSRCNN_x2.pb"
export DH_LIVE_INPUT=1
./build/bin/realtime_avatar_conversation \
  http://127.0.0.1:8090/v1/chat/completions \
  http://127.0.0.1:18080/tts assets/face.jpg \
  artifacts/live.flv Qwen3-4B-Q4_K_M.gguf file
```

- `DH_LIVE_INPUT=1` 允许新输入打断旧回复。默认按顺序处理每一行，适合管道脚本。`/stop` 取消当前轮，`/reset` 取消并清空历史，`/avatar 路径` 更换头像，`/quit` 排空退出。已交给编码器或播放器的内容可能仍会播放。
- 使用其他支持流式 Chat Completions 的模型服务时，设置 `DH_CHAT_PROTOCOL=standard` 可去掉 llama.cpp 专用字段。需要鉴权时通过环境变量 `DH_CHAT_API_KEY` 传入密钥，请核对目标地址。示例把聊天内容和历史发给所选端点。
- `DH_SYSTEM_PROMPT` 可覆盖默认助手设定。示例最多生成 384 个 token，历史预算约 2400 个 token。历史以完整问答对保存，失败、取消和超预算的轮次不进入后续请求。预算按 Unicode 码点和粗略 token 数计算。
- 实时示例以 25 fps 编码。码率根据画面像素数调整，范围为 0.8 到 8 Mbps。实际网络吞吐量不足时，应在示例中调低 `publisher_config.video_bitrate`。

## 4. 将语音识别接入 SDK

终端示例使用文本输入。语音应用需实现 `IASRClient` 并提供 16 kHz 单声道 float PCM。以下片段中，`session`、`asr`、`vad` 和 `avatar` 由应用持有。

```cpp
digital_human::dialog::ConversationConfig cfg;
cfg.auto_submit_asr = true;
cfg.min_asr_confidence = 0.65;
cfg.enable_barge_in = true;
session.SetASRClient(&asr);
session.SetStreamingVAD(&vad);  // 可选，检测到说话时提前打断
if (!session.Start(cfg, avatar)) return;
// 每个输入块调用 session.PushUserAudio(samples, count, error)。
// 停止输入后调用 session.Stop(true)，再销毁 asr 和 vad。
```

`on_transcript` 在识别线程收到中间和最终结果，回调应尽快返回。开启自动提交后，只有达到置信度的非空最终文本进入生成队列。连续两个文本和有效时间段都相同的最终结果只提交一次。忙时最多保留最新的一条待处理语音。禁用打断时等当前轮结束，启用时取消未发送的内容，时间戳保持递增。每次重新启动会话需重新绑定 ASR 和 VAD。

## 5. 验收边界

`lip_quality_test` 将两个灰阶色块放在合成口部中心，放大 3 倍，测量两个 12×7 矩形的均值差，目标为 153。该指标检查旧嘴型混入造成的对比度损失，无法衡量真人唇音同步、牙齿自然度或对话质量。真实验收应固定头像、音频、权重和编码参数，分别录制闭嘴、开口、快速连读、停顿和打断片段。对比原始渲染帧及编码后的视频，分别排查模型输出、回贴和编码造成的损失。

测试对话协议可在另一终端运行 `python3 tools/mock_dialog_service.py`，然后执行以下命令。模拟服务返回固定文字，仅用于验证请求字段、流式响应及媒体传递。

```bash
./build/bin/llama_cpp_client_test http://127.0.0.1:18080/v1/chat/completions
./build/bin/llama_cpp_client_test http://127.0.0.1:18080/standard/chat/completions demo standard
ctest --test-dir build -R 'conversation_turn_test|conversation_session_lock_test|dialog_module_test' --repeat until-fail:40 --output-on-failure
```
