# MuseTalk 1.5 接入与验收

## 选型

SDK 要在多轮对话中连续接收 TTS 片段，再按时间戳逐帧生成口型。25 fps 对应每帧 40 ms 的持续处理预算。模型分辨率仅是影响清晰度的因素之一。

| 对比项 | [MuseTalk 1.5](https://github.com/TMElyralab/MuseTalk) | [LatentSync 1.6](https://github.com/bytedance/LatentSync) |
| --- | --- | --- |
| 人脸工作分辨率 | 256 × 256 | 512 × 512 |
| 推理过程 | 单次 U-Net 在潜空间补全，Whisper 提供音频条件 | 基于视频片段进行扩散去噪，官方建议 20–50 步 |
| 与 SDK 的匹配度 | 单帧请求可直接使用现有推理线程、PTS 和回贴模块，重复头像可缓存 | 要管理视频片段上下文、迭代和取消，增加首帧等待 |
| 使用建议 | 本次选作低延迟对话的可选后端 | 优先用于可等待的离线精修评估 |

未在相同硬件和素材上实测两者的画质或速度。上游的帧率包含特定硬件、预计算和批处理条件，不能视为本 SDK 的端到端成绩。

## 运行边界

C++ 保留音视频调度、SCRFD 检测、2D106 关键点、口周遮罩、原尺寸回贴、编码及推流。推理线程通过 libcurl 对 `127.0.0.1` 上常驻的 Python 进程发送二进制请求。这样可直接加载官方权重，无需在 C++ 进程链接 PyTorch。服务单进程串行处理，建议一个实时会话独占一个服务。服务只绑定本机且不提供鉴权，避免把端口转发到外网。

- 时间戳使用毫秒。单声道 16 kHz PCM 在 C++ 端保留最近 60 秒。以视频 PTS 为中心，取前 840 ms、后 160 ms。开头、缺口与音频 EOS 后补零，已被覆盖的窗口计入匹配缺失。正常对话的 160 ms 预读和 200 ms 句尾静音可以沿用。
- MuseTalk 跳过 Wav2Lip 的 Mel 队列。按关键点边界裁出人脸，保留下颌余量，缩放至 256 × 256。调用 `POST /v1/frame`，请求体为行优先 BGR8 的 196608 字节和 S16LE 的 32000 字节，响应体为 196608 字节 BGR8。两端使用 `application/octet-stream`。
- 服务在本机执行 Whisper-tiny 编码，从 5 层状态各取 10 个音频位置，拼成 50 × 384 的条件序列。VAE 编码下半脸遮挡图和参考图，U-Net 在时间步 0 进行一次前向计算，再由 VAE 解码。仅对逐字节相同的上一张裁剪人脸复用潜变量。
- 与[上游音频处理](https://github.com/TMElyralab/MuseTalk/blob/main/musetalk/utils/audio_processor.py)的 30 秒分段存在差异。这里按 1 秒滚动窗口截取 Whisper 的位置表，保留当前视频帧前后各两帧的音频条件。为减少静态头像抖动，VAE 使用后验分布的众数。裁剪与融合沿用 SDK 的关键点与口周遮罩，结果可能与上游脚本不同。
- 服务校验权重并完成全模型预热后才开放 `POST /v1/ready`。启动时服务不可用或协议不一致，SDK 初始化返回 `MODEL_LOAD_FAILED`。运行中超时、出错或响应格式异常，保留该帧的原图和时间戳，计入 `frames_skipped`，下一帧继续请求。停止会唤醒等待音频的线程。取消 HTTP 请求不会中断已经提交到 GPU 的计算。

## 启动

从仓库根目录操作。按 [README](../../README.md) 安装 C++ 依赖，保留 libcurl、FFmpeg 和 ncnn。将已有的 `scrfd_2.5g_kps-opt2.param`、`scrfd_2.5g_kps-opt2.bin` 和 `2d106det.onnx` 放到 `models/face/`。这些检测模型需要单独准备。

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DDIGITAL_HUMAN_REQUIRE_NCNN_VULKAN=OFF -DDIGITAL_HUMAN_ENABLE_HTTP=ON
cmake --build build -j4
ctest --test-dir build -L unit --output-on-failure
```

在具备 NVIDIA GPU 的 Linux 主机上准备独立 Python 环境，建议 Python 3.11 或 3.12。下面以 PyTorch 2.6.0 的 CUDA 12.4 版本为例，需根据本机驱动选择相应的安装包。只做 CPU 联调可将 `cu124` 换为 `cpu`，并将服务参数改为 `--device cpu`。CPU 不适合实时对话。

```bash
python3 -m venv .venv-musetalk
source .venv-musetalk/bin/activate
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r tools/musetalk/requirements.txt
python tests/musetalk_engine_test.py
python tools/musetalk/fetch_weights.py
python tools/musetalk/fetch_weights.py --offline
python tools/musetalk/server.py --port 18765 --device cuda
```

下载脚本锁定模型版本和 SHA-256，默认保存到 `models/musetalk/`，共约 3.9 GB。下载和服务脚本都接受 `--models <目录>`。推理服务仅加载本地文件。校验失败时先确认文件路径和来源，单独移走损坏的文件后重新下载。部署前分别核对 [MuseTalk](https://huggingface.co/TMElyralab/MuseTalk)、[SD VAE](https://huggingface.co/stabilityai/sd-vae-ft-mse)、[Whisper](https://huggingface.co/openai/whisper-tiny) 和人脸模型的使用条件。

## 验证模型和回贴

等待服务打印 `MuseTalk ready`，另开终端执行以下命令。无须连接对话、TTS 或麦克风。

```bash
./build/bin/musetalk_smoke models/face assets/face.jpg 18765
```

检查 8 帧的时间戳、尺寸、EOS、失败计数和输出变化。输入是静音接纯音，按最快速度提交，允许单帧等待 30 秒。首帧耗时不包含真实音频采集所需的 160 ms。吞吐量和平均推理耗时仅供诊断。单元测试中使用本机测试服务，Python 结构测试使用小型随机权重，均无法评定唇音同步质量。

使用自己的短语音检查生成细节。输出目录必须是新目录，每帧为无损 PNG，长音频会占用大量空间。以下命令使用 FFmpeg 合成带音频的预览。

```bash
./build/bin/musetalk_smoke models/face assets/face.jpg 18765 speech.wav artifacts/muse-frames
ffmpeg -framerate 25 -i artifacts/muse-frames/%d.png -i speech.wav \
  -vf 'pad=ceil(iw/2)*2:ceil(ih/2)*2' -c:v libx264 -crf 16 -pix_fmt yuv420p \
  -c:a aac -movflags +faststart artifacts/muse-preview.mp4
```

固定头像、语音和编码参数，分别检查唇闭合音、元音、连读、停顿和打断。先看原始帧中的牙齿、唇边、口周接缝与背景，再与编码结果比较。实机连续测试还要记录音视频偏移、首帧延迟、请求失败数、队列增长及稳定吞吐。单路串行推理平均耗时持续超过 40 ms 时无法稳定达到 25 fps。提高超时只会允许请求等待更久。

## 接入对话

```cpp
digital_human::SDKConfig cfg;
cfg.face_model_dir = "models/face";
cfg.musetalk_port = 18765;
cfg.musetalk_timeout_ms = 1500;
cfg.infer_queue_size = 3;
digital_human::DigitalHumanSDK sdk;
if (sdk.Init(cfg) != digital_human::SDKError::OK ||
    sdk.Start() != digital_human::SDKError::OK) {
    throw std::runtime_error(sdk.GetLastError());
}
```

继续调用 `PushAudio`、`PushVideo` 和 `GetOutputFrame`，结束时分别标记音视频 EOS，读完再停止。音频应按时间顺序分块提交，单包不得超过 60 秒。设为 25 fps、16 kHz 单声道，MuseTalk 自动使用 256 像素工作尺寸。保持 `lipsync_model_dir` 为空、`enable_gpu=false` 及 `inference_threads=0`，GPU 由 Python 服务选择。公共配置结构新增了字段，请重新编译客户端。

使用实时示例时，将地址和模型名替换为实际配置。本地协议检查也可在独立终端运行 `python3 tools/mock_dialog_service.py`，该服务只返回固定文字和测试音。

```bash
mkdir -p artifacts
unset DH_FACE_SIZE DH_LIPSYNC_DIR DH_LIP_SR_MODEL
export DH_MUSETALK_PORT=18765 DH_LIVE_INPUT=1
./build/bin/realtime_avatar_conversation \
  http://127.0.0.1:18080/v1/chat/completions http://127.0.0.1:18080/tts \
  assets/face.jpg artifacts/live.flv demo file
```

可用 `DH_MUSETALK_TIMEOUT_MS` 修改默认 1500 ms 请求超时。CPU 联调时可暂设为 30000。退出时示例打印请求数、失败数和平均耗时，如果全部失败则返回非零状态。切回 ncnn 时清除 `DH_MUSETALK_PORT` 和 `DH_MUSETALK_TIMEOUT_MS`，重新启动并按[第一阶段指南](lip_quality_and_dialog.md)指定 Wav2Lip 模型。未使用 MuseTalk 的程序可继续关闭 HTTP 构建。

## CPU 联调记录

使用提交 `e5b566f`，Linux x86-64，PyTorch 2.6.0 CPU、FP32、5 个推理线程。所有模型文件通过下载清单校验。测试使用仓库的 `assets/face.jpg`，原图分辨率为 1920 × 1384，未启用超分。测试环境没有配套的 SCRFD 2.5G 文件，检测阶段使用适配输出名的 SCRFD 500M 和 2D106。容器未暴露 CPU 拓扑，测试用 ncnn 20240820 在探测到 0 个物理核心时使用逻辑核心数，依赖改动未纳入 SDK。

| 测试 | 结果 | 验证范围 |
| --- | --- | --- |
| CTest 单元测试 | 35 项全部通过 | 含 PCM 窗口、超时、失败透传与恢复。关闭 HTTP 后也能编译核心库并通过 PCM 测试 |
| 8 帧静音与纯音 | 8/8，失败 0 次，首帧 6258 ms，平均请求 4000 ms，吞吐 0.249 fps | 已预热服务，首帧包含人脸检测与 VAE 编码。相对第一帧的最大通道差为 181/255 |
| 1.115 秒合成语音 | 28/28，失败 0 次，平均请求 3631 ms | PTS 从 0 到 1080 ms，间隔 40 ms。28 帧内容各异，所有随时间变化的像素集中在口周，约占全图 1.03% |
| 对话示例 | 7 次请求成功，失败 0 次 | 使用正式 MuseTalk 服务和模拟聊天、TTS 服务。FFprobe 解码得到 H.264 视频 7 帧、AAC 音频 20 帧 |

合成语音使用带 flite 的 FFmpeg 生成，可用下列命令复测。这里把 CPU 请求超时放宽到 30 秒。同一服务先跑 8 帧测试，再跑语音测试，第二轮可复用相同头像的 VAE 缓存。

```bash
ffmpeg -f lavfi -i 'flite=text=pa ba ma:voice=slt' -ar 16000 -ac 1 speech.wav
```

播放文件为 25 fps，实际 CPU 吞吐远低于实时要求。像素变化范围用于检查回贴位置，不能量化口型准确度或清晰度提升。尚未验证目标 GPU 的持续实时性能、默认 SCRFD 2.5G 权重或同素材 Wav2Lip 画质对比。
