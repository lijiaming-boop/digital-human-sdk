# 本地中文语音对话和 MuseTalk GPU 调优

语音对话已合入 `master`。更新代码后按下文重新编译 SDK 和示例。原有文本输入保持默认行为，语音功能按需启用。

本分支还支持英文自由对话。准备好下文的 Qwen3 和 MuseTalk 后，运行 `python tools/voice/prepare.py --only asr --language en` 和 `python tools/voice/run.py --language en`。启动器选择英文 NeMo CTC、英文音色和每次问一个问题的口语考官提示词。自由对话按语音停顿切换轮次。练习两分钟连续陈述请使用[独立 Part 2 入口](ielts_part2.md)。

## 数据流和打断语义

```mermaid
flowchart TD
    M["麦克风或 WAV"] --> A["16 kHz 单声道 PCM"]
    A --> V["VAD"]
    A --> R["流式 Zipformer CTC"]
    V -->|开始说话| S["C++ 会话与历史"]
    R -->|最终文本| S
    R -->|中间文本| D["终端显示"]
    S --> L["llama.cpp / Qwen3-4B"]
    L -->|SSE 文本增量| T["分句与本地 TTS"]
    S -. 取消 .-> T
    T --> P["按时间戳提交 PCM"]
    P -->|音频| E["FFmpeg 编码"]
    P -->|音频窗口| F["MuseTalk 生成口型"]
    F --> B["原分辨率回贴"]
    B --> E
    E --> O["FFplay、推流或文件"]
```

- PortAudio 回调写入预分配的 16 个音频块。独立消费线程重采样并先运行 VAD，再送入 sherpa-onnx。支持输入端的 16、48、44.1 kHz 单声道，目标块长 20 ms。一个会话使用一个生产者，销毁或更换 ASR 前先停止采集。
- 每 30 ms 判断一次能量，连续三帧超过阈值触发语音打断。终止当前生成与合成请求，唤醒被阻塞的生产者，清掉未提交的旧音频、句子和任务。正在等待模型首字时，libcurl 每次最多轮询等待 20 ms。90 ms 是语音触发条件，听到停声还受设备、解码和播放器缓冲影响。
- ASR 中间文本只用于显示。检测到语句结束才向模型提问。贪心 CTC 未提供校准置信度，适配器给非空结果填入 1.0，起止时间按流中已接收的样本估算。端点静音默认 1000 ms，可调。取消期间只保留最新的一句待处理文本。
- Qwen3 通过常驻的 llama-server 推理，启用对话模板和 SSE，关闭思考输出。默认每轮最多 128 个生成 token，会话历史上限约 2400 个 token。仅完成的问答写入历史。语音合成按分句进行，首句合成完成后即可送入 SDK。示例内置的发音引擎音色偏机械。
- PCM 以最多 20 ms 的块提交，TTS 等待队列上限为 16 块。音视频共用媒体时间线，MuseTalk 每帧使用前 840 ms 和后 160 ms 的音频。等待用户说话期间不生成待机帧。已经提交给 SDK、编码器及播放器的数据无法撤回，打断不回退时间戳。图像推理和网络严重落后时仍有尾音。

## 依赖和模型

以下命令在仓库根目录执行，示例平台为 Linux x86-64。安装 [README](../../README.md) 中的 ncnn、OpenCV、FFmpeg 开发库、libcurl 和 PortAudio，再安装 FFmpeg 命令行和 eSpeak NG。保留 [MuseTalk 指南](musetalk_realtime.md) 中的 PyTorch 环境与权重，可复用第二阶段的模型目录。

```bash
sudo apt install -y ffmpeg espeak-ng portaudio19-dev libcurl4-openssl-dev
source .venv-musetalk/bin/activate
python -m pip install -r tools/musetalk/requirements.txt
python tools/musetalk/fetch_weights.py
python tools/voice/prepare.py
python tools/voice/prepare.py --offline
```

下载脚本锁定 [Qwen3-4B Q4_K_M](https://huggingface.co/Qwen/Qwen3-4B-GGUF) 和 [中文在线 CTC 模型](https://k2-fsa.github.io/sherpa/onnx/pretrained_models/online-ctc/zipformer-ctc-models.html)，校验 SHA-256。可用 `--only asr` 或 `--only qwen` 分别准备。损坏文件会报错，移走损坏文件后再下载。启动器只加载本地文件。

| 目录或命令 | 所需内容 |
| --- | --- |
| `models/face/` | 自行准备原 SDK 所需的 `scrfd_2.5g_kps-opt2.param`、`scrfd_2.5g_kps-opt2.bin` 和 `2d106det.onnx` |
| `models/asr/zipformer-zh/` | `model.int8.onnx`、`tokens.txt` 与两条测试录音 |
| `models/llm/` | `Qwen3-4B-Q4_K_M.gguf`，2,497,280,256 字节 |
| `models/musetalk/` | MuseTalk 1.5、SD VAE、Whisper tiny |
| `llama-server` | 将 [llama.cpp b7132](https://github.com/ggml-org/llama.cpp/releases/tag/b7132) 的可执行文件和配套动态库放入运行环境。也可用 `--llama-server /path/to/llama-server`。其他版本需支持 `--jinja`、`--reasoning-budget 0` 和 `--kv-unified` |
| `ffplay` | 需要 GUI 和音频输出。也可以通过 `--output` 改用流媒体服务或本地文件 |

使用 [sherpa-onnx v1.12.23](https://github.com/k2-fsa/sherpa-onnx/releases/tag/v1.12.23) 的共享 C SDK。编译时的头文件和运行时的库要匹配。Linux 示例把第三方包安装到用户目录。

```bash
mkdir -p "$HOME/.local/opt"
pkg=sherpa-onnx-v1.12.23-linux-x64-shared
curl -fL "https://github.com/k2-fsa/sherpa-onnx/releases/download/v1.12.23/$pkg.tar.bz2" -o "/tmp/$pkg.tar.bz2"
echo "db01ace06659c1adb6706c8bf26d2e51d2af20b87a560d1368458bfdbe3989a9  /tmp/$pkg.tar.bz2" | sha256sum -c -
tar -xjf "/tmp/$pkg.tar.bz2" -C "$HOME/.local/opt"
export SHERPA_ROOT="$HOME/.local/opt/$pkg"
export LD_LIBRARY_PATH="$SHERPA_ROOT/lib:${LD_LIBRARY_PATH:-}"
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DBUILD_EXAMPLES=ON \
  -DDIGITAL_HUMAN_REQUIRE_NCNN_VULKAN=OFF -DDIGITAL_HUMAN_ENABLE_HTTP=ON \
  -DDIGITAL_HUMAN_ENABLE_MEDIA=ON -DDIGITAL_HUMAN_ENABLE_AUDIO_IO=ON \
  -DDIGITAL_HUMAN_ENABLE_AUDIO_LOADER=ON -DDIGITAL_HUMAN_SHERPA_ROOT="$SHERPA_ROOT" \
  -DDIGITAL_HUMAN_ASR_TEST_DIR="$PWD/models/asr/zipformer-zh"
cmake --build build -j4
```

Windows 使用匹配架构的共享 C SDK，将 llama-server.exe 和 FFmpeg 所在目录加入 PATH。沿用项目的 CMake 和依赖配置，传入上述开关。多配置构建用 `--config Release`，启动时通过 `--sdk` 指向实际 exe。内置 Windows TTS 调用 System.Speech，默认发音人为 Microsoft Huihui Desktop，使用 `--voice` 指定已安装的声音。本文的全模型实测平台为 Linux。

Windows 下将同一套 SDK 的 `sherpa-onnx-c-api.dll` 和 `onnxruntime.dll` 放到示例和测试程序所在目录（单配置构建一般为 `build/bin`）。若出现 `The requested API version ... is not available`，请检查是否加载了系统自带的旧版 ONNX Runtime。仅设置 PATH 可能仍会选中系统 DLL。无需替换系统文件。可用下文的 `sherpa_stream_test` 先验证识别。

## 开始对话

```bash
python tools/voice/run.py --list-mics
python tools/voice/run.py
```

程序会启动本机 llama.cpp、TTS、MuseTalk 和 FFplay，等各服务就绪后启动 C++ 会话。默认 Qwen3 走 CPU，将 GPU 留给 MuseTalk。如有剩余显存，可加 `--gpu-layers 8` 并复测两者延迟。首次推理服务预热可能较慢。等待终端出现 `Microphone active` 再说话，第一段语音回复后才有画面。请戴耳机，当前没有声学回声消除，外放可能触发自我打断。

1. 说“我叫小林，请帮我介绍一下东北大学”，等数字人开始回答。
2. 在播报期间插话“停一下，请用一句话说”。检查旧回复停下，新文本出现后只回答最新的问题。
3. 要验证多轮记忆，先完整说完“我叫小林，请记住我的名字”，等播报结束后再问“我叫什么”。被打断的问答不计入历史。
4. 终端也接受文本输入。`/stop` 取消当前回复，`/reset` 取消并清空历史，`/avatar <图片路径>` 更新头像，`/quit` 停止采集并等待已提交媒体排空。如需立即中止回复，先输入 `/stop`。

| 需求 | 参数 |
| --- | --- |
| 指定麦克风和头像 | `--mic-device 0 --avatar assets/face.jpg --face-dir models/face` |
| 调整停顿 | `--endpoint-ms 700`，允许 100 到 2000。短值更快，长值减少中途分句 |
| 调整打断灵敏度 | `--vad-rms-permille 20` 对应 RMS 0.020，范围 1 到 999。提高可减少环境噪声误触发，过高会漏听轻声插话 |
| 使用已有服务 | `--chat-url http://127.0.0.1:8090/v1/chat/completions --tts-url http://127.0.0.1:18080/tts --musetalk-port 18765`，可按需单独指定。TTS 返回裸 PCM S16LE、16 kHz、单声道 |
| 更换输出 | `--output rtsp://127.0.0.1:8554/avatar`、RTMP 地址或未占用的 `.flv` 文件名。指定后不再启动本地播放器 |
| 只做 CPU 验证 | `--device cpu`，口型请求默认超时调至 30 秒，建议用短回复 |

也可以直接启动 C++ 示例，命令行参数沿用[第二阶段](musetalk_realtime.md)。环境变量 `DH_VOICE_INPUT` 可取 `text`、`mic` 或 `wav`，另有 `DH_ASR_DIR`、`DH_MIC_DEVICE`、`DH_ASR_ENDPOINT_MS`、`DH_VAD_RMS_PERMILLE`、`DH_FACE_MODEL_DIR` 和 `DH_SYSTEM_PROMPT`。示例会将语音识别文本打印到终端。只有选择外部对话、合成或推流端点时才需要将对应数据发往其他主机。

## 回归和调优

```bash
ctest --test-dir build -L unit --output-on-failure
ctest --test-dir build -R sherpa_stream_test -V
python tests/voice_loopback_test.py
python tests/musetalk_engine_test.py -v
python tools/voice/run.py --wav models/asr/zipformer-zh/test_wavs/0.wav \
  --wav models/asr/zipformer-zh/test_wavs/1.wav --output artifacts/voice.flv
ffprobe -v error -count_frames -show_entries stream=codec_name,avg_frame_rate,nb_read_frames artifacts/voice.flv
```

Linux 回环测试使用 ALSA 文件插件、临时 FIFO 和真实中文识别。模拟聊天、TTS 和口型后端以控制打断时机，检查三轮上下文、采集丢块数和音视频 PTS。最后的 WAV 命令则通过真实模型逐条播放并等待每轮回答结束，适合无麦克风环境。退出时的 `first_token_p50_ms` 和 `first_pcm_p50_ms` 分别从生成请求和合成请求开始计时，不能直接作为用户停顿到听见声音的总延迟。

```bash
python tools/musetalk/benchmark.py --device cuda --frames 100 --modes eager channels-last graph
python tools/voice/run.py --cuda-mode graph
```

- `eager` 使用常规布局，作为对照。CUDA 模式均使用 FP16。默认 `channels-last` 改变 U-Net 与 VAE 的卷积内存布局，复用锁页内存和设备上的 PCM 缓冲，把有效性标志与输出像素一次传回 CPU。
- `graph` 进一步在侧流预热并捕获固定形状的 Whisper 编码器、U-Net 和 VAE 解码。音频频谱变换和头像变化引起的 VAE 编码保留在捕获之外。每次回放前更新 Mel 和人脸潜变量。服务串行执行，每个进程只服务一个会话。捕获需要额外显存，失败时改用 `channels-last` 或 `eager`。
- 基准默认固定全黑裁剪图，可传 `--face <已裁剪头像>`。逐帧改变测试信号，每种模式单独预热一次。输出首个推理调用时间、稳态 P50/P95、吞吐量、峰值已分配显存以及相对第一个模式的像素绝对误差。时间包含拷贝，不包含加载权重、HTTP、检测、回贴和编码。
- 目标 25 FPS 的每帧总预算为 40 ms。先用同一头像和语音检查唇部、牙齿、接缝与同步，再看完整会话中推理失败、丢块和实际播放延迟。勿将媒体文件标注的 25 FPS 视为实际推理吞吐。

## 本次验证记录

Linux x86-64，CPU 环境，llama.cpp b7132、中文 Zipformer CTC INT8、eSpeak NG、PyTorch 2.6.0。模型文件均通过 SHA-256 校验。使用仓库头像，沿用第二阶段验证环境中适配输出名的 SCRFD 500M 和 2D106。生产用的 SCRFD 2.5G 未在本环境验证。ncnn 20240820 使用了第二阶段记录的 CPU 核心数探测修正。

| 范围 | 验证方式与结果 |
| --- | --- |
| 构建与回归 | 37 项单元测试与 1 项真实 ASR 集成测试通过。等待模型首字和音频队列阻塞时打断的两项测试分别重复 10 次通过。关闭 HTTP、音频设备与 sherpa-onnx 后，核心库和打断单测也通过 |
| 分句选择 | 两条测试语音各重复 5 次，录音之间补 1.5 秒静音。500、650、1000 ms 端点阈值分别产生 16、13、10 个最终分句。按这组样本选择 1000 ms，其他语速和录音环境应单独调试 |
| 三轮插话 | ALSA 虚拟麦克风和实际识别，模拟对话、合成与口型服务。三次请求包含 2、2、4 条消息。第一轮被打断，第二轮完成后进入第三轮上下文。丢块 0，两个媒体流 PTS 递增 |
| 真实模型两轮 WAV | 用“每段只回答两个汉字”的提示限制 CPU 测试长度。识别后得到“科研”和“金融”，正式 Qwen3、TTS、MuseTalk 和 C++ 编码全程启用。65 次口型请求，失败 0 次，平均 4347 ms。FFprobe 检出 65 帧 H.264 和 129 帧 AAC，完整解码无报错，视频结束后的约 130 ms 音频全部为零 |
| 全模型打断 | 使用 ALSA 虚拟麦克风送入两段录音，第一轮收到 TTS 后继续送入第二段。会话在 PLAYING 状态触发 1 次打断，第二轮正常完成，采集丢块 0。40 次 MuseTalk 请求全部成功，产出 40 帧视频和 84 帧音频。测试提示中给出了固定答案，模型两轮都输出了该答案，只用于检查播放与取消 |
| 对话记忆 | 默认提示词，真实 ASR、Qwen3 与 eSpeak NG，口型使用模拟后端。第一轮输入中文录音，接着输入三轮文字。检查了发送给 llama.cpp 的请求，消息数依次为 2、4、6、8，历史内容完整。第二轮能答出录音里的“全球金融动荡”，第四轮能回忆第三轮指定的“松果七号”。另一次测试要求精确复述上一段开头两个字，模型引用了当前段，指令遵循仍有误差 |
| 推理数值 | 固定合成人脸和真实语音的一帧 CPU 对照，正式 Whisper 的 5 组 FP16 特征与原实现逐值相同。U-Net 和 VAE 在 CPU FP32 下切换内存布局后，输出最大通道差为 1/255。附带的测试会检测图捕获范围内的 CPU 标量读取 |

环境未提供物理麦克风、扬声器或 NVIDIA GPU。CPU 路径可以检查数据流、回贴和编码，无法实时播放连续口型。CUDA 回放测试在此环境跳过，尚无 GPU 加速倍数、真实端到端打断延迟或唇音同步评分。
