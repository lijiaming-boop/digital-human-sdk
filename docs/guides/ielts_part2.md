# 雅思口语 Part 2 练习室

**练习一次完整的个人陈述。** 选一张题卡，点击「开始练习」并允许麦克风。建议使用桌面 Chrome 或 Edge，戴上耳机，保持页面在前台。也可以点击「仅听题计时」跳过麦克风授权。

| 阶段 | 练习室会做什么 | 你可以做什么 |
| --- | --- | --- |
| 读题 | 数字人用英语读出主题和时间要求，计时器等待播报结束 | 阅读题卡和三个提示点 |
| 准备 | 倒计时 60 秒，麦克风轨道处于禁用状态 | 记关键词或提前开始作答 |
| 作答 | 播完开始提示才录音。思考、停顿、重复都保留在同一次回答里，满 120 秒自动收尾 | 连续讲述，讲完可点「完成作答」 |
| 复盘 | 关闭麦克风，考官提出一道简短追问。本机同时转写刚才的陈述 | 回听、下载 WAV、对照英文转写、同题重练或删除本次记录 |

追问供口头延伸练习，当前只录制主体陈述。两张题卡和追问均为原创固定内容，可编辑 [cards.json](../../tools/voice/part2/cards.json) 后重启。转写可能听错，建议对照原声复盘。请参看[四维估分与高清考官指南](ielts_scoring.md)了解评分限制和 Colab A100 可选流程。

**需要保存录音时，请在刷新或关闭页面前点击「下载 WAV」。** 练习室只监听 `127.0.0.1`。浏览器在作答结束后将整段 16 kHz 单声道 PCM16 传给本机服务，C++ 程序从标准输入读取。服务不保存考生录音。笔记、录音和转写保存在当前页面内存中。识别失败仍可回放或点击「重新转写」。

## 在 Windows 上首次运行

在仓库根目录用 PowerShell 执行。需要 Python 3.9+、CMake 3.21+、Ninja、MinGW UCRT64 和 [SDK 依赖](../../README.md#依赖安装)。准备兼容同一工具链的 ncnn、OpenCV、FFmpeg 开发库，以及启用 libx264 和 AAC 的 FFmpeg 命令行。示例使用 Windows System.Speech 的 `Microsoft Zira Desktop`。可以用 `--voice` 指定本机其他英文音色。

### 1. 准备英文识别和编译环境

示例采用 Windows x64 Python 3.12 和 sherpa-onnx 1.13.8 的共享 C SDK。调整下方两个路径为实际安装位置。若已单独安装 C SDK，将 `$sherpa` 改为包含 `include` 和 `lib` 的目录。

```powershell
$python = (Get-Command python.exe).Source
& $python -m pip install sherpa-onnx==1.13.8
& $python -m pip install numpy onnxruntime
& $python tools/voice/prepare_scoring.py
$sherpa = & $python -c "import importlib.util, pathlib; print(pathlib.Path(importlib.util.find_spec('sherpa_onnx').origin).parent.as_posix())"
& $python tools/voice/prepare.py --only asr --language en
& $python tools/voice/prepare.py --only asr --language en --offline

$env:DIGITAL_HUMAN_MINGW_BIN = "C:/msys64/ucrt64/bin"
$env:DIGITAL_HUMAN_NCNN_DIR = "C:/deps/ncnn"
$env:Path = "$env:DIGITAL_HUMAN_NCNN_DIR/bin;$env:DIGITAL_HUMAN_MINGW_BIN;$env:Path"
$en = (Resolve-Path models/asr/nemo-en).Path
cmake --preset windows-vulkan -B build -DBUILD_EXAMPLES=ON -DBUILD_TESTING=ON `
  -DDIGITAL_HUMAN_ENABLE_AUDIO_LOADER=ON "-DPython3_EXECUTABLE=$python" `
  "-DDIGITAL_HUMAN_SHERPA_ROOT=$sherpa" "-DDIGITAL_HUMAN_EN_ASR_TEST_DIR=$en"
cmake --build build --target ielts_part2 --parallel 4
Copy-Item -LiteralPath "$sherpa/lib/sherpa-onnx-c-api.dll","$sherpa/lib/onnxruntime.dll" -Destination build/bin
```

CPU 版 ncnn 可改用 `windows-cpu-only` 预设。启动时保留上面的运行库路径。若加载模型时直接退出，先核对 `build/bin` 中两份 DLL 和头文件是否来自同一套 SDK。已有 C++ 客户端也应重新编译，配置结构体增加了字段。

英文模型为 sherpa-onnx NeMo Streaming FastConformer CTC 480 ms int8。下载脚本会校验压缩包、模型、词表和样例的 SHA-256。启动阶段只校验本地文件。只练语音可跳过第 2 步，直接运行 `& $python tools/voice/part2.py --audio-only --open`。

### 2. 准备数字人考官

请先核对上游模型的使用条件，尤其是 [Wav2Lip](https://github.com/Rudrabha/Wav2Lip) 和 [InsightFace](https://github.com/deepinsight/insightface) 对预训练权重的说明。本仓库不分发这些权重。准备脚本下载并校验 [SCRFD](https://github.com/nihui/ncnn-android-scrfd)、[2d106det](https://huggingface.co/KlingTeam/LivePortrait/tree/main/insightface/models/buffalo_l) 和 [Wav2Lip GAN ONNX](https://huggingface.co/bluefoxcreation/Wav2lip-Onnx)，再转换为 ncnn 格式。

```powershell
& $python -m pip install --no-deps pnnx==20261020
& $python tools/voice/prepare_examiner.py
& $python tools/voice/part2.py --prepare-only
```

- 转换脚本只调用 pnnx 包内的独立程序，无需加载 PyTorch。`prepare_examiner.py` 只创建新目录，默认输出到 `models/part2`，已有模型包可跳过。可通过 `--pnnx` 指定转换器。离线时用 `--source` 指定包含脚本中四个源文件的目录。
- 转换后的 Wav2Lip GAN 沿用 SDK 的 `Wav2Lip-SD-GAN-opt.*` 文件名。此入口启用 `SDKConfig::wav2lip_bbox_bgr`，按检测框裁剪并使用 BGR 通道。该选项默认关闭，与 MuseTalk 互斥。
- 默认形象为仓库的 `assets/face.jpg`，可用 `--avatar` 指定获授权的单人正脸照片。可用 `--face-dir` 和 `--lip-dir` 指定兼容的模型目录。
- 英文提示词先由本机 TTS 合成，SDK 生成口型，FFmpeg 将音视频封装为 MP4。首次生成需要等待，之后复用 `artifacts/part2/examiner` 中的考官片段。需要强制重建时可以指定新的 `--cache` 目录。渲染耗时不占用答题时间。

### 3. 开始练习

```powershell
& $python tools/voice/part2.py --open
```

默认使用空闲端口，按 Ctrl+C 结束服务。可指定 `--port 18795` 固定端口，或用 `--sdk` 指向其他构建目录里的 `ielts_part2.exe`。首次启动浏览器后允许麦克风访问即可。

## Linux 构建参考

按照[语音对话指南](voice_dialog_qwen3.md)设置 sherpa-onnx 共享 C SDK 的 `SHERPA_ROOT` 和 `LD_LIBRARY_PATH`，另需 eSpeak NG 和 FFmpeg。按上文准备英文模型和可选的考官模型。默认英文音色为 `en-gb`。

```bash
python3 tools/voice/prepare.py --only asr --language en
python3 -m pip install numpy onnxruntime
python3 tools/voice/prepare_scoring.py
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DBUILD_EXAMPLES=ON -DBUILD_TESTING=ON \
  -DDIGITAL_HUMAN_REQUIRE_NCNN_VULKAN=OFF -DDIGITAL_HUMAN_ENABLE_AUDIO_LOADER=ON \
  -DDIGITAL_HUMAN_SHERPA_ROOT="$SHERPA_ROOT" -DDIGITAL_HUMAN_EN_ASR_TEST_DIR="$PWD/models/asr/nemo-en"
cmake --build build --target ielts_part2 --parallel 4
python3 tools/voice/part2.py --open
```

## 验证

- `python tests/part2_test.py` 不依赖模型，检查题卡、整段回答的合并、大小与时间戳边界、回环服务和来源限制。
- `ctest --test-dir build -L ielts --output-on-failure` 在上面的配置下还会运行真实英文 ASR，检查三秒停顿、重复、最后几个词和静音。
- 可选浏览器测试需安装 Python Playwright 和支持 H.264/AAC 的 Chrome。先用 `--port 18795` 启动练习室，另开终端运行下方命令。测试用非静音英文 WAV 模拟麦克风，不使用物理麦克风。去掉 `--realtime` 可测提前开始和提前收尾。

```powershell
python -m pip install playwright
python tests/part2_browser_test.py http://127.0.0.1:18795/ models/asr/nemo-en/test_wavs/0.wav `
  --browser "C:/Program Files/Google/Chrome/Application/chrome.exe" --realtime
```

## 英文自由对话

如需根据上句回答动态提问，可在另行准备好 [Qwen3、llama.cpp 和 MuseTalk](voice_dialog_qwen3.md) 后运行 `python tools/voice/run.py --language en`。此入口通过 `DH_VOICE_LANGUAGE=en` 切换到英文识别、英文考官提示词和对应音色，保留自由对话的停顿分轮规则。省略语言选项仍使用中文。Part 2 练习室独立运行，无需启动这些服务。
