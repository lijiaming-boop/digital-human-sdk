# Part 2 四维估分与高清考官

## 先完成一次练习

首次安装请按 [Part 2 指南](ielts_part2.md) 准备英文识别、TTS 并编译 `ielts_part2`。从旧分支更新时重新编译示例以保留本地考官画面的原始尺寸。以下命令在仓库根目录执行，已配置本机动态库路径。

```bash
python -m pip install numpy onnxruntime
python tools/voice/prepare_scoring.py
python tools/voice/prepare_scoring.py --offline
python tools/voice/part2.py --open
```

评分默认随练习启用，使用 16 kHz 的单声道录音。主路 NeMo 负责英文转写，第二路 [Wav2Vec2 Base 960h ONNX](https://huggingface.co/Xenova/wav2vec2-base-960h) 独立听写。准备脚本仅下载固定版本的词表和量化模型，检查 SHA-256。练习期间使用本机 CPU。没有第二个模型时仍能回听和查看其他三项反馈，发音和综合分会留空。

1. 允许麦克风，在开始提示结束后连续作答。结束时即可回听，后台完成转写和分析。
2. 先看最上方的重练建议，再点「定位回听」。每个按钮从目标点前约 1.3 秒播放，让你听见上下文。斜杠两侧分别是两套识别器听到的内容。
3. 对照转写检查建议。比如听到自己说了 *we was*，可以改成 *we were* 再录一遍。如果原声正确，请忽略该条识别误差。
4. 同题重练后查看各项相对于上一次完整估分的变化。同一话题下的练习保留在当前页面。点击「下载复盘 JSON」可保存题目、转写、分段、指标、估分、建议和回听时间点。音频通过「下载 WAV」单独保存。关闭或刷新前请下载需要保留的内容。

## 怎样读懂分数

[IELTS 口语评分说明](https://ielts.org/take-a-test/your-results/ielts-scoring-in-detail)中四项权重相同。[官方口语评分描述](https://ielts.org/cdn/ielts-guides/ielts-speaking-band-descriptors.pdf)覆盖整场考试，由考官综合判断。本项目只分析一次 Part 2 录音，采用可检查的启发式规则，尚无考官标注数据校准。**不要将练习估分用作考试成绩预测。**

| 维度 | 观察依据 | 复盘时要核对的地方 |
| --- | --- | --- |
| 流利度与连贯性 | 首末有效语音之间的词速、内部至少 1 秒的低能量区间、填充词、重复起句、重复片段及连接表达 | 思考、换气和环境声都能影响停顿检测。检查背景、事件、感受能否连贯展开 |
| 词汇资源 | 去除常见功能词后，在最长 25 个实词的滑动窗口内观察多样性，找高频或笼统词和改写机会 | 换词要符合语境，必要的主题词可以重复。示例只作示范，不代表你实际经历过 |
| 语法多样性与准确性 | 从句、时态和情态动词等结构线索，以及主谓一致、比较级、情态动词、动名词等常见模式 | 自动转写通常没有标点，规则不覆盖所有错误。未命中不表示全对 |
| 发音 | 两套英文听写的词序列一致度、有效语音中的相对音高跨度和强弱差 | 一致度是可懂度的间接线索。设备、噪声和两套模型自身偏差都会影响结果。不能据此判定某个音素发错，也不按口音来源打分 |

- [声学与听写对齐](../../tools/voice/listening.py) 用 20 ms 窗口估算能量，用自相关测相对音高。两路听写通过最小编辑代价对齐，忽略部分分词边界差异。一致度为 1 减去编辑代价除以较长序列词数，再转为百分比。它不是真实词准确率。定位时间是近似值。
- [评分规则](../../tools/voice/scoring.py)采用内部练习刻度，单项取 1 至 8 的半分值。四项都可用时对单项求等权平均，再就近取半分。单题覆盖有限，规则主动限制上界。优先复盘分值偏低的项目，并结合原声判断。
- 有效语音少于 8 秒、首末有效语音跨度不足 12 秒、转写少于 25 词、明显削波或两路差异过大等情况会暂缓估分。有效语音由能量估计，不能精确分辨人声。音高或第二路识别缺失时只展示可支持的项目。任何评分失败都保留原录音和已完成的转写。
- 这些阈值都是本项目的工程选择。建议固定麦克风和环境，同题重练时只改变一个习惯，比如减少一次长停顿。

## 在 Colab A100 上替换考官口型

Part 2 的读题、开始提示和追问已知，可以在练习前渲染。高清路径使用 [LatentSync 1.6](https://huggingface.co/ByteDance/LatentSync-1.6) 和[上游 512 配置](https://github.com/bytedance/LatentSync/blob/a229c3948406bc2cf6eaf4873e662e70c6a04746/configs/unet/stage2_512.yaml)，以 512 × 512 的人脸区域推理，合回原尺寸，25 fps 输出。实际清晰度与原图细节、嘴部角度和同步情况有关。**Colab 只处理考官素材，考生的录音、笔记和转写不需要上传。**

### 1. 在本机导出

```bash
python tools/voice/part2.py --export-hd IELTS-examiner-input.zip
```

导出阶段只需要本机 TTS 和题卡。输入 ZIP 包含原始头像、合成 WAV 和任务清单。可指定 `--voice` 和 `--avatar`。请使用有权处理的单人正脸照片，宽度至少 960 像素，上传前自行确认照片中没有敏感信息。参看 [LatentSync](https://github.com/bytedance/LatentSync)、[InsightFace](https://github.com/deepinsight/insightface) 和 [SD VAE](https://huggingface.co/stabilityai/sd-vae-ft-mse) 的使用说明。

### 2. 在 A100 上生成

[在 Colab 打开笔记本](https://colab.research.google.com/github/lijiaming-boop/digital-human-sdk/blob/feat/ielts-scoring/tools/voice/IELTS_LatentSync_A100.ipynb)，或[下载笔记本](../../tools/voice/IELTS_LatentSync_A100.ipynb)后在 Colab 上传。选择 A100，按单元顺序执行并上传上面的 ZIP。不需要挂载 Drive。GPU 选择和可用性受账号及资源限制，运行会消耗额度，详见 [Colab FAQ](https://research.google.com/colaboratory/faq.html)。

- 默认 `sample_only=True` 只渲染开始提示。先核对闭口辅音、牙齿边缘、口周接缝和音画偏移。确认效果和额度后，取消勾选再执行生成单元，下载全套 `IELTS-examiner-HD.zip`。保存文件后及时断开并删除运行时。
- 首次运行准备独立 Python 3.11 环境，并校验 U-Net、Whisper、VAE 和人脸检测权重。权重、依赖和临时视频占用较大，建议保留足够磁盘空间。脚本会在下载前检查是否为 A100。
- [独立渲染脚本](../../tools/voice/latentsync_a100.py)也可在干净的 A100 Linux 实例中使用。需要 Git、curl、FFmpeg、FFprobe、可编译 C++ 扩展的环境。模型所用仓库目录为脚本独占，不要将已有项目目录用作 `--root`。

```bash
python tools/voice/latentsync_a100.py IELTS-examiner-input.zip IELTS-examiner-sample.zip --sample
```

### 3. 在本机加载

```bash
python tools/voice/part2.py --hd-pack IELTS-examiner-HD.zip --open
```

导入需要 FFprobe，并使用与导出时相同的头像、题卡和 TTS 音色。脚本比对版本、原图和音频摘要、题目文本、长度、视频摘要与编码参数。摘要用于发现错包或损坏，只导入自己生成的包。题卡、声音或头像改动后请重新导出并生成。全套包可跳过本地 Wav2Lip 权重。样片包仅覆盖开始提示，缺少的其他片段仍由本机原模型生成。高清片段播放时标记为 **Examiner · HD**。

未指定包时沿用本地 Wav2Lip。该路径保留原图尺寸并以较高码率编码，原模型的人脸推理区域仍为 96 × 96。Colab 不参与实时转写或计时。

## 测试

```bash
python tests/ielts_review_test.py
python tests/hd_examiner_test.py
python tests/ielts_review_test.py build/bin/ielts_part2 models/asr/nemo-en models/scoring
```

Windows 可执行文件带 `.exe`。在 [Part 2 构建参数](ielts_part2.md)基础上设置 `DIGITAL_HUMAN_SCORING_TEST_DIR` 为 `models/scoring` 的绝对路径，并将 `Python3_EXECUTABLE` 指向安装依赖的解释器。执行 `ctest --test-dir build -L ielts --output-on-failure`。浏览器测试可增加 `--realtime --scoring --report review.png`，使用带停顿的非静音英文录音。高清交换测试使用本机生成的测试片段，验证导入与拦截逻辑，A100 的真实口型效果需要在生成后另行检查。
