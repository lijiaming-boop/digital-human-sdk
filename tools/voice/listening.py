"""Local acoustic measurements. Neither pauses nor ASR disagreements label a pronunciation error."""
import json
import math
import re

import numpy as np

RATE = 16000


def words(text):
    return re.findall("[a-z]+(?:'[a-z]+)?", text.lower().replace("’", "'"))


def pitch_range(signal, active):
    """Estimate relative F0 variation in semitones, independent of vocal register."""
    starts = np.flatnonzero(active)[::3] * 320
    starts = starts[starts + 800 <= signal.size]
    if len(starts) < 10:
        return None
    frames = signal[starts[:, None] + np.arange(800)]
    frames -= frames.mean(axis=1, keepdims=True)
    frames *= np.hanning(800)
    corr = np.fft.irfft(abs(np.fft.rfft(frames, 1600)) ** 2, 1600)
    lag = corr[:, 40:229].argmax(1) + 40
    voiced = corr[np.arange(len(lag)), lag] > .45 * corr[:, 0]
    if voiced.sum() < 10:
        return None
    lo, hi = np.percentile(RATE / lag[voiced], [10, 90])
    return round(float(12 * math.log2(hi / lo)), 1)


def acoustics(pcm):
    samples = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768
    n = len(samples) // 320
    result = dict(seconds=round(len(samples) / RATE, 2), active=0., span=0., pauses=[],
                  pitch_st=None, dynamics_db=0., clipped_pct=0., issue=None)
    if n < 2:
        return dict(result, issue="录音太短，请检查麦克风并重新作答。")
    frames = samples[:n * 320].reshape(n, 320)
    levels = 20 * np.log10(frames.std(axis=1) + 1e-7)
    floor, loud = np.percentile(levels, [10, 95])
    result["clipped_pct"] = round(100 * float(np.mean(np.abs(samples) >= .999)), 2)
    if loud < -54:
        return dict(result, issue="录音过轻或基本无声。检查输入设备，靠近麦克风再试。")
    if result["clipped_pct"] > 2:
        result["issue"] = "录音削波明显。调低麦克风增益后重录，避免失真影响评分。"
    elif loud - floor < 6:
        result["issue"] = "录音强弱几乎不变，无法可靠分离人声与底噪。请在安静处重试。"
    active = levels > max(-58, min(loud - 10, max(loud - 28, floor + 9)))
    positions = np.flatnonzero(active)
    if not len(positions):
        return dict(result, issue="没有检测到有效语音。")
    result["active"] = round(float(len(positions) * .02), 2)
    result["span"] = round(float((positions[-1] - positions[0] + 1) * .02), 2)
    # Only internal gaps: ignore time before the first and after the last word.
    for i in np.flatnonzero(np.diff(positions) > 50):
        first = int(positions[i] + 1) * 20
        last = int(positions[i + 1]) * 20
        result["pauses"].append({"start_ms": first, "end_ms": last, "duration": (last - first) / 1000})
    result["pitch_st"] = pitch_range(samples, active)
    result["dynamics_db"] = round(float(np.diff(np.percentile(levels[active], [10, 90]))[0]), 1)
    return result


class SecondListener:
    """A second, independent CTC decode for words to check by ear. CPU only."""
    def __init__(self, folder):
        import onnxruntime as ort
        from prepare_scoring import prepare
        prepare(folder, True)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 3
        self.session = ort.InferenceSession(str(folder / "model_quantized.onnx"), opts,
                                            providers=["CPUExecutionProvider"])
        vocab = json.loads((folder / "vocab.json").read_text())
        self.chars = {v: k.lower() for k, v in vocab.items() if len(k) == 1}

    def __call__(self, pcm):
        signal = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768
        # Keep central predictions only. One second on either side gives context
        # without quadratic attention over a full two-minute answer.
        stride = 10 * RATE
        previous, tokens = -1, []
        for offset in range(0, len(signal), stride):
            begin = max(offset - RATE, 0)
            window = signal[begin:offset + stride + RATE]
            window = (window - window.mean()) / np.sqrt(window.var() + np.float32(1e-7))
            logits, = self.session.run(None, {"input_values": window[None]})
            for i, code in enumerate(logits[0].argmax(axis=1)):
                index = begin + i * 320
                if not offset <= index < offset + stride:
                    continue
                if code != previous and code in self.chars:
                    tokens.append((self.chars[code], index // 16))
                previous = code
        heard, current = [], ""
        for char, ms in tokens + [("|", len(pcm) // 32)]:
            if char == "|":
                if current:
                    heard.append((current, start))
                current = ""
            else:
                if not current:
                    start = ms
                current += char
        return heard


def compare(words_a, heard):
    if len(heard) < 5:
        return None, []
    b = [w for w, _ in heard]
    # Minimum edit alignment is monotone even when the same sentence occurs
    # more than once. Prefer matching adjacent split/merged words over gaps.
    n, m = len(words_a), len(b)
    if not n or max(n, m) > 900:
        return None, []
    costs = [list(range(m + 1))]
    for i, word in enumerate(words_a, 1):
        row = [i]
        for j, other in enumerate(b, 1):
            value = min(costs[i-1][j-1] + (word != other), costs[i-1][j]+1, row[j-1]+1)
            if i > 1 and words_a[i-2] + word == other:
                value = min(value, costs[i-2][j-1])
            if j > 1 and b[j-2] + other == word:
                value = min(value, costs[i-1][j-2])
            row.append(value)
        costs.append(row)
    i, j = n, m
    checks = []
    while i and j:
        value = costs[i][j]
        a_word, b_word = words_a[i-1], b[j-1]
        if i > 1 and words_a[i-2]+a_word == b_word and value == costs[i-2][j-1]:
            i, j = i-2, j-1
        elif j > 1 and b[j-2]+b_word == a_word and value == costs[i-1][j-2]:
            i, j = i-1, j-2
        elif value == costs[i-1][j-1] + (a_word != b_word):
            if a_word != b_word and len(a_word) >= 4 and len(b_word) >= 3:
                checks.append(dict(start_ms=heard[j-1][1], text=a_word, heard=b_word))
            i, j = i-1, j-1
        elif value == costs[i-1][j]+1:
            i -= 1
        else:
            j -= 1
    unique = {}
    for item in reversed(checks):
        unique.setdefault(item["text"], item)
    return round(100 * (1 - costs[n][m] / max(n, m))), list(unique.values())[:3]
