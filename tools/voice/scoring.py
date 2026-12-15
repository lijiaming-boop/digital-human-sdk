"""Transparent Part 2 practice estimates. No remote calls or score calibration claims."""
from collections import Counter
import math
import re

from listening import acoustics, compare, words

# A few high-precision spoken-English checks. ASR normally omits punctuation,
# so never infer run-on sentences, spelling, or capitalization errors from it.
CHECKS = [
    (r"\b(i|he|she|it) were (yesterday|last|there)\b", r"\1 was \2", "回听主语和过去式是否一致。"),
    (r"\b(we|they|you) was\b", r"\1 were", "复数主语或 you 后面用 were。"),
    (r"\b(i|we|you|they) has\b", r"\1 have", "核对主语和 have 的搭配。"),
    (r"\b(he|she|it) (have|go|do|like|want|need|make|take|help|feel|work|seem)\b",
     None, "一般现在时的第三人称单数需要相应的动词形式。"),
    (r"\b(did|didn't|did not) (went|saw|took|made|had|was|bought|got|came)\b",
     None, "did 已经表示过去，后面的动词用原形。"),
    (r"\b(more) (better|worse|easier|faster|cheaper)\b", r"\2", "比较级前不用再加 more。"),
    (r"\b(can|could|should|must|will|would) to (go|be|make|take|do|see|learn|use)\b",
     r"\1 \2", "情态动词后直接接动词原形。"),
    (r"\b(yesterday|last (?:weekend|night|month|week|year)) i go\b", r"\1 I went", "讲述已发生的经历时核对过去式。"),
    (r"\b(a|an) (advice|information|equipment)\b", r"a piece of \2", "这里的名词不可数，试用 a piece of。"),
    (r"\benjoy to (play|walk|read|cook|learn|listen)\b", r"enjoy \1ing", "enjoy 后接动名词。"),
]
VERBS = dict(have="has", go="goes", do="does", went="go", saw="see", took="take", made="make",
             had="have", was="be", bought="buy", got="get", came="come")
FUNCTION = set(("a an the of with to in on off at into for by from and or if is was am be been being are were "
                "this that my me i mine it he him his she her their they them our we us you your so than as then "
                "there here how what when why which who because but although had has have about can would could "
                "will should did do does don't i'm it's i've um uh er").split())
LINKS = {"时间": r"\b(when|after|before|then|eventually|at first|last \w+)\b",
         "因果": r"\b(because|since|so|as a result)\b", "对比": r"\b(but|although|whereas|however|instead)\b",
         "举例": r"\b(for example|for instance|such as|especially)\b"}
STRUCTURES = {"从句": r"\b(because|when|while|although|unless|if|whereas|which)\b",
              "过去式": r"\b(was|were|went|saw|took|made|got|did|had|felt|came|[a-z]{3,}ed)\b",
              "情态动词": r"\b(can|could|would|might|should|must)\b",
              "完成时": r"\b(have|has|had|i've|we've) (?:already |never )?(?:\w+ed|done|gone|seen|been|taken|made|found|got|learnt)\b",
              "进行时": r"\b(am|is|are|was|were|i'm) \w+ing\b"}
VAGUE = {"good": "说明好在哪里，例如 a good view → an uninterrupted view",
         "nice": "把感受换成能感知的细节，例如 a nice place → a quiet, tree-lined path",
         "very": "改用能表达程度的词，例如 very tired → exhausted",
         "thing": "给事物一个具体名称，例如 the thing I learned → the technique I practised",
         "things": "用具体动作替代笼统说法，例如 do things → prepare ingredients",
         "bad": "指出具体问题，例如 a bad experience → a frustrating delay"}


def estimate(value):
    # Limit extrapolation: a single Part 2 answer cannot demonstrate mastery
    # across all topics. Round positive estimates to the nearest half step.
    return max(1., min(8., math.floor(value * 2 + .5) / 2))


def criterion(label, value, evidence, advice, example=""):
    return dict(label=label, score=estimate(value) if value is not None else None,
                evidence=evidence, advice=advice, example=example)


def grammar(text, count):
    hits, seen = [], set()
    for pattern, replacement, note in CHECKS:
        for match in re.finditer(pattern, text):
            if text[:match.start()].endswith(("if ", "wish ", "does ", "did ", "can ", "could ")):
                continue
            phrase = match.group()
            if replacement:
                correction = match.expand(replacement)
            else:
                subject, verb = match.groups()
                correction = subject + " " + VERBS.get(verb, verb + "s")
            if phrase not in seen:
                seen.add(phrase)
                hits.append(dict(before=phrase, after=correction, note=note))
    structures = [label for label, pattern in STRUCTURES.items() if re.search(pattern, text)]
    value = 5 + .55 * min(4, len(structures)) - min(3, len(hits) * 50 / max(50, count))
    if hits:
        example = hits[0]["before"] + " → " + hits[0]["after"]
        advice = "先对照原声确认转写。" + hits[0]["note"]
    else:
        example = "Although I found it difficult at first, I kept practising because …"
        advice = "选一句简单陈述，补充一个让步或原因从句，再连起来说一遍。"
        if "从句" in structures:
            example = "I used to …, but since then I’ve …"
            advice = "把过去的情况和现在的变化连起来，留意过去式和完成时。"
    evidence = ("结构线索包括" + "、".join(structures) if structures else "未找到明确的复杂结构线索")
    return criterion("语法多样性与准确性", value, evidence + f"。规则命中 {len(hits)} 类待核对表达。", advice, example), hits[:4]


def vocabulary(tokens):
    content = [w for w in tokens if w not in FUNCTION]
    counts = Counter(content)
    repeated, freq = counts.most_common(1)[0] if counts else ("", 0)
    width = min(25, len(content))
    diversity = (sum(len(set(content[i:i+width])) for i in range(len(content)-width+1))
                 / max(1, width * (len(content)-width+1)))
    vague = [w for w in counts if w in VAGUE]
    value = 3 + 4.2 * diversity - min(1.5, sum(counts[w] for w in vague) * 9 / max(1, len(tokens)))
    if len(content) < 12:
        value = min(4.5, value)
    example = ""
    text = " ".join(tokens)
    if "weather was very nice" in text:
        advice = "把天气的具体感受说出来。用一个温度或风的细节，解释当时为什么舒服。"
        example = "the weather was very nice → there was a cool breeze off the lake"
    elif "very good" in text:
        advice = "回听 “very good” 那句话，说明具体好在哪里，让听者知道你评价的依据。"
        example = "very good at explaining → able to break a difficult step down"
    elif vague:
        key = max(vague, key=counts.get)
        advice = f"原话中 “{key}” 出现 {counts[key]} 次。{VAGUE[key]}。"
    elif freq >= 3:
        advice = f"找出一句包含 “{repeated}” 的话，保留必要的主题词，再用一个动作或场景补充含义。"
        example = "I go there often → I stop by on my way home."
    else:
        advice = "挑一个概括性表达，加上动作、地点或感官细节。"
        example = "I felt relaxed → I could hear the leaves rustling overhead."
    return criterion("词汇资源", value, f"识别到 {len(counts)} 个不同实词。"
                     + (f"“{repeated}” 出现 {freq} 次。" if repeated else ""), advice, example)


def analyse(pcm, transcript, listener=None):
    audio = acoustics(pcm)
    tokens = words(transcript["text"])
    text = " ".join(tokens)
    n = len(tokens)
    pauses = audio["pauses"]
    metrics = dict(audio, words=n, wpm=round(60*n/max(1, audio["span"])), agreement=None)
    report = dict(version=1, metrics=metrics, overall=None, criteria={}, flags=[], checks=[], grammar=[],
                  status="insufficient", focus=None)
    if audio["issue"] or n < 25 or audio["active"] < 8 or audio["span"] < 12:
        report["flags"].append(audio["issue"] or
            "语音或转写样本不足。请连续说至少 12 秒，包含 25 个英文词和 8 秒有效语音，再看四维估分。")
        return report
    if metrics["wpm"] > 320 or metrics["wpm"] < 25:
        report["flags"].append("转写词数与录音时长明显不符。请检查录音与转写后重试。")
        return report
    if listener:
        try:
            metrics["agreement"], report["checks"] = compare(tokens, listener(pcm))
        except Exception:
            # Never discard the main transcript, original WAV or other criteria.
            report["flags"].append("第二路听写不可用，保留其他分析。")
    agreement = metrics["agreement"]
    if agreement is not None and agreement < 35:
        report["flags"].append("两路听写差异过大。请核对麦克风、环境噪声和原文，本次暂不估分。")
        return report
    if n < 70 or audio["span"] < 40:
        report["flags"].append("样本偏短，建议补充一次具体经历后再比较。")
    duplicate = n - 7 - len(set(tuple(tokens[i:i+8]) for i in range(n-7)))
    if duplicate > n * .25:
        report["flags"].append("有较长内容重复。试着用一个新的具体例子推进回答。")

    connectors = [name for name, pattern in LINKS.items() if re.search(pattern, text)]
    filled = sum(t in {"um", "uh", "erm", "er", "umm"} for t in tokens)
    restarts = sum(a == b for a, b in zip(tokens, tokens[1:]))
    metrics.update(fillers=filled, restarts=restarts)
    lost = sum(p["duration"] for p in pauses) / audio["span"]
    pace = metrics["wpm"]
    rate = max(0, 85-pace, pace-190) / 45
    value = (6.3 + .4 * min(3, len(connectors)) - min(2.5, 6*lost)
             - min(1.5, (filled+restarts)*10/n) - min(rate, 1.5) - min(2, 3*duplicate/n))
    longest = max(pauses, key=lambda p: p["duration"], default=None)
    if longest:
        advice = f"回听最长的 {longest['duration']:.1f} 秒停顿。先写下下一句的关键词，再把停顿前后两句连起来。"
    elif filled + restarts:
        advice = "圈出一次填充词或重新起句的位置，先想好下一个动词，再把整个意群连说两遍。"
    elif pace > 190:
        advice = "把一段话分成两个意群，在转折处稍停，避免词尾挤在一起。"
    else:
        advice = "按背景、一次具体经历、感受的顺序复述，试着说明前后因果。"
    flow = criterion("流利度与连贯性", value, f"{pace} 词/分，作答中长停顿 {len(pauses)} 次，"
                     f"填充词 {filled} 次，连续重复 {restarts} 次。"
                     + ("衔接线索包括" + "、".join(connectors) + "。" if connectors else "可再补充句间联系。"),
                     advice, "At first …, but after …, I realised …")
    syntax, report["grammar"] = grammar(text, n)
    pitch = audio["pitch_st"]
    if agreement is None or pitch is None:
        pron = criterion("发音", None, "缺少独立听写或可靠的音高数据。", "先听原声，检查重读词和句末是否清晰。")
        report["flags"].append("发音证据不足，暂不生成综合分。请检查评分模型与录音。")
    else:
        # Agreement is an intelligibility proxy, not reference-based accuracy.
        score = 3 + .046 * agreement - (.65 if pitch < 2.5 else 0) - (.5 if audio["dynamics_db"] < 9 else 0)
        if report["checks"]:
            focus = report["checks"][0]["text"]
            practice = f"回听 “{focus}” 附近。先慢读并保留词尾，再放回原句自然连读，比较两次是否听得清。"
        elif pitch < 2.5 or audio["dynamics_db"] < 9:
            practice = "选一句话，重读信息量最大的两个词，轻读介词，再录一次对比节奏。"
        else:
            practice = "挑出最后一个意群，对照原声检查重音和词尾，保持自然语速再读一遍。"
        pron = criterion("发音", score, f"两路听写一致度 {agreement}%，音高跨度 {pitch} 半音，"
                         f"强弱差 {audio['dynamics_db']} dB。", practice)
    criteria = dict(fluency=flow, lexical=vocabulary(tokens), grammar=syntax, pronunciation=pron)
    report["criteria"] = criteria
    scored = [k for k in criteria if criteria[k]["score"] is not None]
    report["focus"] = min(scored, key=lambda k: criteria[k]["score"])
    report["status"] = "partial"
    if len(scored) == 4:
        report["overall"] = estimate(sum(c["score"] for c in criteria.values()) / 4)
        report["status"] = "estimated"
    return report
