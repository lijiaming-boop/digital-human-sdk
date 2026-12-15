'use strict'

const el = id => document.getElementById(id)
const speaker = el('speaker')
const clips = new Map()
const pad = n => String(n).padStart(2, '0')
const format = seconds => pad(Math.floor(seconds / 60)) + ':' + pad(seconds % 60)
let config, card, phase = 'loading', session = null, timer

function show(seconds, total) {
    el('timer').textContent = format(Math.ceil(seconds))
    el('fill').style.width = (100 * seconds / total) + '%'
}

function state(name, title, hint, primary, secondary = '') {
    phase = name
    el('portrait').hidden = !config.portrait || phase === 'examiner'
    el('phase').textContent = title
    el('phase').classList.toggle('live', phase === 'answer' && !!session.stream)
    el('hint').textContent = hint
    el('primary').textContent = primary || '请稍候'
    el('primary').disabled = !primary
    el('secondary').hidden = !secondary
    el('secondary').textContent = secondary
    el('topic').disabled = name !== 'idle'
    el('notes').readOnly = name === 'answer'
    el('review').hidden = name !== 'idle' || !card.takes.length
}

function idle() {
    const last = card.takes.at(-1)
    show(last ? last.seconds : config.prep, last ? config.talk : config.prep)
    state('idle', last ? '上次作答时长' : '准备就绪',
        last ? '下方可回听、查看转写和追问。重答会保留上次记录。'
             : '考官读题后开始准备。请允许使用麦克风，或选择仅计时练习。',
        last ? '同题重练' : '开始练习', '仅听题计时')
    renderReview()
}

function selectCard() {
    card = config.cards[el('topic').selectedIndex]
    el('index').textContent = pad(config.cards.indexOf(card) + 1) + ' / ' + pad(config.cards.length)
    for (const key of ['prompt', 'explain']) el(key).textContent = card[key]
    el('points').replaceChildren(...card.points.map(text => {
        const li = document.createElement('li')
        li.textContent = text
        return li
    }))
    el('notes').value = card.notes
    el('next').textContent = card.followup
    el('advice').textContent = card.practice
    el('alert').textContent = ''
    speaker.src = clips.get(card.id + '-intro')
    el('badge').textContent = config.hd.includes(card.id + '-intro') ? 'Examiner · HD' : 'Examiner'
    idle()
}

function release(s) {
    if (s.stream) {
        for (const track of s.stream.getTracks()) {
            track.onended = null
            track.stop()
        }
    }
    s.node?.disconnect()
    if (s.ctx && s.ctx.state !== 'closed') s.ctx.close().catch(() => {})
}

function cancel(message = '') {
    const current = session
    session = null
    clearInterval(timer)
    speaker.onended = speaker.onerror = null
    speaker.pause()
    if (current) release(current)
    idle()
    el('alert').textContent = message
}

// The countdown starts at playback completion, not at TTS submission or SDK EOS.
function play(key, label, hint, after) {
    const s = session
    const closing = key.endsWith('-end')
    const other = closing ? '查看复盘' : '取消练习'
    state('examiner', label, hint, '', other)
    speaker.src = clips.get(key)
    el('badge').textContent = config.hd.includes(key) ? 'Examiner · HD' : 'Examiner'
    const interrupted = () => {
        if (session !== s || phase !== 'examiner') return
        state('paused', '播报暂停', '浏览器暂停了播放，请点击继续。', '继续播报', other)
        s.resume = () => play(key, label, hint, after)
    }
    speaker.onended = () => {
        if (session !== s || phase !== 'examiner') return
        speaker.onended = speaker.onerror = null
        after()
    }
    speaker.onerror = interrupted
    speaker.play().catch(interrupted)
}

function countdown(seconds, onEnd) {
    clearInterval(timer)
    const deadline = performance.now() + seconds * 1000
    show(seconds, seconds)
    timer = setInterval(() => {
        const left = Math.max(0, (deadline - performance.now()) / 1000)
        show(left, seconds)
        if (!left) {
            clearInterval(timer)
            onEnd()
        }
    }, 100)
}

async function begin(record) {
    el('alert').textContent = ''
    document.querySelectorAll('audio').forEach(a => a.pause())
    const s = session = {chunks: [], samples: 0}
    if (record) {
        state('permission', '等待授权', '请允许使用麦克风。准备和考官播报期间不会保存音频。', '', '取消练习')
        try {
            s.ctx = new AudioContext({sampleRate: config.rate})
            await s.ctx.resume()
            if (session !== s) return
            await s.ctx.audioWorklet.addModule('/capture.js')
            if (session !== s) return
            if (s.ctx.sampleRate !== config.rate) throw Error('Unsupported microphone rate')
            s.stream = await navigator.mediaDevices.getUserMedia({audio: {channelCount: 1, echoCancellation: true}})
            if (session !== s) return release(s)
            const track = s.stream.getAudioTracks()[0]
            track.enabled = false
            track.onended = () => {
                if (session !== s) return
                const msg = '麦克风已断开，请检查设备。'
                if (phase === 'answer') {
                    el('alert').textContent = msg
                    finish()
                } else if (phase !== 'saving') cancel(msg)
            }
        } catch {
            if (session === s) cancel('麦克风不可用，请检查权限或选择仅听题计时。')
            return
        }
    }
    show(config.prep, config.prep)
    play(card.id + '-intro', '考官读题', card.prompt, () => {
        state('prep', '准备中', '可以记笔记。准备时间结束后，考官会提示你开始。', '提前开始作答', '取消练习')
        countdown(config.prep, cue)
    })
}

function cue() {
    if (phase !== 'prep') return
    clearInterval(timer)
    play('start', '开始提示', 'Now, please begin speaking.', answer)
}

function answer() {
    const s = session
    s.started = performance.now()
    if (s.stream) {
        try {
            const node = s.node = new AudioWorkletNode(s.ctx, 'candidate-capture', {
                channelCount: 1, channelCountMode: 'explicit',
                processorOptions: {seconds: config.talk}
            })
            node.port.onmessage = ({data}) => {
                if (s !== session || s.committed) return
                if (data === null) return commit(s)
                s.chunks.push(data)
                s.samples += data.length
            }
            node.onprocessorerror = () => {
                if (s === session && !s.committed) {
                    el('alert').textContent = '录音中断，请检查已保存的片段。'
                    commit(s)
                }
            }
            s.stream.getAudioTracks()[0].enabled = true
            s.source = s.ctx.createMediaStreamSource(s.stream)
            // The processor's output is silent. Never monitor the microphone.
            s.source.connect(node).connect(s.ctx.destination)
        } catch {
            cancel('无法启动录音，请检查设备或选择仅计时。')
            return
        }
    }
    state('answer', s.stream ? '正在录音' : '正在作答',
        '请连续讲述，停顿不会触发考官。满两分钟自动结束。', '完成作答')
    countdown(config.talk, finish)
}

function finish() {
    if (phase !== 'answer') return
    const s = session
    clearInterval(timer)
    state('saving', '收尾中', '正在保存本次作答。', '')
    if (!s.node) return commit(s)
    s.node.port.postMessage('stop')
    // A disconnected device may have stopped the worklet before the last ack.
    s.watchdog = setTimeout(() => commit(s), 500)
}

function wavBlob(pcm) {
    const header = new DataView(new ArrayBuffer(44))
    const tag = (i, value) => Array.from(value).forEach((c, j) => header.setUint8(i+j, c.charCodeAt(0)))
    const u16 = (i, n) => header.setUint16(i, n, true)
    const u32 = (i, n) => header.setUint32(i, n, true)
    tag(0, 'RIFF')
    u32(4, 36 + pcm.byteLength)
    tag(8, 'WAVEfmt ')
    u32(16, 16)
    u16(20, 1)
    u16(22, 1)
    u32(24, config.rate)
    u32(28, config.rate * 2)
    u16(32, 2)
    u16(34, 16)
    tag(36, 'data')
    u32(40, pcm.byteLength)
    return new Blob([header.buffer, pcm], {type: 'audio/wav'})
}

function commit(s) {
    if (s !== session || s.committed) return
    s.committed = true
    clearInterval(timer)
    clearTimeout(s.watchdog)
    release(s)
    const seconds = s.stream ? s.samples / config.rate : (performance.now() - s.started) / 1000
    const item = {id: ++card.sequence, seconds: Math.min(config.talk, Math.round(seconds)), owner: card}
    if (s.stream && s.samples) {
        const pcm = new Int16Array(s.samples)
        let pos = 0
        for (const chunk of s.chunks) {
            pcm.set(chunk, pos)
            pos += chunk.length
        }
        s.chunks = []
        item.wav = wavBlob(pcm)
        item.url = URL.createObjectURL(item.wav)
        recognize(item, pcm)
    } else {
        item.status = s.stream ? '没有收到麦克风音频。' : '仅计时，未录音。'
    }
    card.takes.push(item)
    show(item.seconds, config.talk)
    play(card.id + '-end', '考官追问', card.followup, () => cancel(el('alert').textContent))
}

async function recognize(item, pcm) {
    item.status = '正在本机转写并分析四个维度，可以先回听录音…'
    try {
        const res = await fetch('/answer', {method: 'POST', body: pcm,
            headers: {'Content-Type': 'application/octet-stream'}})
        if (!res.ok) throw Error()
        const data = await res.json()
        item.text = data.text
        item.review = data.review
        item.segments = data.segments
        item.status = data.text ? '英文转写 · 共 ' + data.segments.length + ' 个片段，请对照录音核实'
                                : '没有识别到清晰语音，请回听录音。'
        if (data.review_error) {
            item.status += '。评分暂时不可用，已保留转写。'
            item.failed = true
        }
    } catch {
        item.status = '转写失败，录音仍可回放和下载。'
        item.failed = true
    }
    if (item.result) updateTranscript(item)
}

function updateTranscript(item) {
    item.result.textContent = item.status
    item.transcript.textContent = item.text || ''
    showReview(item)
    if (item.failed) {
        const retry = document.createElement('button')
        retry.textContent = '重新转写'
        retry.onclick = async () => {
            item.failed = false
            item.result.textContent = '正在本机转写…'
            const wav = await item.wav.arrayBuffer()
            recognize(item, new Int16Array(wav, 44))
        }
        item.result.append(' ', retry)
    }
}

function node(tag, cls, text) {
    const element = document.createElement(tag)
    element.className = cls
    if (text != null) element.textContent = text
    return element
}

function seekButton(item, ms, label) {
    const button = node('button', 'seek', '▶  ' + format(Math.floor(ms / 1000)) + '  ' + label)
    button.type = 'button'
    button.onclick = () => {
        document.querySelectorAll('audio').forEach(a => a.pause())
        item.audio.currentTime = Math.max(0, ms / 1000 - 1.3)
        item.audio.play().catch(() => { item.result.textContent = '请在播放器中手动回听。' })
    }
    return button
}

function downloadReview(item) {
    const data = {prompt: item.owner.prompt, attempt: item.id, transcript: item.text,
        segments: item.segments, review: item.review,
        notice: '单次 Part 2 练习估分，未经正式考试校准。听写差异仅供回听核实。'}
    const link = document.createElement('a')
    link.href = URL.createObjectURL(new Blob([JSON.stringify(data, null, 2)], {type: 'application/json'}))
    link.download = item.owner.id + '-' + item.id + '-review.json'
    link.click()
    setTimeout(() => URL.revokeObjectURL(link.href), 15000)
}

function showReview(item) {
    const report = item.review
    const panel = item.panel
    panel.replaceChildren()
    if (!report) return
    const {metrics: m, overall, criteria, flags, checks, grammar, focus} = report
    const previous = item.owner.takes.slice().reverse().find(x =>
        x.id < item.id && x.review?.overall != null)
    const summary = node('div', 'summary')
    const score = node('div', 'total', overall == null ? '—' : overall.toFixed(1))
    score.append(node('small', '', '练习估分'))
    const info = node('div', 'summary-info')
    if (focus) {
        info.append(node('strong', '', '下次先练 · ' + criteria[focus].label))
        info.append(node('p', '', criteria[focus].advice))
    } else info.append(node('strong', '', '本次暂不估分'))
    for (const flag of flags) info.append(node('p', 'flag', flag))
    summary.append(score, info)
    panel.append(summary)
    const stats = node('div', 'stats')
    for (const [label, value] of [['转写词数', m.words], ['词 / 分', m.wpm],
        ['长停顿', m.pauses.length + ' 次'], ['有效语音', m.active.toFixed(1) + ' 秒']]) {
        const stat = node('div', '')
        stat.append(node('span', '', label), node('b', '', value))
        stats.append(stat)
    }
    panel.append(stats)
    if (focus) {
        const grid = node('div', 'skills')
        for (const [id, c] of Object.entries(criteria)) {
            const tile = node('div', 'skill' + (focus === id ? ' focus' : ''))
            const title = node('div', 'row')
            const rating = node('b', 'rating', c.score == null ? '—' : c.score.toFixed(1))
            if (previous && overall != null) {
                const delta = c.score - previous.review.criteria[id].score
                rating.prepend(node('span', 'delta', delta === 0 ? '持平' : (delta > 0 ? '+' : '') + delta.toFixed(1)))
            }
            title.append(node('strong', '', c.label), rating)
            tile.append(title, node('p', 'evidence', c.evidence))
            if (focus !== id) tile.append(node('p', '', c.advice))
            if (c.example) tile.append(node('p', 'example', c.example))
            if (id === 'grammar') {
                for (const g of grammar.slice(1)) tile.append(node('p', 'example', g.before + ' → ' + g.after + ' · ' + g.note))
            }
            grid.append(tile)
        }
        panel.append(grid)
        if (previous && overall != null) panel.append(node('p', 'guide',
            '分项变化对比同题第 ' + previous.id + ' 次作答。短时波动仅供参考。'))
    }
    const markers = node('div', 'markers')
    const pauses = [...m.pauses].sort((a, b) => b.duration - a.duration).slice(0, 3)
    for (const p of pauses) markers.append(seekButton(item, p.start_ms, '停顿 ' + p.duration.toFixed(1) + ' 秒'))
    for (const c of checks) markers.append(seekButton(item, c.start_ms, c.text + ' / ' + c.heard))
    if (markers.children.length) panel.append(node('b', 'minor', '定位回听'), markers)
    const end = node('div', 'report-end')
    const download = node('button', 'export', '下载复盘 JSON')
    download.onclick = () => downloadReview(item)
    end.append(node('p', 'guide', '单次练习按四项等权估算，未经考试校准。长停顿按 1 秒起计。听写分歧可能来自口音、环境或识别误差，请听原声核实。'), download)
    panel.append(end)
    if (item.text) panel.append(node('b', 'minor', '英文转写'))
}

function renderReview() {
    el('takes').querySelectorAll('audio').forEach(a => a.pause())
    el('takes').replaceChildren()
    el('count').textContent = '共 ' + card.takes.length + ' 次'
    for (const item of [...card.takes].reverse()) {
        const box = document.createElement('div')
        box.className = 'take'
        const top = document.createElement('div')
        top.className = 'take-top'
        const name = document.createElement('b')
        name.textContent = '第 ' + item.id + ' 次 · ' + format(item.seconds)
        top.append(name)
        if (item.url) {
            const audio = document.createElement('audio')
            item.audio = audio
            audio.controls = true
            audio.src = item.url
            const a = document.createElement('a')
            a.href = item.url
            a.download = card.id + '-' + item.id + '.wav'
            a.textContent = '下载 WAV'
            top.append(audio, a)
        }
        const del = document.createElement('button')
        del.textContent = '删除'
        del.onclick = () => {
            if (item.url) URL.revokeObjectURL(item.url)
            card.takes = card.takes.filter(x => x !== item)
            idle()
        }
        top.append(del)
        item.result = document.createElement('p')
        item.result.className = 'result'
        item.transcript = document.createElement('p')
        item.transcript.lang = 'en'
        item.transcript.className = 'transcript'
        item.panel = document.createElement('div')
        item.panel.className = 'report'
        updateTranscript(item)
        box.append(top, item.result, item.panel, item.transcript)
        el('takes').append(box)
    }
}

async function boot() {
    config = await (await fetch('/session')).json()
    const keys = ['start']
    config.cards.forEach((c, i) => {
        Object.assign(c, {takes: [], notes: '', sequence: 0})
        el('topic').add(new Option(pad(i + 1) + '  ' + c.title, c.id))
        keys.push(c.id + '-intro', c.id + '-end')
    })
    await Promise.all(keys.map(async key => {
        const res = await fetch('/clips/' + key)
        if (!res.ok) throw Error('Missing examiner clip')
        clips.set(key, URL.createObjectURL(await res.blob()))
    }))
    el('audio-only').hidden = config.video
    if (config.portrait) el('portrait').src = '/portrait'
    el('topic').onchange = selectCard
    el('notes').oninput = e => { card.notes = e.target.value }
    el('primary').onclick = () => {
        if (phase === 'idle') begin(true)
        else if (phase === 'paused') session.resume()
        else if (phase === 'prep') cue()
        else if (phase === 'answer') finish()
    }
    el('secondary').onclick = () => {
        if (phase === 'idle') begin(false)
        else cancel()
    }
    window.addEventListener('pagehide', () => { if (session) cancel() })
    selectCard()
}

boot().catch(() => { el('alert').textContent = '考官载入失败，请检查本机服务后刷新。' })
