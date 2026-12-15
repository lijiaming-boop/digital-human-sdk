// Record on the audio thread. A throttled UI cannot extend the sample limit.
class CandidateCapture extends AudioWorkletProcessor {
    constructor({processorOptions}) {
        super()
        this.remaining = Math.round(processorOptions.seconds * sampleRate)
        this.port.onmessage = () => this.finish()
    }
    finish() {
        if (this.done) return
        this.done = true
        this.port.postMessage(null)
    }
    process(inputs) {
        if (this.done) return false
        const input = inputs[0][0]
        if (!input) return true
        const count = Math.min(input.length, this.remaining)
        const chunk = new Int16Array(count)
        for (let i = 0; i < count; ++i) {
            chunk[i] = Math.max(-32768, Math.min(32767, Math.round(32768 * input[i])))
        }
        this.port.postMessage(chunk, [chunk.buffer])
        this.remaining -= count
        if (!this.remaining) this.finish()
        return !this.done
    }
}
registerProcessor('candidate-capture', CandidateCapture)
