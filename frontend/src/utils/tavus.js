/**
 * Tavus (Daily.co) echo-mode bridge.
 *
 * Joins the Daily room Tavus created for the conversation, then relays
 * Kokoro WAV audio into it as `conversation.echo` events so the Tavus
 * replica lip-syncs to our own TTS instead of generating its own.
 *
 * We never publish local mic/cam into the room — only push audio + receive
 * the replica's rendered video/audio track back.
 */
import DailyIframe from '@daily-co/daily-js'

// Conservative chunk size — Daily's app-message size limit isn't precisely
// documented, so we stay well under it. Raw PCM16 bytes per chunk (pre-base64).
const CHUNK_BYTES = 8000

function floatTo16BitPCM(float32) {
  const out = new Int16Array(float32.length)
  for (let i = 0; i < float32.length; i++) {
    const s = Math.max(-1, Math.min(1, float32[i]))
    out[i] = s < 0 ? s * 0x8000 : s * 0x7fff
  }
  return out
}

function bytesToBase64(bytes) {
  let binary = ''
  const chunkSize = 0x8000
  for (let i = 0; i < bytes.length; i += chunkSize) {
    binary += String.fromCharCode.apply(null, bytes.subarray(i, i + chunkSize))
  }
  return btoa(binary)
}

export class TavusSession {
  constructor() {
    this.call = null
    this.ctx = null
    this._inferenceCounter = 0
    this._remoteStream = new MediaStream()
    this.onTrack = null   // callback(MediaStream) — fires as the replica's audio/video tracks arrive
    this._joinPromise = null
    this._queue = []          // pending WAV ArrayBuffers, sent strictly in arrival order
    this._draining = false
    this._currentInferenceId = null   // one inference per AI turn, not per sentence — see pushAudio
    this._lastSampleRate = 24000
  }

  async join(conversationUrl) {
    if (this.call) return
    this.call = DailyIframe.createCallObject({
      audioSource: false,
      videoSource: false,
    })
    this.call.on('track-started', (evt) => {
      if (evt.participant?.local) return
      // Both the audio and video tracks land on the same remote participant;
      // combine them into one stream so a single <video> element plays both.
      this._remoteStream.addTrack(evt.track)
      this.onTrack?.(this._remoteStream)
    })
    this._joinPromise = this.call.join({ url: conversationUrl })
    await this._joinPromise
  }

  /**
   * Queue a WAV ArrayBuffer (one Kokoro sentence) to be pushed into the Tavus
   * room. All sentences belonging to the same AI turn share one inference_id
   * (see _sendOne) — Tavus buffers and plays a continuous inference in order
   * on its own clock, the same way any audio buffer sequences samples, so
   * there's no need to pace our sends to real time. Giving each sentence its
   * own inference_id was the bug: that told Tavus "here's a new, separate
   * utterance" several times per turn, and nothing then guaranteed the
   * previous one finished rendering before the next one started.
   */
  pushAudio(wavArrayBuffer) {
    this._queue.push(wavArrayBuffer)
    if (!this._draining) this._drainQueue()
  }

  /** Drop anything queued and waiting (barge-in) — mirrors QueuedAudioPlayer.clear(). */
  clear() {
    this._queue = []
    this._currentInferenceId = null
  }

  async _drainQueue() {
    this._draining = true
    while (this._queue.length) {
      const buf = this._queue.shift()
      await this._sendOne(buf)
    }
    this._draining = false
  }

  async _sendOne(wavArrayBuffer) {
    if (!this.call) return
    // Audio can arrive (e.g. the greeting) before join() resolves — Daily
    // rejects sendAppMessage until the room join completes, so wait on the
    // same promise join() is already awaiting rather than dropping the chunk.
    if (this._joinPromise) {
      try { await this._joinPromise } catch { return }
    }
    if (!this.call) return   // torn down while we were waiting to join
    if (!this.ctx) this.ctx = new (window.AudioContext || window.webkitAudioContext)()

    let decoded
    try {
      decoded = await this.ctx.decodeAudioData(wavArrayBuffer.slice(0))
    } catch (err) {
      console.error('[tavus] decodeAudioData failed', err)
      return
    }

    const pcm = floatTo16BitPCM(decoded.getChannelData(0))
    const bytes = new Uint8Array(pcm.buffer)
    this._lastSampleRate = decoded.sampleRate
    if (!this._currentInferenceId) {
      this._currentInferenceId = `${Date.now()}-${this._inferenceCounter++}`
    }

    for (let offset = 0; offset < bytes.length; offset += CHUNK_BYTES) {
      const slice = bytes.subarray(offset, offset + CHUNK_BYTES)
      this.call.sendAppMessage(
        {
          event_type: 'conversation.echo',
          properties: {
            modality: 'audio',
            audio: bytesToBase64(slice),
            sample_rate: this._lastSampleRate,
            inference_id: this._currentInferenceId,
            done: false,
          },
        },
        '*'
      )
    }
  }

  /**
   * Call when the backend signals turn_end. Closes out the current inference
   * with a `done: true` marker (a tiny silent chunk, since the API requires
   * an audio payload on every message) so Tavus knows the utterance is over;
   * the next sentence pushed after this starts a fresh inference_id.
   */
  endTurn() {
    if (!this._currentInferenceId || !this.call) {
      this._currentInferenceId = null
      return
    }
    const silence = new Uint8Array(480)   // ~10ms of silence at 24kHz/16-bit
    this.call.sendAppMessage(
      {
        event_type: 'conversation.echo',
        properties: {
          modality: 'audio',
          audio: bytesToBase64(silence),
          sample_rate: this._lastSampleRate,
          inference_id: this._currentInferenceId,
          done: true,
        },
      },
      '*'
    )
    this._currentInferenceId = null
  }

  async leave() {
    this._queue = []
    this._currentInferenceId = null
    if (this.call) {
      // destroy() unregisters the instance synchronously (Daily only allows
      // one DailyIframe at a time); it leaves the call internally too, so
      // don't await a separate leave() first — that network round-trip would
      // leave the old instance still "registered" while a remount (e.g.
      // React StrictMode's mount->cleanup->mount) tries to create a new one.
      const call = this.call
      this.call = null
      try { call.destroy() } catch { /* ignore */ }
    }
    if (this.ctx) {
      try { await this.ctx.close() } catch { /* ignore */ }
      this.ctx = null
    }
  }
}
