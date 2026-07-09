/**
 * Wav2Lip avatar — plays a queue of MP4 blobs received from the backend.
 *
 * Exposed via forwardRef / useImperativeHandle:
 *   ref.enqueue(ArrayBuffer)  — add an MP4 chunk to the play queue
 *   ref.clear()               — stop playback and drop all queued chunks
 *   ref.active                — true while playing or chunks are queued
 *
 * Props:
 *   status        string  — 'idle'|'listening'|'thinking'|'speaking'|'error'
 *   onPlaybackEnd fn      — called when the queue drains (all chunks played)
 */
import { forwardRef, useImperativeHandle, useRef, useEffect, useCallback } from 'react'

const HALO = {
  idle:       '#a89f8e',
  listening:  '#d18b3a',
  thinking:   '#9c7bd1',
  speaking:   '#4a8c6f',
  error:      '#c0584e',
}

function statusLabel(s) {
  switch (s) {
    case 'connecting': return 'Connecting'
    case 'idle':       return 'Ready'
    case 'listening':  return 'Listening'
    case 'thinking':   return 'Thinking'
    case 'speaking':   return 'Speaking'
    case 'error':      return 'Disconnected'
    default:           return s
  }
}

const AvatarVideo = forwardRef(function AvatarVideo({ status, onPlaybackEnd }, ref) {
  const videoRef   = useRef(null)
  const queueRef   = useRef([])       // blob URLs waiting to play
  const playingRef = useRef(false)

  const playNext = useCallback(() => {
    if (!queueRef.current.length) {
      playingRef.current = false
      onPlaybackEnd?.()
      return
    }
    playingRef.current = true
    const url = queueRef.current.shift()
    const vid = videoRef.current
    if (!vid) { URL.revokeObjectURL(url); return }
    vid.src = url
    vid.play().catch((err) => {
      console.error('[AvatarVideo] play failed:', err)
      URL.revokeObjectURL(url)
      playNext()
    })
  }, [onPlaybackEnd])

  // Re-register the ended listener whenever playNext changes identity
  useEffect(() => {
    const vid = videoRef.current
    if (!vid) return
    const onEnded = () => {
      URL.revokeObjectURL(vid.src)
      playNext()
    }
    vid.addEventListener('ended', onEnded)
    return () => vid.removeEventListener('ended', onEnded)
  }, [playNext])

  useImperativeHandle(ref, () => ({
    enqueue(buffer) {
      const blob = new Blob([buffer], { type: 'video/mp4' })
      const url  = URL.createObjectURL(blob)
      queueRef.current.push(url)
      if (!playingRef.current) playNext()
    },
    clear() {
      queueRef.current.forEach((u) => URL.revokeObjectURL(u))
      queueRef.current = []
      const vid = videoRef.current
      if (vid) {
        const prev = vid.src
        vid.pause()
        vid.src = ''
        try { URL.revokeObjectURL(prev) } catch { /* ignore */ }
      }
      playingRef.current = false
    },
    get active() {
      return playingRef.current || queueRef.current.length > 0
    },
  }), [playNext])

  return (
    <div className="avatar-wrap">
      <div className="avatar-halo" style={{ '--halo': HALO[status] ?? '#a89f8e' }} />

      <div style={{ width: 320, height: 360, borderRadius: 16, overflow: 'hidden', background: '#0d0d1a' }}>
        <video
          ref={videoRef}
          playsInline
          style={{ width: '100%', height: '100%', objectFit: 'cover' }}
        />
      </div>

      <div className="avatar-status">
        <span className={`status-dot status-dot-${status}`} />
        <span className="status-label">{statusLabel(status)}</span>
      </div>
    </div>
  )
})

export default AvatarVideo
