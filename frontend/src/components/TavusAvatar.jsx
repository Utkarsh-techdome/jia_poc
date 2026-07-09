/**
 * Photorealistic avatar rendered by Tavus (Daily.co echo mode).
 *
 * Exposed via forwardRef / useImperativeHandle:
 *   ref.pushAudio(ArrayBuffer)  — relay a Kokoro WAV chunk into the Tavus room
 *
 * Props:
 *   conversationUrl  string  — Daily room URL returned by the backend's tavus_ready message
 *   status           string  — 'idle'|'listening'|'thinking'|'speaking'|'error'
 */
import { forwardRef, useImperativeHandle, useRef, useEffect } from 'react'
import { TavusSession } from '../utils/tavus.js'

const HALO = {
  connecting: '#7a7367',
  idle: '#a89f8e',
  listening: '#d18b3a',
  thinking: '#9c7bd1',
  speaking: '#4a8c6f',
  error: '#c0584e',
}

function statusLabel(s) {
  switch (s) {
    case 'connecting': return 'Connecting'
    case 'idle': return 'Ready'
    case 'listening': return 'Listening'
    case 'thinking': return 'Thinking'
    case 'speaking': return 'Speaking'
    case 'error': return 'Disconnected'
    default: return s
  }
}

const TavusAvatar = forwardRef(function TavusAvatar({ conversationUrl, status }, ref) {
  const videoRef = useRef(null)
  const sessionRef = useRef(null)
  const leaveTimerRef = useRef(null)

  useEffect(() => {
    if (!conversationUrl) return

    // React 18 StrictMode mounts effects twice in dev (mount -> cleanup ->
    // mount) with no gap for the first session's async leave()/destroy() to
    // finish — and Daily only allows one DailyIframe instance at a time, so
    // creating a second one before the first is torn down throws. Mirrors the
    // WS reuse pattern in useInterview.js: reuse the still-live session and
    // cancel its pending teardown instead of recreating it.
    if (sessionRef.current) {
      if (leaveTimerRef.current) {
        clearTimeout(leaveTimerRef.current)
        leaveTimerRef.current = null
      }
      return scheduleLeave
    }

    const session = new TavusSession()
    sessionRef.current = session
    session.onTrack = (stream) => {
      if (videoRef.current && videoRef.current.srcObject !== stream) {
        videoRef.current.srcObject = stream
      }
    }
    session.join(conversationUrl).catch((err) => {
      console.error('[TavusAvatar] failed to join Daily room', err)
    })
    return scheduleLeave

    function scheduleLeave() {
      leaveTimerRef.current = setTimeout(() => {
        sessionRef.current?.leave()
        sessionRef.current = null
        leaveTimerRef.current = null
      }, 150)
    }
  }, [conversationUrl])

  useImperativeHandle(ref, () => ({
    pushAudio(arrayBuffer) {
      sessionRef.current?.pushAudio(arrayBuffer)
    },
    clear() {
      sessionRef.current?.clear()
    },
    endTurn() {
      sessionRef.current?.endTurn()
    },
  }), [])

  return (
    <div className="avatar-wrap">
      <div className="avatar-halo" style={{ '--halo': HALO[status] ?? '#a89f8e' }} />

      <div style={{ width: 320, height: 360, borderRadius: 16, overflow: 'hidden', background: '#0d0d1a' }}>
        <video
          ref={videoRef}
          autoPlay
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

export default TavusAvatar
