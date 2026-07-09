/**
 * 3D talking avatar driven by Audio2Face-3D blendshapes.
 *
 * Supports two avatar formats auto-detected at load time:
 *  • ARKit  — morph names like eyeBlinkLeft, jawOpen (RPM + TalkingHead avatars)
 *  • c-frame — morph names like h_expressions.MouthOpen_h (c-frame/valid-avatars-glb)
 *
 * Props:
 *  getBlendshapeFrame  () => float[]|null — called every animation frame
 *  status              string             — 'idle'|'speaking'|… for halo colour
 */

import { Suspense, useEffect, useRef } from 'react'
import { Canvas, useFrame, useThree } from '@react-three/fiber'
import { useGLTF, OrbitControls } from '@react-three/drei'
import * as THREE from 'three'

// ── A2F index → ARKit name ────────────────────────────────────────────────────
const A2F_NAMES = [
  // Eye left  (0–6)
  'eyeBlinkLeft','eyeLookDownLeft','eyeLookInLeft','eyeLookOutLeft','eyeLookUpLeft',
  'eyeSquintLeft','eyeWideLeft',
  // Eye right (7–13)
  'eyeBlinkRight','eyeLookDownRight','eyeLookInRight','eyeLookOutRight','eyeLookUpRight',
  'eyeSquintRight','eyeWideRight',
  // Jaw (14–17)
  'jawForward','jawRight','jawLeft','jawOpen',
  // Mouth (18–40)
  'mouthClose','mouthFunnel','mouthPucker','mouthRight','mouthLeft',
  'mouthSmileLeft','mouthSmileRight','mouthFrownLeft','mouthFrownRight',
  'mouthDimpleLeft','mouthDimpleRight','mouthStretchLeft','mouthStretchRight',
  'mouthRollLower','mouthRollUpper','mouthShrugLower','mouthShrugUpper',
  'mouthPressLeft','mouthPressRight','mouthLowerDownLeft','mouthLowerDownRight',
  'mouthUpperUpLeft','mouthUpperUpRight',
  // Brow (41–45)
  'browDownLeft','browDownRight','browInnerUp','browOuterUpLeft','browOuterUpRight',
  // Cheek + nose (46–50)
  'cheekPuff','cheekSquintLeft','cheekSquintRight','noseSneerLeft','noseSneerRight',
  // 51: inactive placeholder, 52: tongue
  null,'tongueOut',
]

// ── c-frame morph name → [{arkitIdx, scale}] contributions ───────────────────
const [EBL,EBR,ESL,ESR,EWL,EWR] = [0,7,5,12,6,13]
const [JFW,JR,JL,JO] = [14,15,16,17]
const [MC,MF,MP,MR,ML,MSL,MSR,MFL,MFR] = [18,19,20,21,22,23,24,25,26]
const [MSTL,MSTR,MRLL,MRLU,,, MPRL,MPRR,MLDL,MLDR,MUUL,MUUR] = [29,30,31,32,33,34,35,36,37,38,39,40]
const [BDL,BDR,BIU,BOUL,BOUR] = [41,42,43,44,45]
const [CP,CSL,CSR,NSL,NSR] = [46,47,48,49,50]

const CFRAME_MAP = {
  LeyeClose_h:   [[EBL, 1.0]], ReyeClose_h:   [[EBR, 1.0]],
  LeyeOpen_h:    [[EWL, 1.0]], ReyeOpen_h:    [[EWR, 1.0]],
  Lsquint_h:     [[ESL, 0.8],[CSL, 0.2]], Rsquint_h: [[ESR, 0.8],[CSR, 0.2]],
  LlowLid_h:     [[ESL, 0.5]], RlowLid_h:     [[ESR, 0.5]],
  LbrowUp_h:     [[BIU, 0.5],[BOUL, 0.5]], RbrowUp_h: [[BIU, 0.5],[BOUR, 0.5]],
  LLbrowUp_h:    [[BOUL, 1.0]], RRbrowUp_h:   [[BOUR, 1.0]],
  LbrowDown_h:   [[BDL, 0.7]], RbrowDown_h:   [[BDR, 0.7]],
  LLbrowDown_h:  [[BDL, 1.0]], RRbrowDown_h:  [[BDR, 1.0]],
  Lsad_h:        [[BDL, 0.4],[BIU, 0.2]], Rsad_h: [[BDR, 0.4],[BIU, 0.2]],
  Lpityful_h:    [[BIU, 0.6],[BOUL, 0.3]], Rpityful_h: [[BIU, 0.6],[BOUR, 0.3]],
  MouthOpen_h:   [[JO, 1.0]], JawFront_h: [[JFW, 1.0]],
  Rjaw_h:        [[JR, 1.0]], Ljaw_h:    [[JL, 1.0]],
  JawCompress_h: [[MC, 0.5]], Chew_h:    [[JO, 0.4]],
  LsmileOpen_h:  [[MSL, 1.0]], RsmileOpen_h:  [[MSR, 1.0]],
  LsmileClose_h: [[MSL, 0.6]], RsmileClose_h: [[MSR, 0.6]],
  LmouthSad_h:   [[MFL, 1.0]], RmouthSad_h:   [[MFR, 1.0]],
  Ldisgust_h:    [[NSL, 0.7],[BDL, 0.3]], Rdisgust_h: [[NSR, 0.7],[BDR, 0.3]],
  Shout_h:       [[MSL, 0.4],[MSR, 0.4],[JO, 0.4]],
  Kiss_h:        [[MP, 0.7],[MF, 0.3]],
  LlipCorner_h:  [[ML, 1.0]], RlipCorner_h: [[MR, 1.0]],
  LlipUp_h:      [[MUUL, 1.0]], RlipUp_h:   [[MUUR, 1.0]],
  LlipDown_h:    [[MLDL, 1.0]], RlipDown_h: [[MLDR, 1.0]],
  LlipSide_h:    [[MSTL, 1.0]], RlipSide_h: [[MSTR, 1.0]],
  MPB_Up_h:      [[MC, 0.6],[MRLU, 0.4]], MPB_Down_h: [[MC, 0.6],[MRLL, 0.4]],
  Lblow_h:       [[CP, 1.0]], Rblow_h:     [[CP, 1.0]],
  Lnostril_h:    [[NSL, 1.0]], Rnostril_h: [[NSR, 1.0]],
  LneckTension_h:[[JO, 0.15]], RneckTension_h:[[JO, 0.15]],
  Chin_h:        [[JO, 0.3]], Glotis_h: [],
  't_AE_AA_h':   [[JO, 1.0]], 't_AO_a_h':  [[JO, 0.7],[MF, 0.4]],
  't_Ax_E_h':    [[JO, 0.3],[MSL, 0.3],[MSR, 0.3]],
  't_TD_I_h':    [[MSL, 0.5],[MSR, 0.5],[JO, 0.1]],
  't_UH_OO_h':   [[MF, 0.7],[MP, 0.3]], 't_UW_U_h': [[MP, 0.8]],
  't_H_EST_h':   [[JO, 0.05]], 't_FV_h':   [[MPRL, 0.5],[MPRR, 0.5]],
  't_S_h':       [[JO, 0.05]], 't_SH_CH_h':[[MF, 0.3]],
  't_MPB_h':     [[MC, 0.7]], 't_KG_h':    [[JO, 0.3]],
  't_MouthOpen_h':[[JO, 0.8]], 't_Shout_h':[[JO, 0.5],[MSL, 0.3],[MSR, 0.3]],
  't_JawCompress_h':[[MC, 0.5]], 't_Rjaw_h':[[JR, 1.0]],
  't_Ljaw_h':    [[JL, 1.0]], 't_JawFront_h':[[JFW, 1.0]], 't_Chew_h':[[JO, 0.4]],
}

function cfKey(name) {
  return name.replace(/^h_(?:expressions|teeth)\./, '')
}

// ── Camera auto-frame on head bone ────────────────────────────────────────────
function CameraFramer({ scene, orbitRef }) {
  const { camera } = useThree()
  const framed = useRef(false)

  useEffect(() => {
    if (framed.current) return
    framed.current = true

    // Try to find Head bone for accurate positioning
    let headPos = new THREE.Vector3(0, 1.65, 0)
    scene.traverse((node) => {
      if (node.name === 'Head' || node.name === 'head') {
        node.updateWorldMatrix(true, false)
        node.getWorldPosition(headPos)
        // Guard: getWorldPosition returns (0,0,0) if matrices aren't computed yet
        if (headPos.y < 0.1) headPos.set(0, 1.65, 0)
      }
    })

    const target = headPos.clone()
    camera.position.set(target.x, target.y, target.z + 0.52)
    camera.lookAt(target)

    if (orbitRef.current) {
      orbitRef.current.target.copy(target)
      orbitRef.current.update()
    }
  }, [scene, camera, orbitRef])

  return null
}

// ── Avatar mesh ───────────────────────────────────────────────────────────────
function AvatarMesh({ url, getBlendshapeFrameRef, orbitRef }) {
  const { scene } = useGLTF(url)

  const morphMode = useRef('arkit')
  const morphMap = useRef([])
  const cfEntries = useRef([])

  useEffect(() => {
    let detectedCFrame = false
    scene.traverse((node) => {
      if (!node.isMesh || !node.morphTargetDictionary) return
      if (Object.keys(node.morphTargetDictionary).some(k =>
        k.startsWith('h_expressions.') || k.startsWith('h_teeth.'))) {
        detectedCFrame = true
      }
    })
    morphMode.current = detectedCFrame ? 'cframe' : 'arkit'

    if (detectedCFrame) {
      const entries = []
      scene.traverse((node) => {
        if (!node.isMesh || !node.morphTargetDictionary) return
        const n = Object.keys(node.morphTargetDictionary).length
        if (!node.morphTargetInfluences || node.morphTargetInfluences.length !== n)
          node.morphTargetInfluences = new Float32Array(n)
        for (const [rawName, morphIdx] of Object.entries(node.morphTargetDictionary)) {
          const contribs = CFRAME_MAP[cfKey(rawName)]
          if (contribs) entries.push({ mesh: node, morphIdx, contribs })
        }
      })
      cfEntries.current = entries
      morphMap.current = []
    } else {
      const map = A2F_NAMES.map(() => [])
      scene.traverse((node) => {
        if (!node.isMesh || !node.morphTargetDictionary) return
        const n = Object.keys(node.morphTargetDictionary).length
        if (!node.morphTargetInfluences || node.morphTargetInfluences.length !== n)
          node.morphTargetInfluences = new Float32Array(n)
        A2F_NAMES.forEach((name, i) => {
          if (!name) return
          const morphIdx = node.morphTargetDictionary[name]
          if (morphIdx !== undefined) map[i].push({ mesh: node, morphIdx })
        })
      })
      morphMap.current = map
      cfEntries.current = []
    }
  }, [scene])

  useFrame(() => {
    const weights = getBlendshapeFrameRef.current?.()
    const mode = morphMode.current

    if (mode === 'cframe') {
      const entries = cfEntries.current
      if (!entries.length) return
      if (!weights) {
        entries.forEach(({ mesh, morphIdx }) => { mesh.morphTargetInfluences[morphIdx] *= 0.85 })
        return
      }
      entries.forEach(({ mesh, morphIdx, contribs }) => {
        let v = 0
        for (const [ai, scale] of contribs) v += Math.max(0, weights[ai] || 0) * scale
        mesh.morphTargetInfluences[morphIdx] = Math.min(1, v)
      })
    } else {
      const map = morphMap.current
      if (!map.length) return
      if (!weights) {
        map.forEach((slots) => slots.forEach(({ mesh, morphIdx }) => {
          mesh.morphTargetInfluences[morphIdx] *= 0.85
        }))
        return
      }
      weights.forEach((w, i) => {
        const v = Math.max(0, Math.min(1, w))
        ;(map[i] || []).forEach(({ mesh, morphIdx }) => { mesh.morphTargetInfluences[morphIdx] = v })
      })
    }
  })

  return (
    <>
      <primitive object={scene} />
      <CameraFramer scene={scene} orbitRef={orbitRef} />
    </>
  )
}

// ── Fallback while GLB loads ──────────────────────────────────────────────────
function LoadingPlane() {
  return (
    <mesh>
      <planeGeometry args={[1, 1]} />
      <meshBasicMaterial color="#1a1a2e" />
    </mesh>
  )
}

// ── Status halo colour ────────────────────────────────────────────────────────
const HALO = {
  idle: '#a89f8e', listening: '#d18b3a', thinking: '#9c7bd1',
  speaking: '#4a8c6f', error: '#c0584e',
}

// ── Public component ──────────────────────────────────────────────────────────
const AVATAR_URL = import.meta.env.VITE_AVATAR_URL || '/avatar.glb'

export default function Avatar3D({ getBlendshapeFrame, status }) {
  const getBlendshapeFrameRef = useRef(getBlendshapeFrame)
  useEffect(() => { getBlendshapeFrameRef.current = getBlendshapeFrame }, [getBlendshapeFrame])

  const orbitRef = useRef()
  const halo = HALO[status] || '#a89f8e'

  return (
    <div className="avatar-wrap">
      <div className="avatar-halo" style={{ '--halo': halo }} />

      <div style={{ width: 320, height: 360, borderRadius: 16, overflow: 'hidden', background: '#0d0d1a' }}>
        <Canvas
          camera={{ fov: 28, position: [0, 1.65, 0.52], near: 0.01, far: 50 }}
          gl={{ antialias: true, alpha: true }}
          style={{ background: 'transparent' }}
        >
          <ambientLight intensity={0.9} />
          <directionalLight position={[1, 2, 2]} intensity={1.3} castShadow={false} />
          <directionalLight position={[-1, 1, -1]} intensity={0.4} />

          <Suspense fallback={<LoadingPlane />}>
            <AvatarMesh
              url={AVATAR_URL}
              getBlendshapeFrameRef={getBlendshapeFrameRef}
              orbitRef={orbitRef}
            />
            <OrbitControls
              ref={orbitRef}
              target={[0, 1.65, 0]}
              enablePan={false}
              minDistance={0.15}
              maxDistance={2}
              minPolarAngle={Math.PI * 0.1}
              maxPolarAngle={Math.PI * 0.75}
            />
          </Suspense>
        </Canvas>
      </div>

      <div className="avatar-status">
        <span className={`status-dot status-dot-${status}`} />
        <span className="status-label">{statusLabel(status)}</span>
      </div>
    </div>
  )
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
