import { useEffect, useMemo, useRef, useState } from 'react'
import { fmtLen } from '../i18n.js'

function niceLen(nm) {
  const pow = Math.pow(10, Math.floor(Math.log10(nm)))
  const f = nm / pow
  const n = f >= 5 ? 5 : f >= 2 ? 2 : 1
  return n * pow
}

export default function Viewer({ analysis, t, selectedId, onSelect, busy }) {
  const W = analysis.width
  const H = analysis.height
  const stageRef = useRef(null)
  const [tf, setTf] = useState({ k: 1, x: 0, y: 0 })
  const [drag, setDrag] = useState(null)
  const movedRef = useRef(false)
  const [hover, setHover] = useState(null)
  const [mouse, setMouse] = useState({ x: 0, y: 0 })
  const [layers, setLayers] = useState({
    seg: false, heat: true, contours: true, onlyAnom: false, regions: true,
    segOp: 0.55, heatOp: 0.85,
  })
  const set = (patch) => setLayers((l) => ({ ...l, ...patch }))

  const fit = () => {
    const el = stageRef.current
    if (!el) return
    const k = Math.min(el.clientWidth / W, el.clientHeight / H) * 0.97
    setTf({ k, x: (el.clientWidth - W * k) / 2, y: (el.clientHeight - H * k) / 2 })
  }
  useEffect(() => {
    fit()
    const ro = new ResizeObserver(fit)
    if (stageRef.current) ro.observe(stageRef.current)
    return () => ro.disconnect()
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [analysis.id, W, H])

  useEffect(() => {
    const el = stageRef.current
    if (!el) return
    const onWheel = (e) => {
      e.preventDefault()
      const rect = el.getBoundingClientRect()
      const px = e.clientX - rect.left
      const py = e.clientY - rect.top
      setTf((cur) => {
        const k = Math.min(40, Math.max(0.05, cur.k * Math.exp(-e.deltaY * 0.0015)))
        const r = k / cur.k
        return { k, x: px - (px - cur.x) * r, y: py - (py - cur.y) * r }
      })
    }
    el.addEventListener('wheel', onWheel, { passive: false })
    return () => el.removeEventListener('wheel', onWheel)
  }, [analysis.id])

  const onDown = (e) => {
    movedRef.current = false
    setDrag({ sx: e.clientX, sy: e.clientY, ox: tf.x, oy: tf.y })
  }
  const onMove = (e) => {
    const rect = stageRef.current.getBoundingClientRect()
    setMouse({ x: e.clientX - rect.left, y: e.clientY - rect.top })
    if (drag) {
      const dx = e.clientX - drag.sx
      const dy = e.clientY - drag.sy
      if (Math.abs(dx) + Math.abs(dy) > 3) movedRef.current = true
      setTf((cur) => ({ ...cur, x: drag.ox + dx, y: drag.oy + dy }))
    }
  }
  const onUp = () => setDrag(null)

  const objs = analysis.objects
  const byId = useMemo(() => Object.fromEntries(objs.map((o) => [o.id, o])), [objs])
  const hoverObj = hover ? byId[hover] : null
  const unit = analysis.summary.unit

  // barra de escala
  let scale = null
  if (analysis.calibrated && analysis.nm_per_px) {
    const nmPerScreenPx = analysis.nm_per_px / tf.k
    const len = niceLen(nmPerScreenPx * 110)
    scale = { px: len / nmPerScreenPx, label: fmtLen(len, 'nm') }
  }

  const imgs = analysis.images
  const shown = objs.filter((o) => o.polygon.length > 2 && (!layers.onlyAnom || o.is_anomaly))

  return (
    <div className="card viewer-card">
      <div className="viewer-tools">
        <b style={{ fontSize: 12, color: 'var(--muted)' }}>{t('layers').toUpperCase()}</b>
        <label className="check"><input type="checkbox" checked={layers.seg} onChange={(e) => set({ seg: e.target.checked })} />{t('segmentation')}</label>
        {layers.seg && <input type="range" min="0.1" max="1" step="0.05" value={layers.segOp} onChange={(e) => set({ segOp: +e.target.value })} title={t('opacity')} />}
        <label className="check"><input type="checkbox" checked={layers.heat} onChange={(e) => set({ heat: e.target.checked })} />{t('heatmap')}</label>
        {layers.heat && <input type="range" min="0.1" max="1" step="0.05" value={layers.heatOp} onChange={(e) => set({ heatOp: +e.target.value })} title={t('opacity')} />}
        <label className="check"><input type="checkbox" checked={layers.contours} onChange={(e) => set({ contours: e.target.checked })} />{t('contours')}</label>
        <label className="check"><input type="checkbox" checked={layers.onlyAnom} onChange={(e) => set({ onlyAnom: e.target.checked })} />{t('onlyAnom')}</label>
        <label className="check"><input type="checkbox" checked={layers.regions} onChange={(e) => set({ regions: e.target.checked })} />{t('regions')}</label>
        <button className="btn small" onClick={fit}>{t('fit')}</button>
      </div>
      <div
        ref={stageRef}
        className={`stage ${drag ? 'dragging' : ''}`}
        onPointerDown={onDown}
        onPointerMove={onMove}
        onPointerUp={onUp}
        onPointerLeave={() => { setDrag(null); setHover(null) }}
      >
        <div className="canvas" style={{ width: W, height: H, transform: `translate(${tf.x}px, ${tf.y}px) scale(${tf.k})` }}>
          <img src={imgs.original} width={W} height={H} alt="original" draggable={false} />
          {layers.seg && <img src={imgs.segmentation} width={W} height={H} alt="seg" style={{ opacity: layers.segOp }} draggable={false} />}
          {layers.heat && <img src={imgs.anomaly} width={W} height={H} alt="heat" style={{ opacity: layers.heatOp }} draggable={false} />}
          <svg width={W} height={H} viewBox={`0 0 ${W} ${H}`}>
            {layers.contours && shown.map((o) => (
              <polygon
                key={o.id}
                points={o.polygon.map((p) => p.join(',')).join(' ')}
                className={`${o.is_anomaly ? 'anom' : ''} ${o.id === selectedId ? 'sel' : ''}`}
                onPointerEnter={() => setHover(o.id)}
                onPointerLeave={() => setHover(null)}
                onClick={() => { if (!movedRef.current) onSelect(o.id) }}
              />
            ))}
            {layers.regions && analysis.anomaly_regions.map((r) => (
              <g key={r.id}>
                <rect className="region" x={r.bbox[0]} y={r.bbox[1]} width={r.bbox[2] - r.bbox[0]} height={r.bbox[3] - r.bbox[1]} />
                <text x={r.bbox[0] + 4} y={r.bbox[1] + 16}>#{r.id}</text>
              </g>
            ))}
          </svg>
        </div>
        {hoverObj && (
          <div className="tooltip" style={{ left: mouse.x + 14, top: mouse.y + 14 }}>
            <b>#{hoverObj.id}</b> ⌀ {fmtLen(hoverObj.eq_diameter, unit)}<br />
            {t('circ')} {hoverObj.circularity.toFixed(2)} · AR {hoverObj.aspect_ratio.toFixed(2)}<br />
            {hoverObj.is_anomaly ? <span style={{ color: 'var(--red)' }}>⚠ {hoverObj.reasons.join(', ')}</span> : `score ${hoverObj.anomaly_score}`}
          </div>
        )}
        {scale && (
          <div className="scalebar"><i style={{ width: scale.px }} />{scale.label}</div>
        )}
        <div className="hint">scroll = zoom · drag = pan · click = select</div>
        {busy && <div className="scan">{t('analyzing')}</div>}
      </div>
    </div>
  )
}
