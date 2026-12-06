import { useRef, useState } from 'react'

export function Logo() {
  return (
    <svg width="38" height="38" viewBox="0 0 64 64">
      <defs>
        <linearGradient id="lg" x1="0" y1="0" x2="1" y2="1">
          <stop offset="0" stopColor="#22d3ee" />
          <stop offset="1" stopColor="#a78bfa" />
        </linearGradient>
      </defs>
      <rect width="64" height="64" rx="14" fill="#0b1020" stroke="#243056" />
      <circle cx="32" cy="30" r="14" fill="none" stroke="url(#lg)" strokeWidth="4" />
      <circle cx="32" cy="30" r="5" fill="#f472b6" />
      <path d="M32 44v8M22 52h20" stroke="url(#lg)" strokeWidth="4" strokeLinecap="round" />
    </svg>
  )
}

function Slider({ label, value, min, max, step, onChange }) {
  return (
    <div className="field">
      <label>{label}<b>{value}</b></label>
      <input type="range" min={min} max={max} step={step} value={value} onChange={(e) => onChange(+e.target.value)} />
    </div>
  )
}

export default function Sidebar({ t, health, params, setParams, onFile, onDemo, onApply, hasAnalysis, history, currentId, onPick, onDelete, busy }) {
  const inputRef = useRef(null)
  const [drag, setDrag] = useState(false)
  const [open, setOpen] = useState(true)
  const p = (patch) => setParams((cur) => ({ ...cur, ...patch }))

  return (
    <aside className="sidebar">
      <div className="brand">
        <Logo />
        <div><h1>{t('appName')}</h1><small>{t('tagline')}</small></div>
      </div>
      <div className="badges">
        <span className={`badge ${health?.claude ? 'on' : ''}`}>{health?.claude ? t('claudeOn') : t('claudeOff')}</span>
        <span className={`badge ${health?.unet_weights ? 'on' : ''}`}>{health?.unet_weights ? t('unetOn') : t('unetOff')}</span>
      </div>

      <div
        className={`dropzone ${drag ? 'drag' : ''}`}
        onClick={() => inputRef.current?.click()}
        onDragOver={(e) => { e.preventDefault(); setDrag(true) }}
        onDragLeave={() => setDrag(false)}
        onDrop={(e) => { e.preventDefault(); setDrag(false); const f = e.dataTransfer.files?.[0]; if (f) onFile(f) }}
      >
        <b>⬆ {t('upload')}</b>
        <span>{t('uploadHint')}</span>
        <input ref={inputRef} type="file" hidden accept=".png,.jpg,.jpeg,.tif,.tiff,.bmp,image/*" onChange={(e) => { const f = e.target.files?.[0]; if (f) onFile(f); e.target.value = '' }} />
      </div>

      <div>
        <div className="section-title">{t('demos')}</div>
        <div className="stack">
          {['nanoparticles', 'cells', 'lattice'].map((k, i) => (
            <button key={k} className="btn" disabled={busy} onClick={() => onDemo(k, i + 1)}>🔬 {t(k)}</button>
          ))}
        </div>
      </div>

      <div className="card" style={{ padding: 12 }}>
        <div className="row between" style={{ cursor: 'pointer' }} onClick={() => setOpen(!open)}>
          <h3 style={{ margin: 0 }}>{t('params')}</h3><span>{open ? '▾' : '▸'}</span>
        </div>
        {open && (
          <div style={{ marginTop: 10 }}>
            <div className="field"><label>{t('method')}</label>
              <select value={params.method} onChange={(e) => p({ method: e.target.value })}>
                <option value="classical">Classical (CLAHE + watershed)</option>
                <option value="unet">U-Net (PyTorch)</option>
              </select>
            </div>
            <div className="field"><label>{t('threshold')}</label>
              <select value={params.threshold} onChange={(e) => p({ threshold: e.target.value })}>
                <option value="otsu">Otsu</option><option value="adaptive">Adaptive</option><option value="triangle">Triangle</option>
              </select>
            </div>
            <div className="field"><label>{t('polarity')}</label>
              <select value={params.polarity} onChange={(e) => p({ polarity: e.target.value })}>
                <option value="auto">{t('auto')}</option><option value="bright">{t('bright')}</option><option value="dark">{t('dark')}</option>
              </select>
            </div>
            <Slider label={t('minArea')} value={params.min_area} min={5} max={600} step={5} onChange={(v) => p({ min_area: v })} />
            <Slider label={t('smooth')} value={params.smooth} min={0} max={4} step={0.1} onChange={(v) => p({ smooth: v })} />
            <label className="check"><input type="checkbox" checked={params.split_touching} onChange={(e) => p({ split_touching: e.target.checked })} />{t('split')}</label>
            {params.split_touching && <Slider label={t('splitSens')} value={params.split_sensitivity} min={0.05} max={0.6} step={0.05} onChange={(v) => p({ split_sensitivity: v })} />}
            <label className="check"><input type="checkbox" checked={params.flatten_background} onChange={(e) => p({ flatten_background: e.target.checked })} />{t('flatten')}</label>
            <div className="field"><label>{t('nm')}</label>
              <input type="number" min="0" step="any" value={params.nm_per_px} placeholder="p.ej. 4.0" onChange={(e) => p({ nm_per_px: e.target.value })} />
            </div>
            <Slider label={t('anomSens')} value={params.anomaly_sensitivity} min={0.3} max={3} step={0.1} onChange={(v) => p({ anomaly_sensitivity: v })} />
            <Slider label={t('anomThr')} value={params.anomaly_threshold} min={2} max={6} step={0.1} onChange={(v) => p({ anomaly_threshold: v })} />
            <button className="btn primary" style={{ width: '100%' }} disabled={busy || !hasAnalysis} onClick={onApply}>{t('apply')}</button>
          </div>
        )}
      </div>

      <div>
        <div className="section-title">{t('history')} · {history.length}</div>
        {history.length === 0 && <div style={{ color: 'var(--muted)', fontSize: 12 }}>{t('empty')}</div>}
        {history.map((h) => (
          <div key={h.id} className={`hist-item ${h.id === currentId ? 'active' : ''}`} onClick={() => onPick(h.id)}>
            <img src={`/files/${h.id}/original.png`} alt="" loading="lazy" />
            <div className="meta">
              <b title={h.filename}>{h.filename}</b>
              <span>{h.n_objects} {t('objectsCount')} · Q{Math.round(h.quality)}</span>
            </div>
            <button className="x" title="delete" onClick={(e) => { e.stopPropagation(); onDelete(h.id) }}>×</button>
          </div>
        ))}
      </div>
    </aside>
  )
}
