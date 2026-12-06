import { useMemo, useState } from 'react'
import { fmtLen, regionKind } from '../i18n.js'

export function MetricCards({ a, t }) {
  const s = a.summary
  const q = a.quality
  const unit = s.unit
  const items = [
    { k: t('objects'), v: s.count, sub: s.density_per_um2 != null ? `${s.density_per_um2} / µm²` : '' },
    { k: t('diameter'), v: fmtLen(s.diameter_mean, unit), sub: s.diameter_std != null ? `± ${fmtLen(s.diameter_std, unit)}` : '' },
    { k: t('coverage'), v: `${(s.coverage * 100).toFixed(1)}%`, sub: '' },
    { k: t('pdi'), v: s.pdi ?? '—', sub: s.circularity_mean != null ? `circ ${s.circularity_mean}` : '' },
    { k: t('anomalies'), v: a.anomaly_summary.n_objects + a.anomaly_summary.n_regions, sub: `${a.anomaly_summary.n_objects} obj · ${a.anomaly_summary.n_regions} reg` },
    { k: t('quality'), v: `${q.score}`, sub: `SNR ${q.snr_db} dB` },
  ]
  return (
    <div className="cards">
      {items.map((i) => (
        <div className="stat" key={i.k}>
          <span>{i.k}</span>
          <b>{i.v}</b>
          <small>{i.sub || '\u00A0'}</small>
        </div>
      ))}
    </div>
  )
}

export function Histogram({ a, t }) {
  const h = a.summary.histogram
  const unit = a.summary.unit
  if (!h || !h.counts || h.counts.length === 0) return <div className="card"><h3>{t('sizeDist')}</h3>—</div>
  const W = 420, H = 190, pad = { l: 30, r: 8, t: 8, b: 30 }
  const max = Math.max(...h.counts)
  const bw = (W - pad.l - pad.r) / h.counts.length
  const edges = h.edges
  const mean = a.summary.diameter_mean
  const xOf = (v) => pad.l + ((v - edges[0]) / (edges[edges.length - 1] - edges[0] || 1)) * (W - pad.l - pad.r)
  return (
    <div className="card">
      <h3>{t('sizeDist')}</h3>
      <svg className="hist-svg" viewBox={`0 0 ${W} ${H}`} width="100%">
        <defs>
          <linearGradient id="hg" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0" stopColor="#22d3ee" />
            <stop offset="1" stopColor="#7c3aed" />
          </linearGradient>
        </defs>
        {[0, 0.5, 1].map((f) => (
          <g key={f}>
            <line x1={pad.l} x2={W - pad.r} y1={pad.t + (H - pad.t - pad.b) * (1 - f)} y2={pad.t + (H - pad.t - pad.b) * (1 - f)} stroke="#243056" strokeDasharray="3 4" />
            <text x={pad.l - 4} y={pad.t + (H - pad.t - pad.b) * (1 - f) + 3} textAnchor="end">{Math.round(max * f)}</text>
          </g>
        ))}
        {h.counts.map((c, i) => {
          const bh = (c / max) * (H - pad.t - pad.b)
          return <rect key={i} className="bar" x={pad.l + i * bw + 1} y={H - pad.b - bh} width={Math.max(1, bw - 2)} height={bh} rx="2"><title>{`${fmtLen(edges[i], unit)} – ${fmtLen(edges[i + 1], unit)}: ${c}`}</title></rect>
        })}
        {mean != null && <line x1={xOf(mean)} x2={xOf(mean)} y1={pad.t} y2={H - pad.b} stroke="#f472b6" strokeWidth="2" strokeDasharray="5 3" />}
        <text x={pad.l} y={H - 10}>{fmtLen(edges[0], unit)}</text>
        <text x={W / 2} y={H - 10} textAnchor="middle">{fmtLen((edges[0] + edges[edges.length - 1]) / 2, unit)}</text>
        <text x={W - pad.r} y={H - 10} textAnchor="end">{fmtLen(edges[edges.length - 1], unit)}</text>
      </svg>
    </div>
  )
}

export function QualityCard({ a, t }) {
  const q = a.quality
  return (
    <div className="card">
      <h3>{t('qualityTitle')}</h3>
      <div className="row between"><b style={{ fontSize: 26, fontFamily: 'var(--mono)' }}>{q.score}<small style={{ fontSize: 12, color: 'var(--muted)' }}> /100</small></b></div>
      <div className="meter"><i style={{ width: `${q.score}%` }} /></div>
      <div className="kv">
        <span>{t('focus')}</span><b>{q.focus_score}</b>
        <span>SNR</span><b>{q.snr_db} dB</b>
        <span>{t('noise')}</span><b>{q.noise_sigma}</b>
        <span>{t('contrast')}</span><b>{q.contrast}</b>
        <span>{t('saturation')}</span><b>{(q.saturation * 100).toFixed(2)}%</b>
        <span>{t('illum')}</span><b>{q.illumination_nonuniformity}</b>
      </div>
      {q.warnings.length > 0 && (
        <ul className="warn-list">{q.warnings.map((w, i) => <li key={i} className={w.level}>{w.text}</li>)}</ul>
      )}
    </div>
  )
}

export function FFTCard({ a, t }) {
  const f = a.fft
  const unit = a.summary.unit
  return (
    <div className="card">
      <h3>{t('fftTitle')}</h3>
      <img className="fft-img" src={a.images.fft} alt="fft" />
      <div className="kv" style={{ marginTop: 10 }}>
        <span>{f.periodic ? t('periodic') : t('notPeriodic')}</span>
        <b>{f.periodic ? f.lattice : '—'}</b>
        {f.periodic && (<>
          <span>{t('spacing')}</span>
          <b>{a.calibrated && f.dominant_spacing_nm ? fmtLen(f.dominant_spacing_nm, 'nm') : `${f.dominant_spacing_px} px`}</b>
        </>)}
        <span>{t('peaks')}</span><b>{f.n_peaks}</b>
      </div>
    </div>
  )
}

export function AnomalyList({ a, t, lang, onSelect }) {
  const regs = a.anomaly_regions
  const objs = a.objects.filter((o) => o.is_anomaly).sort((x, y) => y.anomaly_score - x.anomaly_score).slice(0, 12)
  return (
    <div className="card">
      <h3>{t('anomList')}</h3>
      {regs.length === 0 && objs.length === 0 && <div style={{ color: 'var(--muted)' }}>—</div>}
      {regs.map((r) => (
        <div className="anom-item" key={`r${r.id}`}>
          <div className="row between">
            <b>#{r.id} · {regionKind(lang, r.kind)}</b>
            <span className="pill">score {r.score}</span>
          </div>
          <span style={{ color: 'var(--muted)' }}>({Math.round(r.cx)}, {Math.round(r.cy)}) · {r.area_px} px</span>
        </div>
      ))}
      {a.autonomy && a.autonomy.next_rois.length > 0 && (
        <div className="selected-box" style={{ marginBottom: 10 }}>
          <b>🎯 {t('nextRoi')}</b>
          {a.autonomy.next_rois.map((r) => (
            <div key={r.region_id} style={{ marginTop: 6, color: 'var(--muted)' }}>
              #{r.region_id} {regionKind(lang, r.kind)} → ({r.center[0]}, {r.center[1]}) · {t('zoomTo')} ×{r.suggested_zoom}{r.fov_nm ? ` · FOV ${fmtLen(r.fov_nm, 'nm')}` : ''}
            </div>
          ))}
        </div>
      )}
      {objs.map((o) => (
        <div className="anom-item" key={`o${o.id}`} style={{ cursor: 'pointer' }} onClick={() => onSelect(o.id)}>
          <div className="row between">
            <b style={{ color: 'var(--red)' }}>⚠ obj #{o.id}</b>
            <span className="pill">{o.anomaly_score}σ</span>
          </div>
          <span style={{ color: 'var(--muted)' }}>{o.reasons.join(' · ')}</span>
        </div>
      ))}
    </div>
  )
}

export function ObjectsTable({ a, t, selectedId, onSelect }) {
  const [sort, setSort] = useState({ key: 'anomaly_score', dir: -1 })
  const [onlyAnom, setOnlyAnom] = useState(false)
  const unit = a.summary.unit
  const rows = useMemo(() => {
    let r = a.objects
    if (onlyAnom) r = r.filter((o) => o.is_anomaly)
    return [...r].sort((x, y) => (x[sort.key] - y[sort.key]) * sort.dir).slice(0, 300)
  }, [a, sort, onlyAnom])
  const th = (key, label) => (
    <th onClick={() => setSort((s) => ({ key, dir: s.key === key ? -s.dir : -1 }))}>
      {label}{sort.key === key ? (sort.dir < 0 ? ' ↓' : ' ↑') : ''}
    </th>
  )
  const sel = selectedId != null ? a.objects.find((o) => o.id === selectedId) : null
  return (
    <div className="card">
      <div className="row between">
        <h3>{t('objTable')} · {a.objects.length}</h3>
        <label className="check"><input type="checkbox" checked={onlyAnom} onChange={(e) => setOnlyAnom(e.target.checked)} />{t('onlyAnomaly')}</label>
      </div>
      <div className="scroll">
        <table className="t">
          <thead><tr>{th('id', 'ID')}{th('eq_diameter', `⌀ (${unit})`)}{th('circularity', t('circ'))}{th('solidity', 'Sol.')}{th('aspect_ratio', 'AR')}{th('anomaly_score', t('score'))}</tr></thead>
          <tbody>
            {rows.map((o) => (
              <tr key={o.id} className={`${o.id === selectedId ? 'sel' : ''} ${o.is_anomaly ? 'anom' : ''}`} onClick={() => onSelect(o.id)}>
                <td>#{o.id}</td><td>{o.eq_diameter.toFixed(2)}</td><td>{o.circularity.toFixed(2)}</td>
                <td>{o.solidity.toFixed(2)}</td><td>{o.aspect_ratio.toFixed(2)}</td><td>{o.anomaly_score.toFixed(1)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {sel ? (
        <div className="selected-box">
          <b>{t('selected')} #{sel.id}</b>
          <div className="kv" style={{ marginTop: 6 }}>
            <span>⌀</span><b>{fmtLen(sel.eq_diameter, unit)}</b>
            <span>{t('area')}</span><b>{sel.area.toFixed(1)} {unit}²</b>
            <span>{t('circ')}</span><b>{sel.circularity}</b>
            <span>Solidity</span><b>{sel.solidity}</b>
            <span>Aspect ratio</span><b>{sel.aspect_ratio}</b>
            <span>{t('score')}</span><b>{sel.anomaly_score}</b>
          </div>
          {sel.reasons.length > 0 && <div style={{ color: 'var(--red)', marginTop: 6 }}>{t('reasons')}: {sel.reasons.join(' · ')}</div>}
        </div>
      ) : (
        <div style={{ color: 'var(--muted)', fontSize: 12, marginTop: 8 }}>{t('clickObj')}</div>
      )}
    </div>
  )
}
