import { useEffect, useState } from 'react'
import { api } from '../api.js'
import { fmtLen } from '../i18n.js'

const ROWS = [
  ['count', 'objects', (a) => a.summary.count, false],
  ['diam', 'diameter', (a) => a.summary.diameter_mean, true],
  ['pdi', 'pdi', (a) => a.summary.pdi, false],
  ['cov', 'coverage', (a) => a.summary.coverage * 100, false],
  ['circ', 'circ', (a) => a.summary.circularity_mean, false],
  ['anom', 'anomalies', (a) => a.anomaly_summary.n_objects + a.anomaly_summary.n_regions, false],
  ['qual', 'quality', (a) => a.quality.score, false],
  ['focus', 'focus', (a) => a.quality.focus_score, false],
  ['snr', null, (a) => a.quality.snr_db, false],
]

export default function Compare({ history, t }) {
  const [ida, setIda] = useState('')
  const [idb, setIdb] = useState('')
  const [A, setA] = useState(null)
  const [B, setB] = useState(null)

  useEffect(() => {
    if (history.length >= 2 && !ida) { setIda(history[1].id); setIdb(history[0].id) }
  }, [history]) // eslint-disable-line
  useEffect(() => { if (ida) api.get(ida).then(setA).catch(() => setA(null)) }, [ida])
  useEffect(() => { if (idb) api.get(idb).then(setB).catch(() => setB(null)) }, [idb])

  const opts = history.map((h) => <option key={h.id} value={h.id}>{h.filename} · {h.n_objects} obj · {h.created_at}</option>)
  const fmt = (len, v, a) => (v == null ? '—' : len ? fmtLen(v, a.summary.unit) : typeof v === 'number' ? +v.toFixed(3) : v)
  return (
    <div>
      <div className="grid2" style={{ gridTemplateColumns: '1fr 1fr' }}>
        <div className="field"><label>{t('chooseA')}</label><select value={ida} onChange={(e) => setIda(e.target.value)}><option value="" />{opts}</select></div>
        <div className="field"><label>{t('chooseB')}</label><select value={idb} onChange={(e) => setIdb(e.target.value)}><option value="" />{opts}</select></div>
      </div>
      {A && B && (
        <>
          <div className="card">
            <table className="t">
              <thead><tr><th>{t('metric')}</th><th>A</th><th>B</th><th>{t('delta')} (B−A)</th></tr></thead>
              <tbody>
                {ROWS.map(([key, label, fn, len]) => {
                  const va = fn(A), vb = fn(B)
                  const d = va != null && vb != null ? vb - va : null
                  return (
                    <tr key={key}>
                      <td>{label ? t(label) : 'SNR (dB)'}</td>
                      <td>{fmt(len, va, A)}</td><td>{fmt(len, vb, B)}</td>
                      <td className={d == null ? '' : d >= 0 ? 'up' : 'down'}>{d == null ? '—' : `${d >= 0 ? '+' : ''}${len ? fmtLen(d, A.summary.unit) : d.toFixed(3)}`}</td>
                    </tr>
                  )
                })}
              </tbody>
            </table>
          </div>
          <div className="cmp-grid">
            <img src={A.images.overlay} alt="A" />
            <img src={B.images.overlay} alt="B" />
          </div>
        </>
      )}
    </div>
  )
}
