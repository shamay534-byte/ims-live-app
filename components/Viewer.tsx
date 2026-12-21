'use client';
import dynamic from 'next/dynamic';
import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  LEVELS, MODELS, PARAMS, modelLevels, paramById, paramLevels, unitFor,
  type LevelId, type ModelId, type ParamId,
} from '@/lib/catalog';
import { cssGradient } from '@/lib/colors';
import { loadManifest, loadRuns, type Manifest, type RunInfo } from '@/lib/ecmwf';
import { parseRun, runLabel } from '@/lib/time';
import { CITIES } from '@/lib/cities';
import { Icon } from './Icons';
import { Timeline, type Tick } from './Timeline';
import type { Pick } from './EcmwfMap';

const EcmwfMap = dynamic(() => import('./EcmwfMap'), { ssr: false });

const DEFAULT_PICK: Pick = { lon: 34.78, lat: 32.08, name: 'תל אביב' };
const KNOWN_MODELS: ModelId[] = ['ecmwf', 'icon', 'cosmo'];

// Manifests are cached by model + selected run (undefined run = the model's latest).
const manKey = (m: ModelId, run?: string) => `${m}:${run ?? '_latest'}`;

// A deployment can restrict which models ship. The single-page artifact drops ECMWF so the two
// IMS models fit at hourly resolution; it sets window.__APP_MODELS__ in index.html. Default: all.
const APP_MODELS: ModelId[] = (() => {
  if (typeof window !== 'undefined') {
    const m = (window as unknown as { __APP_MODELS__?: unknown }).__APP_MODELS__;
    if (Array.isArray(m)) {
      const f = m.filter((x): x is ModelId => KNOWN_MODELS.includes(x as ModelId));
      if (f.length) return f;
    }
  }
  return KNOWN_MODELS;
})();

function nearest(ticks: Tick[], ms: number) {
  let best = 0;
  ticks.forEach((t, i) => {
    if (Math.abs(t.ms - ms) < Math.abs(ticks[best].ms - ms)) best = i;
  });
  return best;
}

function readHash() {
  if (typeof window === 'undefined') return {} as Record<string, string>;
  return Object.fromEntries(new URLSearchParams(window.location.hash.slice(1)));
}

export default function Viewer() {
  const [model, setModel] = useState<ModelId>(APP_MODELS[0]);
  const [param, setParam] = useState<ParamId>('temp');
  const [level, setLevel] = useState<LevelId>('sfc');
  const [idx, setIdx] = useState(0);
  const [particles, setParticles] = useState(true);
  const [isolines, setIsolines] = useState(true);
  const [playing, setPlaying] = useState(false);
  const [pick, setPick] = useState<Pick>(DEFAULT_PICK);
  const [loading, setLoading] = useState(false);
  const [mapError, setMapError] = useState<string | null>(null);
  const [mans, setMans] = useState<Record<string, Manifest>>({});
  const [errs, setErrs] = useState<Record<ModelId, string | null>>({ ecmwf: null, icon: null, cosmo: null });
  const [runs, setRuns] = useState<Record<ModelId, RunInfo[] | null>>({ ecmwf: null, icon: null, cosmo: null });
  const [runSel, setRunSel] = useState<Partial<Record<ModelId, string>>>({});
  const [query, setQuery] = useState('');
  const pendingLead = useRef<number | null>(null);
  const hashTimer = useRef<number | null>(null);

  // Restore the view from the URL hash after mount (keeps server and client render identical)
  useEffect(() => {
    const h = readHash();
    const m = MODELS.find((x) => x.id === h.m && APP_MODELS.includes(x.id))?.id;
    if (m) setModel(m);
    const pp = PARAMS.find((x) => x.id === h.p)?.id;
    if (pp) setParam(pp);
    const ll = LEVELS.find((x) => x.id === h.l)?.id;
    if (ll) setLevel(ll);
    if (h.t) pendingLead.current = Number(h.t);
  }, []);

  // Load every model's latest manifest + run list up front so switching is instant.
  useEffect(() => {
    APP_MODELS.forEach((m) => {
      loadManifest(m)
        .then((mf) => setMans((s) => ({ ...s, [manKey(m)]: mf })))
        .catch((e) => setErrs((s) => ({ ...s, [m]: String(e.message || e) })));
      loadRuns(m).then((r) => r && setRuns((s) => ({ ...s, [m]: r })));
    });
  }, []);

  // Load a specific (older) run's manifest on demand when it is selected.
  const selRun = runSel[model];
  useEffect(() => {
    if (!selRun || mans[manKey(model, selRun)]) return;
    loadManifest(model, selRun)
      .then((mf) => setMans((s) => ({ ...s, [manKey(model, selRun)]: mf })))
      .catch((e) => setErrs((s) => ({ ...s, [model]: String(e.message || e) })));
  }, [model, selRun, mans]);

  // Stay live without a manual reload: re-check each model's latest manifest + run list on a
  // timer and whenever the tab regains focus, and commit to state only when something actually
  // changed. This picks up a brand-new run, and an existing run that grew (ECMWF extending its
  // range, ICON/COSMO gaining fields), for anyone with the page already open. The many polls
  // that find nothing new are no-ops, so the map never redraws needlessly.
  useEffect(() => {
    let stop = false;
    const unchanged = (a: Manifest | undefined, b: Manifest) =>
      !!a && a.runId === b.runId && a.generated === b.generated &&
      a.steps.length === b.steps.length &&
      Object.keys(a.fields).length === Object.keys(b.fields).length;
    const refresh = () => {
      APP_MODELS.forEach((m) => {
        loadManifest(m)
          .then((mf) => !stop && setMans((s) => (unchanged(s[manKey(m)], mf) ? s : { ...s, [manKey(m)]: mf })))
          .catch(() => {/* transient; next tick retries */});
        loadRuns(m)
          .then((r) => {
            if (stop || !r) return;
            setRuns((s) => {
              const cur = s[m];
              if (cur && cur.length === r.length && cur[0]?.runId === r[0]?.runId) return s;
              return { ...s, [m]: r };
            });
          })
          .catch(() => {});
      });
    };
    const id = window.setInterval(refresh, 120_000);
    const onVis = () => document.visibilityState === 'visible' && refresh();
    document.addEventListener('visibilitychange', onVis);
    window.addEventListener('focus', refresh);
    return () => {
      stop = true;
      window.clearInterval(id);
      document.removeEventListener('visibilitychange', onVis);
      window.removeEventListener('focus', refresh);
    };
  }, []);

  // Active manifest: the selected run if loaded, otherwise the model's latest.
  const man = mans[manKey(model, selRun)] ?? mans[manKey(model)] ?? null;
  const p = paramById(param);
  const avail = useMemo<LevelId[]>(() => (man ? modelLevels(man.levels) : ['sfc']), [man]);
  const lvlOptions = useMemo(() => paramLevels(p, avail), [p, avail]);
  const lvl: LevelId = lvlOptions.includes(level) ? level : lvlOptions[0] ?? 'sfc';

  const ticks: Tick[] = useMemo(() => {
    if (!man) return [];
    const r = parseRun(man.run);
    return man.steps.map((s) => ({ ms: r + s * 3600e3, lead: s }));
  }, [man]);

  const curIdx = Math.min(idx, Math.max(0, ticks.length - 1));

  // Restore lead from the URL once the ticks are known
  useEffect(() => {
    if (pendingLead.current == null || !ticks.length) return;
    const i = ticks.findIndex((t) => t.lead === pendingLead.current);
    if (i >= 0) setIdx(i);
    pendingLead.current = null;
  }, [ticks]);

  // Keep the URL hash in sync (shareable links). DEBOUNCED: iOS WebKit throws a SecurityError
  // after ~100 history.replaceState() calls per 10s. Scrubbing the timeline fast changes curIdx
  // dozens of times a second, so a per-change call blew past that limit and crashed the app
  // (the exception escaped to the error boundary). We now write the hash only once the view has
  // settled for ~400ms, which keeps us far under the limit while playback (≥500ms/step) and a
  // settled scrub still update the shareable URL. The hash is a convenience, never essential.
  useEffect(() => {
    const update = () => {
      const q = new URLSearchParams({ m: model, p: param, l: lvl });
      if (ticks[curIdx]) q.set('t', String(ticks[curIdx].lead));
      try {
        history.replaceState(null, '', `#${q.toString()}`);
      } catch {
        /* sandboxed frames refuse, or the rate limit was still hit — ignore, it's cosmetic */
      }
    };
    if (hashTimer.current != null) clearTimeout(hashTimer.current);
    hashTimer.current = window.setTimeout(update, 400);
    return () => {
      if (hashTimer.current != null) clearTimeout(hashTimer.current);
    };
  }, [model, param, lvl, curIdx, ticks]);

  // ---- model switching keeps the valid time ---------------------------------------------
  const switchModel = (m: ModelId) => {
    if (m === model) return;
    const ms = ticks[curIdx]?.ms;
    const nm = mans[manKey(m, runSel[m])] ?? mans[manKey(m)];
    if (ms != null && nm) {
      const r = parseRun(nm.run);
      const nt = nm.steps.map((s) => ({ ms: r + s * 3600e3, lead: s }));
      if (nt.length) setIdx(nearest(nt, ms));
    }
    setModel(m);
  };

  // ---- animation ------------------------------------------------------------------------
  useEffect(() => {
    if (!playing || ticks.length < 2) return;
    const t = setInterval(() => setIdx((i) => (i + 1) % ticks.length), model === 'ecmwf' ? 650 : 500);
    return () => clearInterval(t);
  }, [playing, ticks.length, model]);

  // keyboard: arrows step, space plays
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement)?.tagName;
      if (tag === 'INPUT' || tag === 'SELECT' || tag === 'TEXTAREA') return;
      if (e.key === 'ArrowRight') setIdx((i) => Math.min(ticks.length - 1, i + 1));
      else if (e.key === 'ArrowLeft') setIdx((i) => Math.max(0, i - 1));
      else if (e.key === ' ') setPlaying((x) => !x);
      else return;
      e.preventDefault();
      if (e.key !== ' ') setPlaying(false);
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [ticks.length]);

  // ---- legend ---------------------------------------------------------------------------
  const srcField = (() => {
    const s = p.source(lvl);
    return s.kind === 'scalar' ? s.field : s.u;
  })();
  const fmeta = man?.fields[srcField];
  const range: [number, number] | undefined = fmeta?.min != null ? [fmeta.min!, fmeta.max!] : undefined;
  const scale = useMemo(() => p.scale(lvl, range), [p, lvl, range?.[0], range?.[1]]); // eslint-disable-line react-hooks/exhaustive-deps

  const onSearch = (name: string) => {
    setQuery(name);
    const c = CITIES.find((x) => x.name === name.trim());
    if (c) {
      setPick({ lon: c.lon, lat: c.lat, name: c.name });
      setQuery('');
    }
  };

  const runText = man ? runLabel(parseRun(man.run)) : '—';
  const modelInfo = man
    ? { src: man.source, res: `${man.resolution} · עד ${man.steps[man.steps.length - 1]} ש׳` }
    : { src: '', res: '' };
  const surfaceOnly = avail.length === 1;

  return (
    <div className="app" dir="rtl">
      {/* -------- map area -------- */}
      {man ? (
        <EcmwfMap
          manifest={man}
          model={model}
          param={p}
          level={lvl}
          step={curIdx}
          scale={scale}
          particles={particles}
          isolines={isolines}
          pick={pick}
          onPick={setPick}
          onLoading={setLoading}
          onError={setMapError}
        />
      ) : (
        <div className="empty">
          {errs[model] ? (
            <>
              <b>אין עדיין נתונים עבור {MODELS.find((x) => x.id === model)?.label}</b>
              <span>
                הרצת הנתונים: <code>{model === 'ecmwf' ? 'npm run data:ecmwf' : 'npm run data:ims'}</code>
              </span>
            </>
          ) : (
            <span>טוען נתונים…</span>
          )}
        </div>
      )}

      {/* -------- top bar -------- */}
      <header className="topbar">
        <div className="tb-group">
          <div className="brand glass">
            <span className="brand-icon"><Icon name="logo" size={24} /></span>
            <span className="brand-name">מפות מודלים</span>
          </div>
          <div className="models glass" role="group" aria-label="בחירת מודל">
            {APP_MODELS.map((id) => MODELS.find((m) => m.id === id))
              .filter((m): m is (typeof MODELS)[number] => !!m)
              .map((m) => (
              <button key={m.id} className={`mdl${model === m.id ? ' on' : ''}`} onClick={() => switchModel(m.id)} aria-pressed={model === m.id}>
                <b>{m.label}</b>
                <span>{m.sub}</span>
              </button>
            ))}
          </div>
        </div>
        <div className="tb-group">
          <label className="sr-only" htmlFor="place">חיפוש יישוב</label>
          <input
            id="place"
            className="search"
            list="cities"
            placeholder="חיפוש יישוב…"
            value={query}
            onChange={(e) => onSearch(e.target.value)}
          />
          <datalist id="cities">
            {CITIES.map((c) => <option key={c.name} value={c.name} />)}
          </datalist>
          {(() => {
            const rl = runs[model];
            if (rl && rl.length > 1) {
              const cur = runSel[model] ?? rl[0].runId;
              return (
                <label className="run glass run-pick">
                  <span>ריצה</span>
                  <select
                    aria-label="בחירת ריצה"
                    value={cur}
                    onChange={(e) => {
                      const v = e.target.value;
                      setPlaying(false);
                      setRunSel((s) => ({ ...s, [model]: v === rl[0].runId ? undefined : v }));
                    }}
                  >
                    {rl.map((r, i) => (
                      <option key={r.runId} value={r.runId}>
                        {runLabel(parseRun(r.run))}{i === 0 ? ' · אחרונה' : ''}
                      </option>
                    ))}
                  </select>
                </label>
              );
            }
            return (
              <div className="run glass">
                <span>ריצה</span>
                <b>{runText}</b>
              </div>
            );
          })()}
        </div>
      </header>

      {/* -------- dock: params, levels, legend, timeline -------- */}
      <div className="dock">
        <nav className="params glass" aria-label="פרמטר">
          <span className="caption">פרמטר</span>
          <div className="param-list">
            {PARAMS.map((x) => (
              <button key={x.id} className={`prm${param === x.id ? ' on' : ''}`} onClick={() => setParam(x.id)} aria-pressed={param === x.id}>
                <Icon name={x.icon} />
                <span className="lbl-long">{x.label}</span>
                <span className="lbl-short">{x.short}</span>
              </button>
            ))}
          </div>
          <div className="rail-extra">
            <label className="toggle"><input type="checkbox" checked={particles} onChange={(e) => setParticles(e.target.checked)} />חלקיקי רוח</label>
            <label className="toggle"><input type="checkbox" checked={isolines} onChange={(e) => setIsolines(e.target.checked)} />איזולינים (שווה־ערך)</label>
            <div className="source">
              <span className="caption">מקור הנתונים</span>
              <b>{modelInfo.src}</b>
              <span>{modelInfo.res}</span>
            </div>
          </div>
        </nav>

        <div className="levels glass" role="group" aria-label="גובה">
          <span className="caption">גובה (hPa)</span>
          {LEVELS.map((l) => {
            const ok = p.levels.includes(l.id) && avail.includes(l.id);
            return (
              <button
                key={l.id}
                className={`lvl${lvl === l.id ? ' on' : ''}${ok ? '' : ' off'}`}
                disabled={!ok}
                onClick={() => setLevel(l.id)}
                aria-pressed={lvl === l.id}
              >
                {l.label}
              </button>
            );
          })}
        </div>

        <div className="legend glass">
          <div className="legend-head">
            <span>{p.label} · {p.levelTitle(lvl)}</span>
            <span className="muted">{unitFor(p, lvl)}</span>
          </div>
          <div className="legend-bar" style={{ background: cssGradient(scale) }} />
          <div className="legend-ticks" dir="ltr">
            {scale.ticks.map((t) => <span key={t}>{t}</span>)}
          </div>
          {surfaceOnly && <span className="note">מודל זה זמין בפני השטח בלבד</span>}
          {!surfaceOnly && p.levels.length === 1 && <span className="note">פרמטר זה מוצג בפני השטח בלבד</span>}
        </div>

        <Timeline ticks={ticks} index={curIdx} onChange={(i) => { setPlaying(false); setIdx(i); }} playing={playing} onTogglePlay={() => setPlaying((x) => !x)} />
      </div>

      {(loading || mapError) && (
        <div className={`status${mapError ? ' err' : ''}`} role="status">{mapError ? `שגיאה בטעינת נתונים: ${mapError}` : 'טוען שכבה…'}</div>
      )}
    </div>
  );
}
