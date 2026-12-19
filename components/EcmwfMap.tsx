'use client';
import { useEffect, useMemo, useRef, useState } from 'react';
import maplibregl, { type Map as MlMap, type LayerSpecification, type StyleSpecification } from 'maplibre-gl';
import 'maplibre-gl/dist/maplibre-gl.css';
import { fieldsFor, unitFor, type LevelId, type ModelId, type ParamDef } from '@/lib/catalog';
import {
  BASE, bounds, loadField, pointSeries, renderField, stepValues, valuesFor,
  type Field, type Manifest,
} from '@/lib/ecmwf';
import { contours, type ContourLine } from '@/lib/contours';
import { WindParticles } from '@/lib/particles';
import type { Scale } from '@/lib/colors';
import { CITIES } from '@/lib/cities';

export interface Pick {
  lon: number;
  lat: number;
  name?: string;
}

interface Props {
  manifest: Manifest;
  model: ModelId;
  param: ParamDef;
  level: LevelId;
  step: number;
  scale: Scale;
  particles: boolean;
  isolines: boolean;
  pick: Pick;
  onPick: (p: Pick) => void;
  onLoading: (b: boolean) => void;
  onError: (msg: string | null) => void;
}

const STYLE_URL = 'https://tiles.openfreemap.org/styles/dark';
const RTL_PLUGIN = 'https://unpkg.com/@mapbox/mapbox-gl-rtl-text@0.2.3/mapbox-gl-rtl-text.min.js';

const FALLBACK_CITIES = ['תל אביב', 'ירושלים', 'חיפה', 'באר שבע', 'אילת', 'טבריה', 'קריית שמונה', 'אשקלון', 'מצפה רמון'];

let rtlRequested = false;
function ensureRtl() {
  if (rtlRequested) return;
  rtlRequested = true;
  try {
    maplibregl.setRTLTextPlugin(RTL_PLUGIN, true);
  } catch {
    /* already set */
  }
}

/**
 * Take the OpenFreeMap dark style, prefer Hebrew place names and drop road clutter. The model
 * field is painted on a DOM overlay canvas (see drawField), not as a MapLibre layer.
 */
async function buildStyle(): Promise<StyleSpecification> {
  const style = (await (await fetch(STYLE_URL)).json()) as StyleSpecification;
  // Hebrew where OSM has it, otherwise a Latin name (the font stack has no Arabic glyphs)
  const hebrew = ['coalesce', ['get', 'name:he'], ['get', 'name:en'], ['get', 'name:latin'], ['get', 'name']];
  const layers: LayerSpecification[] = [];
  for (const l of style.layers) {
    if (/^(highway|road|railway|aeroway|building)/.test(l.id) && !/name/.test(l.id)) continue;
    if (l.type === 'symbol' && l.layout && 'text-field' in l.layout) {
      l.layout = { ...l.layout, 'text-field': hebrew as unknown as string };
    }
    layers.push(l);
  }
  style.layers = layers;
  return style;
}

export default function EcmwfMap(props: Props) {
  const { manifest, model, param, level, step, scale, particles, isolines, pick, onPick, onLoading, onError } = props;
  const box = useRef<HTMLDivElement>(null);
  const fieldOverlay = useRef<HTMLCanvasElement>(null);
  const isoCanvas = useRef<HTMLCanvasElement>(null);
  const windCanvas = useRef<HTMLCanvasElement>(null);
  const mapRef = useRef<MlMap | null>(null);
  const windRef = useRef<WindParticles | null>(null);
  const fieldCanvas = useRef<HTMLCanvasElement | null>(null); // offscreen source, in merc-row space
  const fieldInfo = useRef<{ opacity: number } | null>(null);  // null = nothing to paint
  const linesRef = useRef<{ lines: ContourLine[]; unit: string } | null>(null);
  const [ready, setReady] = useState(false);
  const [fields, setFields] = useState<Record<string, Field> | null>(null);
  const [bubble, setBubble] = useState<{ x: number; y: number } | null>(null);
  const [dismissed, setDismissed] = useState(false);
  // City labels for the no-tiles fallback. Rendered as our own overlay (above the field),
  // not as MapLibre markers: markers live inside the map canvas, under the field overlay,
  // so a full-domain field (ICON) washes them out.
  const [labelCities, setLabelCities] = useState<{ name: string; lon: number; lat: number }[]>([]);
  const cityEls = useRef<(HTMLDivElement | null)[]>([]);
  const grid = manifest.grid;

  const attribRef = useRef<maplibregl.AttributionControl | null>(null);

  // ---- map setup (created ONCE for the component's life) --------------------------------
  // Deliberately keyed on [] rather than the model/run: a model switch used to tear the map
  // down (map.remove()) and build a new one, which leaks a WebGL context each time. iOS
  // Safari caps the number of live WebGL contexts and kills the oldest when the cap is hit —
  // which crashed the whole app ("client-side exception") after a few model switches. The map
  // now persists; only its bounds, credit and data overlay change (see the effects below).
  useEffect(() => {
    if (!box.current) return;
    const b = bounds(grid);
    const small = window.innerWidth < 760;
    ensureRtl();
    const map = new maplibregl.Map({
      container: box.current,
      style: { version: 8, sources: {}, layers: [{ id: 'bg', type: 'background', paint: { 'background-color': '#0b1626' } }] },
      maxBounds: [[b.west - 6, b.south - 4], [b.east + 6, b.north + 4]],
      center: [35.1, 31.6],
      zoom: small ? 5.7 : 6.4,
      minZoom: 4,
      maxZoom: 11,
      attributionControl: false,
      dragRotate: false,
      pitchWithRotate: false,
    });
    map.touchZoomRotate.disableRotation();
    attribRef.current = new maplibregl.AttributionControl({ compact: true, customAttribution: manifest.source });
    map.addControl(attribRef.current, 'bottom-left');
    // If the GPU drops the WebGL context (common on mobile under memory pressure), let the
    // browser try to restore it instead of letting the exception bubble up and kill the page.
    map.getCanvas().addEventListener('webglcontextlost', (e) => e.preventDefault(), false);
    buildStyle()
      .then((st) => {
        map.setStyle(st);
        map.once('styledata', () => {
          setReady(true);
          // start with the attribution collapsed to its (i) button
          box.current?.querySelector('.maplibregl-ctrl-attrib')?.classList.remove('maplibregl-compact-show');
        });
      })
      .catch(() => {
        // Tile service unreachable: use the bundled Natural Earth lines (public/basemap.json)
        // and plain HTML labels for the main cities.
        const add = async () => {
          try {
            const bm = await (await fetch(`${BASE}/basemap.json`)).json();
            const line = (id: string, color: string, width: number, dash?: number[]) => {
              map.addSource(id, { type: 'geojson', data: bm[id] });
              map.addLayer({ id, type: 'line', source: id, paint: { 'line-color': color, 'line-width': width, ...(dash ? { 'line-dasharray': dash } : {}) } });
            };
            line('coast', 'rgba(255,255,255,0.7)', 1.1);
            line('lakes', 'rgba(255,255,255,0.6)', 0.9);
            line('borders', 'rgba(255,255,255,0.45)', 0.8, [3, 2]);
          } catch {
            /* no basemap file: field only */
          }
          setLabelCities(
            CITIES.filter((x) => FALLBACK_CITIES.includes(x.name)).map((c) => ({ name: c.name, lon: c.lon, lat: c.lat })),
          );
          setReady(true);
        };
        if (map.isStyleLoaded()) add();
        else map.once('load', add);
      });
    map.on('click', (e) => onPickRef.current({ lon: e.lngLat.lng, lat: e.lngLat.lat }));
    mapRef.current = map;
    windRef.current = windCanvas.current ? new WindParticles(windCanvas.current, map) : null;
    return () => {
      windRef.current?.destroy();
      map.remove();
      mapRef.current = null;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // ---- model/run switch: update bounds + data-source credit on the persistent map -------
  useEffect(() => {
    const map = mapRef.current;
    if (!map) return;
    const b = bounds(grid);
    map.setMaxBounds([[b.west - 6, b.south - 4], [b.east + 6, b.north + 4]]);
    if (attribRef.current) {
      try { map.removeControl(attribRef.current); } catch { /* not added yet */ }
      attribRef.current = new maplibregl.AttributionControl({ compact: true, customAttribution: manifest.source });
      map.addControl(attribRef.current, 'bottom-left');
      box.current?.querySelector('.maplibregl-ctrl-attrib')?.classList.remove('maplibregl-compact-show');
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [grid.lat0, grid.lon0, grid.nlat, grid.nlon, grid.dlat, grid.dlon, manifest.source]);

  const onPickRef = useRef(onPick);
  onPickRef.current = onPick;

  // A fresh pick (map click or search) brings the value bubble back after it was dismissed.
  useEffect(() => {
    setDismissed(false);
  }, [pick.lon, pick.lat]);

  // ---- load the fields needed for this param/level -------------------------------------
  const needed = useMemo(() => fieldsFor(param, level, particles), [param, level, particles]);
  useEffect(() => {
    let dead = false;
    onLoading(true);
    Promise.all(needed.filter((id) => manifest.fields[id]).map((id) => loadField(manifest, id, model).then((f) => [id, f] as const)))
      .then((list) => {
        if (dead) return;
        setFields(Object.fromEntries(list));
        onError(null);
      })
      .catch((e) => !dead && onError(String(e.message || e)))
      .finally(() => !dead && onLoading(false));
    return () => {
      dead = true;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [manifest, needed.join(',')]);

  const src = useMemo(() => param.source(level), [param, level]);

  // ---- draw field / contours / wind for the current step ---------------------------------
  useEffect(() => {
    const map = mapRef.current;
    if (!ready || !map || !fields) return;
    const vals = valuesFor(src, fields, step);
    if (vals) {
      if (!fieldCanvas.current) fieldCanvas.current = document.createElement('canvas');
      renderField(fieldCanvas.current, grid, vals, scale);
      fieldInfo.current = { opacity: param.opacity };
    } else {
      fieldInfo.current = null;
    }
    drawField();
    const c = param.contours?.(level);
    if (isolines && c && fields[c.field]) {
      linesRef.current = { lines: contours(grid, stepValues(fields[c.field], step), c.step), unit: c.unit };
    } else linesRef.current = null;
    drawIso();

    const w = windRef.current;
    const uId = level === 'sfc' ? 'u10' : `u_${level}`;
    const vId = level === 'sfc' ? 'v10' : `v_${level}`;
    if (w && particles && fields[uId] && fields[vId]) {
      w.setWind(grid, stepValues(fields[uId], step), stepValues(fields[vId], step));
      w.start();
    } else w?.stop();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [ready, fields, step, src, scale, isolines, particles]);

  // ---- field overlay (blit the merc-row field canvas, reprojected while the map moves) --
  // Drawn on a plain 2D canvas rather than a MapLibre raster/image layer: the sandboxed
  // artifact viewer's CSP blocks the data: URL an image source needs, and canvas sources
  // don't paint reliably there either. The field canvas is laid out in longitude × Web-
  // Mercator-row space, and the map is north-up Web-Mercator, so placing it is one scaled
  // drawImage between the projected NW and SE corners — an exact warp.
  const drawField = () => {
    const map = mapRef.current;
    const cv = fieldOverlay.current;
    const fc = fieldCanvas.current;
    if (!map || !cv) return;
    const dpr = window.devicePixelRatio || 1;
    const mc = map.getCanvas();
    const W = Math.round(mc.clientWidth * dpr);
    const H = Math.round(mc.clientHeight * dpr);
    if (cv.width !== W || cv.height !== H) {
      cv.width = W;
      cv.height = H;
      cv.style.width = `${mc.clientWidth}px`;
      cv.style.height = `${mc.clientHeight}px`;
    }
    const ctx = cv.getContext('2d')!;
    ctx.clearRect(0, 0, W, H);
    const info = fieldInfo.current;
    if (!info || !fc || fc.width < 2) return;
    const { west, east, north, south } = bounds(grid);
    const nw = map.project([west, north]);
    const se = map.project([east, south]);
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = 'high';
    ctx.globalAlpha = info.opacity;
    ctx.drawImage(fc, nw.x * dpr, nw.y * dpr, (se.x - nw.x) * dpr, (se.y - nw.y) * dpr);
    ctx.globalAlpha = 1;
  };

  // ---- isolines canvas (redrawn while the map moves) -----------------------------------
  const drawIso = () => {
    const map = mapRef.current;
    const cv = isoCanvas.current;
    if (!map || !cv) return;
    const dpr = window.devicePixelRatio || 1;
    const mc = map.getCanvas();
    const W = Math.round(mc.clientWidth * dpr);
    const H = Math.round(mc.clientHeight * dpr);
    if (cv.width !== W || cv.height !== H) {
      cv.width = W;
      cv.height = H;
      cv.style.width = `${mc.clientWidth}px`;
      cv.style.height = `${mc.clientHeight}px`;
    }
    const ctx = cv.getContext('2d')!;
    ctx.clearRect(0, 0, W, H);
    const data = linesRef.current;
    if (!data) return;
    ctx.lineWidth = 1.5 * dpr;
    ctx.strokeStyle = 'rgba(255,255,255,0.85)';
    ctx.beginPath();
    const labels: { x: number; y: number; t: string }[] = [];
    for (const ln of data.lines) {
      const s = ln.segs;
      let n = 0;
      for (let i = 0; i < s.length; i += 4) {
        const a = map.project([s[i], s[i + 1]]);
        const b = map.project([s[i + 2], s[i + 3]]);
        ctx.moveTo(a.x * dpr, a.y * dpr);
        ctx.lineTo(b.x * dpr, b.y * dpr);
        if (n++ % 70 === 35) {
          const x = (a.x + b.x) / 2;
          const y = (a.y + b.y) / 2;
          if (x > 20 && y > 20 && x < mc.clientWidth - 20 && y < mc.clientHeight - 20 &&
            labels.every((l) => Math.hypot(l.x - x, l.y - y) > 90)) {
            labels.push({ x, y, t: String(Math.round(ln.level)) });
          }
        }
      }
    }
    ctx.stroke();
    ctx.font = `600 ${11 * dpr}px Rubik, system-ui, sans-serif`;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    for (const l of labels) {
      ctx.lineWidth = 3.5 * dpr;
      ctx.strokeStyle = 'rgba(5,10,20,0.85)';
      ctx.strokeText(l.t, l.x * dpr, l.y * dpr);
      ctx.fillStyle = '#ffffff';
      ctx.fillText(l.t, l.x * dpr, l.y * dpr);
    }
  };

  // ---- position the fallback city labels (our overlay, above the field) ----------------
  const placeCities = () => {
    const map = mapRef.current;
    if (!map) return;
    const mc = map.getCanvas();
    const w = mc.clientWidth;
    const h = mc.clientHeight;
    labelCities.forEach((c, i) => {
      const el = cityEls.current[i];
      if (!el) return;
      const p = map.project([c.lon, c.lat]);
      const vis = p.x > -60 && p.y > -20 && p.x < w + 10 && p.y < h + 20;
      el.style.display = vis ? '' : 'none';
      el.style.transform = `translate(${p.x}px, ${p.y}px) translateY(-50%)`;
    });
  };

  // ---- keep overlays + picker bubble in place while panning / zooming -----------------
  useEffect(() => {
    const map = mapRef.current;
    if (!ready || !map) return;
    const place = () => {
      const p = map.project([pick.lon, pick.lat]);
      setBubble({ x: p.x, y: p.y });
    };
    // Sync the field + isolines on every painted frame ('render'), not just on 'move':
    // during an animated zoom/pan 'move' can trail the rendered frames, which makes the
    // overlay drift off the base map. 'render' only fires while MapLibre is actually
    // repainting, so when the map is idle this costs nothing.
    const sync = () => {
      drawField();
      drawIso();
      placeCities();
    };
    const onResize = () => {
      sync();
      place();
    };
    place();
    sync();
    map.on('render', sync);
    map.on('move', place);
    map.on('resize', onResize);
    return () => {
      map.off('render', sync);
      map.off('move', place);
      map.off('resize', onResize);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [ready, pick.lon, pick.lat, labelCities]);

  // ---- picker value + sparkline --------------------------------------------------------
  const series = useMemo(
    () => (fields ? pointSeries(src, fields, grid, pick.lon, pick.lat) : []),
    [fields, src, grid, pick.lon, pick.lat],
  );
  const value = series[step];
  const unit = unitFor(param, level);
  const fmt = (v: number) =>
    Number.isFinite(v) ? (param.decimals ? v.toFixed(param.decimals) : String(Math.round(v))) : '—';
  const knots = param.unit === 'קמ״ש' && Number.isFinite(value) ? ` · ${Math.round(value / 1.852)} kt` : '';

  const spark = useMemo(() => {
    const vals = series.filter(Number.isFinite);
    if (vals.length < 2) return null;
    const lo = Math.min(...vals);
    const hi = Math.max(...vals);
    const W = 150;
    const H = 34;
    const n = series.length;
    const pts = series
      .map((v, i) => (Number.isFinite(v) ? `${((i / (n - 1)) * W).toFixed(1)},${(H - 2 - ((v - lo) / (hi - lo || 1)) * (H - 4)).toFixed(1)}` : null))
      .filter(Boolean)
      .join(' ');
    return { pts, W, H, x: (step / (n - 1)) * W, lo, hi };
  }, [series, step]);

  const inside = bubble && box.current && bubble.x > 0 && bubble.y > 0 &&
    bubble.x < box.current.clientWidth && bubble.y < box.current.clientHeight;

  return (
    <div className="map-wrap">
      <div ref={box} className="map" />
      <canvas ref={fieldOverlay} className="overlay" />
      <canvas ref={isoCanvas} className="overlay" />
      <canvas ref={windCanvas} className="overlay" />
      {labelCities.length > 0 && (
        <div className="city-layer" aria-hidden="true">
          {labelCities.map((c, i) => (
            <div
              key={c.name}
              className="city"
              ref={(el) => {
                cityEls.current[i] = el;
              }}
            >
              {c.name}
            </div>
          ))}
        </div>
      )}
      {inside && !dismissed && (
        <div className="picker" style={{ left: bubble!.x, top: bubble!.y }}>
          <div className="picker-card glass">
            <button type="button" className="picker-x" aria-label="סגור" onClick={() => setDismissed(true)}>
              ×
            </button>
            <span className="picker-name">{pick.name ?? `${pick.lat.toFixed(2)}°N ${pick.lon.toFixed(2)}°E`}</span>
            <span className="picker-val">
              {fmt(value)}
              <small> {unit}</small>
            </span>
            {knots && <span className="picker-sub">{knots.slice(3)}</span>}
            {spark && (
              <svg width={spark.W} height={spark.H} className="spark" aria-hidden="true">
                <polyline points={spark.pts} fill="none" stroke="#7dd3fc" strokeWidth="1.5" />
                <line x1={spark.x} x2={spark.x} y1="0" y2={spark.H} stroke="#fbbf24" strokeWidth="1.5" />
              </svg>
            )}
            {spark && (
              <span className="picker-sub">
                טווח בריצה: <bdi dir="ltr">{fmt(spark.lo)} – {fmt(spark.hi)}</bdi> {unit}
              </span>
            )}
          </div>
          <div className="picker-stem" />
          <div className="picker-dot" />
        </div>
      )}
    </div>
  );
}

