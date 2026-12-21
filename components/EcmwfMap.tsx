'use client';
import { useEffect, useMemo, useRef, useState } from 'react';
import maplibregl, { type Map as MlMap, type LayerSpecification, type StyleSpecification } from 'maplibre-gl';
import 'maplibre-gl/dist/maplibre-gl.css';
import { fieldsFor, unitFor, type LevelId, type ModelId, type ParamDef } from '@/lib/catalog';
import {
  BASE, bounds, loadField, localExtrema, pointSeries, renderField, stepValues, valuesFor,
  type Field, type Manifest,
} from '@/lib/ecmwf';
import { contours, type ContourLine } from '@/lib/contours';
import { WindParticles } from '@/lib/particles';
import type { Scale } from '@/lib/colors';
import { CITIES } from '@/lib/cities';
import { describeErr, pushErr } from '@/lib/errlog';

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
 * field and contours are painted as native MapLibre layers (see updateFieldLayer / updateIsoLayer),
 * inserted above the base so place names stay readable on top.
 */
async function buildStyle(): Promise<StyleSpecification> {
  const style = (await (await fetch(STYLE_URL)).json()) as StyleSpecification;
  // Hebrew where OSM has it, otherwise a Latin name (the font stack has no Arabic glyphs)
  const hebrew = ['coalesce', ['get', 'name:he'], ['get', 'name:en'], ['get', 'name:latin'], ['get', 'name']];
  // Drop maritime boundaries (territorial-waters lines drawn out in the sea). They are political,
  // not the coastline, and sit well offshore — people read them as a mismatch against the model
  // field, which correctly follows the actual coast.
  const noMaritime = ['!=', ['coalesce', ['get', 'maritime'], 0], 1];
  const layers: LayerSpecification[] = [];
  for (const l of style.layers) {
    if (/^(highway|road|railway|aeroway|building)/.test(l.id) && !/name/.test(l.id)) continue;
    if (l.type === 'symbol' && l.layout && 'text-field' in l.layout) {
      l.layout = { ...l.layout, 'text-field': hebrew as unknown as string };
    }
    if ((l as { 'source-layer'?: string })['source-layer'] === 'boundary' && l.type === 'line') {
      const f = (l as { filter?: unknown }).filter;
      (l as { filter?: unknown }).filter = f ? ['all', f, noMaritime] : noMaritime;
    }
    layers.push(l);
  }
  style.layers = layers;
  return style;
}

/**
 * Draw an explicit coastline above the model field. The vector style has no dedicated coastline
 * line — the coast is only the edge of the (opaque) water fill, which the field hides, and the
 * national boundary that used to trace the shore was dropped with the offshore maritime lines.
 * We stroke the bundled Natural Earth coast + lake outlines (a clean continuous line, unlike the
 * tile-clipped water polygons) so the shore is always delineated and matches the real coast.
 */
async function addCoastline(map: MlMap) {
  try {
    if (map.getSource('coastline-data')) return;
    const bm = await (await fetch(`${BASE}/basemap.json`)).json();
    const fc = { type: 'FeatureCollection', features: [bm.coast, bm.lakes].filter(Boolean) } as GeoJSON.FeatureCollection;
    map.addSource('coastline-data', { type: 'geojson', data: fc });
    const firstSymbol = (map.getStyle().layers || []).find((l) => l.type === 'symbol')?.id;
    map.addLayer(
      {
        id: 'coastline', type: 'line', source: 'coastline-data',
        layout: { 'line-join': 'round', 'line-cap': 'round' },
        paint: {
          'line-color': 'rgba(255,255,255,0.62)',
          'line-width': ['interpolate', ['linear'], ['zoom'], 4, 0.6, 7, 1.1, 11, 1.7],
        },
      },
      firstSymbol,
    );
  } catch {
    /* coastline is a visual nicety — a fetch/style failure must not break the map */
  }
}

// Contour line/label colours. White reads over dark fills (pressure/height); black is cleaner
// over the bright temperature and wind fills, with a light halo so labels stay legible anywhere.
const ISO_STYLE = {
  white: { line: 'rgba(255,255,255,0.85)', text: '#ffffff', halo: 'rgba(5,10,20,0.9)' },
  black: { line: 'rgba(0,0,0,0.9)', text: '#0a0a0a', halo: 'rgba(255,255,255,0.9)' },
} as const;

export default function EcmwfMap(props: Props) {
  const { manifest, model, param, level, step, scale, particles, isolines, pick, onPick, onLoading, onError } = props;
  const box = useRef<HTMLDivElement>(null);
  const windCanvas = useRef<HTMLCanvasElement>(null);
  const mapRef = useRef<MlMap | null>(null);
  const windRef = useRef<WindParticles | null>(null);
  const fieldCanvas = useRef<HTMLCanvasElement | null>(null); // offscreen source, in merc-row space
  const linesRef = useRef<{ lines: ContourLine[]; minorLines?: ContourLine[]; unit: string; color: 'white' | 'black'; extrema?: { lon: number; lat: number; value: number }[] } | null>(null);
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
      keyboard: false, // arrow keys step through time (see Viewer), they must not also pan the map
    });
    map.touchZoomRotate.disableRotation();
    attribRef.current = new maplibregl.AttributionControl({ compact: true, customAttribution: manifest.source });
    map.addControl(attribRef.current, 'bottom-left');
    // If the GPU drops the WebGL context (common on mobile under memory pressure), let the
    // browser try to restore it instead of letting the exception bubble up and kill the page.
    map.getCanvas().addEventListener('webglcontextlost', (e) => { e.preventDefault(); pushErr('webglcontextlost (GPU dropped the map context)'); }, false);
    map.getCanvas().addEventListener('webglcontextrestored', () => pushErr('webglcontextrestored'), false);
    buildStyle()
      .then((st) => {
        map.setStyle(st);
        map.once('styledata', async () => {
          await addCoastline(map);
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
  // The heavy work (renderField paints the field, contours() runs marching squares, the field
  // texture is re-uploaded to the GPU) is rate-limited. When the user scrubs the timeline fast,
  // doing all this on every single step — many times a second — spiked memory and GPU use and
  // crashed mobile Safari. We cap it to roughly one paint per MIN_MS: a burst of steps schedules
  // a trailing paint, and because each new step cancels the previous pending one, only the step
  // the scrub settles on is rendered. Playback (≥500 ms/step) and single steps still paint at once.
  const lastHeavyRef = useRef(0);
  useEffect(() => {
    const map = mapRef.current;
    if (!ready || !map || !fields) return;
    let raf = 0;
    let timer = 0;
    const paint = () => {
      try {
        if (!mapRef.current) return;
        lastHeavyRef.current = performance.now();
        const vals = valuesFor(src, fields, step);
        if (vals) {
          if (!fieldCanvas.current) fieldCanvas.current = document.createElement('canvas');
          renderField(fieldCanvas.current, grid, vals, scale);
        }
        updateFieldLayer(map, !!vals);
        const c = param.contours?.(level);
        const cv = isolines && c ? valuesFor(c.source, fields, step) : null;
        if (c && cv) {
          // When minorStep is set, trace contours at the finer interval and split them into
          // major (multiples of `step`, labelled) and minor (the in-between guides, faint).
          const trace = c.minorStep && c.minorStep < c.step ? c.minorStep : c.step;
          let all = contours(grid, cv, trace);
          if (c.min != null) all = all.filter((l) => l.level >= c.min!);
          let lines = all;
          let minorLines: ContourLine[] | undefined;
          if (c.minorStep && c.minorStep < c.step) {
            const major: ContourLine[] = [];
            const minor: ContourLine[] = [];
            for (const l of all) (Math.round(l.level) % c.step === 0 ? major : minor).push(l);
            lines = major;
            minorLines = minor;
          }
          linesRef.current = { lines, minorLines, unit: c.unit, color: c.color ?? 'white', extrema: c.extrema ? localExtrema(grid, cv) : undefined };
        } else linesRef.current = null;
        updateIsoLayer(map);

        const w = windRef.current;
        const uId = level === 'sfc' ? 'u10' : `u_${level}`;
        const vId = level === 'sfc' ? 'v10' : `v_${level}`;
        if (w && particles && fields[uId] && fields[vId]) {
          w.setWind(grid, stepValues(fields[uId], step), stepValues(fields[vId], step));
          w.start();
        } else w?.stop();
      } catch (e) {
        /* a transient state during fast scrubbing / context loss — the next step recovers */
        pushErr(`paint(step ${step}, ${level}): ${describeErr(e)}`);
      }
    };
    const MIN_MS = 70;
    const since = performance.now() - lastHeavyRef.current;
    if (since >= MIN_MS) raf = requestAnimationFrame(paint);
    else timer = window.setTimeout(() => { raf = requestAnimationFrame(paint); }, MIN_MS - since);
    return () => { cancelAnimationFrame(raf); clearTimeout(timer); };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [ready, fields, step, src, scale, isolines, particles]);

  // ---- field as a native MapLibre raster layer -----------------------------------------
  // The model field is a real GL layer (a canvas source), not a 2D canvas synced in JS every
  // frame: MapLibre reprojects it in lockstep with the base map, so it stays pixel-locked
  // while panning/zooming and costs no per-frame JS. It is inserted *below* the first label
  // layer, so place names stay readable on top of the field. A canvas source carries no data:
  // URL, so it also works under the sandboxed artifact viewer's CSP. The field canvas is laid
  // out in longitude × Web-Mercator-row space; the quad corners below map that exactly.
  const fieldCoordsKey = useRef('');
  const fieldRefreshing = useRef(false);
  const updateFieldLayer = (map: MlMap, visible: boolean) => {
    const fc = fieldCanvas.current;
    if (!fc || fc.width < 2) {
      if (map.getLayer('field')) map.setPaintProperty('field', 'raster-opacity', 0);
      return;
    }
    const b = bounds(grid);
    const coords: [[number, number], [number, number], [number, number], [number, number]] =
      [[b.west, b.north], [b.east, b.north], [b.east, b.south], [b.west, b.south]];
    const key = `${b.west},${b.east},${b.north},${b.south}`;
    let source = map.getSource('field') as maplibregl.CanvasSource | undefined;
    if (!source) {
      map.addSource('field', { type: 'canvas', canvas: fc, coordinates: coords, animate: false } as never);
      const firstSymbol = (map.getStyle().layers || []).find((l) => l.type === 'symbol')?.id;
      // Keep the field below the coastline (tile path) / fallback coast line, so the shore stays
      // drawn on top of the field, and below the first label so place names remain readable.
      const beforeId = (['coastline', 'coast'] as const).find((id) => map.getLayer(id)) ?? firstSymbol;
      map.addLayer(
        { id: 'field', type: 'raster', source: 'field',
          paint: { 'raster-opacity': visible ? param.opacity : 0, 'raster-resampling': 'linear', 'raster-fade-duration': 0 } },
        beforeId,
      );
      source = map.getSource('field') as maplibregl.CanvasSource;
      fieldCoordsKey.current = key;
    } else if (key !== fieldCoordsKey.current) {
      try { source.setCoordinates(coords); } catch { /* source not ready */ }
      fieldCoordsKey.current = key;
    }
    map.setPaintProperty('field', 'raster-opacity', visible ? param.opacity : 0);
    // Force one texture re-upload from the freshly rendered canvas (same-size canvases are not
    // re-read otherwise), then stop so the map doesn't keep repainting while idle. The pending
    // flag keeps a single play→pause cycle in flight even under rapid updates, so once('render')
    // handlers can't pile up.
    try {
      const s = source as unknown as { play: () => void; pause: () => void };
      s.play();
      if (!fieldRefreshing.current) {
        fieldRefreshing.current = true;
        map.once('render', () => {
          fieldRefreshing.current = false;
          try { s.pause(); } catch { /* removed */ }
        });
      }
      map.triggerRepaint();
    } catch { /* ignore */ }
  };

  // ---- isolines as native MapLibre layers ----------------------------------------------
  // Like the field, contours are real GL layers (a GeoJSON source), not a 2D canvas reprojected
  // in JS every frame. A line layer draws the contours and a symbol layer labels them; MapLibre
  // reprojects both in lockstep with the base map and thins the labels with its own collision
  // detection as you zoom. The source carries plain GeoJSON, so it works under the artifact
  // viewer's CSP too. Only the GeoJSON data changes on step/level change (via setData).
  const isoFont = useRef<string[]>(['Noto Sans Regular']);
  const EMPTY_FC = { type: 'FeatureCollection', features: [] } as const;
  const updateIsoLayer = (map: MlMap) => {
    const data = linesRef.current;
    const features: GeoJSON.Feature[] = [];
    if (data) {
      for (const ln of data.lines) {
        const s = ln.segs;
        const coords: [number, number][][] = [];
        for (let i = 0; i + 3 < s.length; i += 4) coords.push([[s[i], s[i + 1]], [s[i + 2], s[i + 3]]]);
        if (!coords.length) continue;
        features.push({ type: 'Feature', properties: {}, geometry: { type: 'MultiLineString', coordinates: coords } });
        const label = String(Math.round(ln.level));
        // Scatter candidate label anchors along the contour; MapLibre's symbol collision
        // detection keeps only the ones that fit at the current zoom.
        for (let i = 0; i < coords.length; i += 40) {
          const seg = coords[i];
          features.push({
            type: 'Feature',
            properties: { label },
            geometry: { type: 'Point', coordinates: [(seg[0][0] + seg[1][0]) / 2, (seg[0][1] + seg[1][1]) / 2] },
          });
        }
      }
      // Faint in-between guides (e.g. the odd 1° isotherms): thin grey dashes, with their own
      // smaller grey labels so every degree is readable without crowding the main isotherms.
      for (const ln of data.minorLines || []) {
        const s = ln.segs;
        const coords: [number, number][][] = [];
        for (let i = 0; i + 3 < s.length; i += 4) coords.push([[s[i], s[i + 1]], [s[i + 2], s[i + 3]]]);
        if (!coords.length) continue;
        features.push({ type: 'Feature', properties: { minor: '1' }, geometry: { type: 'MultiLineString', coordinates: coords } });
        const label = String(Math.round(ln.level));
        for (let i = 0; i < coords.length; i += 60) {
          const seg = coords[i];
          features.push({
            type: 'Feature',
            properties: { minor: '1', label },
            geometry: { type: 'Point', coordinates: [(seg[0][0] + seg[1][0]) / 2, (seg[0][1] + seg[1][1]) / 2] },
          });
        }
      }
    }
    // Local hot/cold peaks: the actual max/min value sitting inside the innermost isotherm.
    if (data?.extrema) {
      for (const e of data.extrema) {
        features.push({
          type: 'Feature',
          properties: { ex: '1', label: String(Math.round(e.value)) },
          geometry: { type: 'Point', coordinates: [e.lon, e.lat] },
        });
      }
    }
    const fc = { type: 'FeatureCollection', features } as GeoJSON.FeatureCollection;
    // Colour the lines/labels for the current parameter (black for temp/wind/gust, white otherwise).
    const applyColor = () => {
      const st = ISO_STYLE[data?.color ?? 'white'];
      if (map.getLayer('iso-line')) map.setPaintProperty('iso-line', 'line-color', st.line);
      if (map.getLayer('iso-label')) {
        map.setPaintProperty('iso-label', 'text-color', st.text);
        map.setPaintProperty('iso-label', 'text-halo-color', st.halo);
      }
      if (map.getLayer('iso-extreme')) {
        map.setPaintProperty('iso-extreme', 'text-color', st.text);
        map.setPaintProperty('iso-extreme', 'text-halo-color', st.halo);
      }
    };
    const src = map.getSource('iso') as maplibregl.GeoJSONSource | undefined;
    if (src) {
      src.setData(features.length ? fc : (EMPTY_FC as unknown as GeoJSON.FeatureCollection));
      applyColor();
      return;
    }
    // Reuse a font the loaded style already ships glyphs for, so labels always render.
    const styled = (map.getStyle().layers || []).find(
      (l) => l.type === 'symbol' && l.layout && Array.isArray((l.layout as Record<string, unknown>)['text-font']),
    );
    const f = styled && (styled.layout as Record<string, unknown>)['text-font'];
    if (Array.isArray(f) && typeof f[0] === 'string') isoFont.current = f as string[];
    map.addSource('iso', { type: 'geojson', data: fc });
    // Faint grey dashed in-between guides (e.g. 1° isotherms), drawn first so they sit under
    // the main contours and don't clutter the map.
    map.addLayer({
      id: 'iso-line-minor', type: 'line', source: 'iso',
      filter: ['all', ['==', ['geometry-type'], 'LineString'], ['==', ['get', 'minor'], '1']],
      layout: { 'line-join': 'round', 'line-cap': 'round' },
      paint: {
        'line-color': 'rgba(55,55,55,0.45)', 'line-width': 0.7, 'line-dasharray': [2, 2.5],
      },
    });
    map.addLayer({
      id: 'iso-line', type: 'line', source: 'iso',
      filter: ['all', ['==', ['geometry-type'], 'LineString'], ['!', ['has', 'minor']]],
      layout: { 'line-join': 'round', 'line-cap': 'round' },
      paint: { 'line-color': 'rgba(255,255,255,0.85)', 'line-width': 1.4 },
    });
    map.addLayer({
      id: 'iso-label', type: 'symbol', source: 'iso',
      filter: ['all', ['==', ['geometry-type'], 'Point'], ['!', ['has', 'ex']], ['!', ['has', 'minor']]],
      layout: {
        'text-field': ['get', 'label'], 'text-size': 11, 'text-font': isoFont.current,
        'text-allow-overlap': false, 'text-ignore-placement': false, 'text-padding': 6,
      },
      paint: { 'text-color': '#ffffff', 'text-halo-color': 'rgba(5,10,20,0.9)', 'text-halo-width': 1.6 },
    });
    // Hot/cold peak values: bold, larger, always shown, and they reserve space so isotherm labels
    // step aside (allow-overlap on the symbol itself, but it still blocks the collision index).
    map.addLayer({
      id: 'iso-extreme', type: 'symbol', source: 'iso',
      filter: ['==', ['get', 'ex'], '1'],
      layout: {
        'text-field': ['get', 'label'], 'text-size': 15, 'text-font': isoFont.current,
        'text-allow-overlap': true, 'text-ignore-placement': false, 'text-padding': 4,
      },
      paint: { 'text-color': '#0a0a0a', 'text-halo-color': 'rgba(255,255,255,0.95)', 'text-halo-width': 2.2 },
    });
    // Labels for the faint in-between guides: smaller and grey, added last so they yield the
    // available space to the main isotherm and peak labels.
    map.addLayer({
      id: 'iso-label-minor', type: 'symbol', source: 'iso',
      filter: ['all', ['==', ['geometry-type'], 'Point'], ['==', ['get', 'minor'], '1']],
      layout: {
        'text-field': ['get', 'label'], 'text-size': 9, 'text-font': isoFont.current,
        'text-allow-overlap': false, 'text-ignore-placement': false, 'text-padding': 8,
      },
      paint: { 'text-color': 'rgba(35,35,35,0.8)', 'text-halo-color': 'rgba(255,255,255,0.7)', 'text-halo-width': 1.2 },
    });
    applyColor();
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
    // The field and contours are now native GL layers (MapLibre reprojects them itself). Only
    // the HTML city labels of the no-tiles fallback still need to follow the map each frame.
    const sync = () => {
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

