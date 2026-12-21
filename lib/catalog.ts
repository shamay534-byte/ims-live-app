import { SCALES, Scale, stretch } from './colors';

export type LevelId = 'sfc' | '925' | '850' | '700' | '500' | '300' | '250';
export const LEVELS: { id: LevelId; label: string }[] = [
  { id: 'sfc', label: 'קרקע' },
  { id: '925', label: '925' },
  { id: '850', label: '850' },
  { id: '700', label: '700' },
  { id: '500', label: '500' },
  { id: '300', label: '300' },
  { id: '250', label: '250' },
];

export type ParamId = 'temp' | 'wind' | 'gust' | 'precip' | 'clouds' | 'rh' | 'pressure' | 'cape';
export type IconName = 'temp' | 'wind' | 'gust' | 'drop' | 'cloud' | 'humidity' | 'gauge' | 'bolt';

/** How a parameter is read from the ECMWF fields. */
export type Source =
  | { kind: 'scalar'; field: string; factor?: number }
  | { kind: 'speed'; u: string; v: string; factor: number };

export interface ParamDef {
  id: ParamId;
  label: string;
  short: string;
  icon: IconName;
  levels: LevelId[];
  unit: string;
  decimals: number;
  source: (lvl: LevelId) => Source;
  scale: (lvl: LevelId, range?: [number, number]) => Scale;
  /** optional contour overlay: a scalar field or a wind-speed source, plus the interval.
   *  color: line/label colour ('white' default, 'black' for a cleaner look over bright fills).
   *  min:   only draw contours at or above this value (e.g. isotachs ≥ 20 km/h).
   *  extrema: also label local maxima/minima of the field (e.g. the 29° peak inside a 28° isotherm).
   *  minorStep: also draw fainter in-between contours at this finer interval (e.g. 1° guides between
   *             the labelled 2° isotherms), rendered as thin grey dashes with no labels. */
  contours?: (lvl: LevelId) => { source: Source; step: number; unit: string; color?: 'white' | 'black'; min?: number; extrema?: boolean; minorStep?: number } | null;
  opacity: number;
  levelTitle: (lvl: LevelId) => string;
}

const ALL: LevelId[] = ['sfc', '925', '850', '700', '500', '300', '250'];
const PL = (l: LevelId) => `${l} hPa`;

export const PARAMS: ParamDef[] = [
  {
    id: 'temp', label: 'טמפרטורה', short: 'טמפ׳', icon: 'temp', levels: ALL, unit: '°C', decimals: 0,
    source: (l) => ({ kind: 'scalar', field: l === 'sfc' ? 't2m' : `t_${l}` }),
    scale: () => SCALES.temp,
    // Isotherms every 2°C in black (labelled), with faint grey 1° guides in between, plus local hot/cold peaks.
    contours: (l) => ({ source: { kind: 'scalar', field: l === 'sfc' ? 't2m' : `t_${l}` }, step: 2, unit: '°C', color: 'black', extrema: true, minorStep: 1 }),
    opacity: 0.78,
    levelTitle: (l) => (l === 'sfc' ? '2 מ׳' : PL(l)),
  },
  {
    id: 'wind', label: 'רוח', short: 'רוח', icon: 'wind', levels: ALL, unit: 'קמ״ש', decimals: 0,
    source: (l) =>
      l === 'sfc' ? { kind: 'speed', u: 'u10', v: 'v10', factor: 3.6 } : { kind: 'speed', u: `u_${l}`, v: `v_${l}`, factor: 3.6 },
    scale: () => SCALES.wind,
    // Isotachs (equal wind-speed lines) every 10 km/h, only ≥ 20 km/h, in black.
    contours: (l) => ({
      source: l === 'sfc' ? { kind: 'speed', u: 'u10', v: 'v10', factor: 3.6 } : { kind: 'speed', u: `u_${l}`, v: `v_${l}`, factor: 3.6 },
      step: 10, unit: 'קמ״ש', color: 'black', min: 20,
    }),
    opacity: 0.78,
    levelTitle: (l) => (l === 'sfc' ? '10 מ׳' : PL(l)),
  },
  {
    id: 'gust', label: 'משבי רוח', short: 'משבים', icon: 'gust', levels: ['sfc'], unit: 'קמ״ש', decimals: 0,
    source: () => ({ kind: 'scalar', field: 'gust', factor: 3.6 }),
    scale: () => SCALES.wind,
    // Isotachs of gust speed every 10 km/h, only ≥ 20 km/h, in black.
    contours: () => ({ source: { kind: 'scalar', field: 'gust', factor: 3.6 }, step: 10, unit: 'קמ״ש', color: 'black', min: 20 }),
    opacity: 0.78,
    levelTitle: () => '10 מ׳',
  },
  {
    id: 'precip', label: 'משקעים', short: 'משקעים', icon: 'drop', levels: ['sfc'], unit: 'מ״מ', decimals: 1,
    source: () => ({ kind: 'scalar', field: 'tp' }),
    scale: () => SCALES.precip,
    contours: () => ({ source: { kind: 'scalar', field: 'msl' }, step: 4, unit: 'hPa' }),
    opacity: 0.9,
    levelTitle: () => 'מצטבר מהצעד הקודם',
  },
  {
    id: 'clouds', label: 'עננות', short: 'עננות', icon: 'cloud', levels: ['sfc'], unit: '%', decimals: 0,
    source: () => ({ kind: 'scalar', field: 'tcc' }),
    scale: () => SCALES.clouds,
    opacity: 1,
    levelTitle: () => 'כיסוי כולל',
  },
  {
    id: 'rh', label: 'לחות יחסית', short: 'לחות', icon: 'humidity', levels: ALL, unit: '%', decimals: 0,
    source: (l) => ({ kind: 'scalar', field: l === 'sfc' ? 'rh2m' : `r_${l}` }),
    scale: () => SCALES.rh,
    opacity: 0.72,
    levelTitle: (l) => (l === 'sfc' ? '2 מ׳' : PL(l)),
  },
  {
    id: 'pressure', label: 'לחץ / גובה', short: 'לחץ', icon: 'gauge', levels: ALL, unit: 'hPa', decimals: 0,
    source: (l) => ({ kind: 'scalar', field: l === 'sfc' ? 'msl' : `gh_${l}` }),
    scale: (l, range) => {
      if (l === 'sfc') return SCALES.msl;
      const [lo, hi] = range ?? [0, 1];
      const step = hi - lo > 60 ? 12 : 6;
      return stretch(SCALES.gh, lo, hi, step);
    },
    contours: (l) => (l === 'sfc'
      ? { source: { kind: 'scalar', field: 'msl' }, step: 2, unit: 'hPa' }
      : { source: { kind: 'scalar', field: `gh_${l}` }, step: l === '925' || l === '850' ? 3 : 6, unit: 'dam' }),
    opacity: 0.7,
    levelTitle: (l) => (l === 'sfc' ? 'מפלס הים' : `גובה ${PL(l)}`),
  },
  {
    id: 'cape', label: 'CAPE', short: 'CAPE', icon: 'bolt', levels: ['sfc'], unit: 'J/kg', decimals: 0,
    source: () => ({ kind: 'scalar', field: 'cape' }),
    scale: () => SCALES.cape,
    opacity: 0.85,
    levelTitle: () => 'Most-unstable',
  },
];

export const paramById = (id: ParamId) => PARAMS.find((p) => p.id === id)!;

export function unitFor(p: ParamDef, l: LevelId) {
  return p.id === 'pressure' && l !== 'sfc' ? 'dam' : p.unit;
}

/** Fields that must be loaded to show a parameter at a level (incl. particles + contours). */
export function fieldsFor(p: ParamDef, l: LevelId, particles: boolean): string[] {
  const s = p.source(l);
  const out = new Set<string>(s.kind === 'scalar' ? [s.field] : [s.u, s.v]);
  const c = p.contours?.(l);
  if (c) {
    if (c.source.kind === 'scalar') out.add(c.source.field);
    else { out.add(c.source.u); out.add(c.source.v); }
  }
  if (particles) {
    out.add(l === 'sfc' ? 'u10' : `u_${l}`);
    out.add(l === 'sfc' ? 'v10' : `v_${l}`);
  }
  return [...out];
}

// ---- IMS (ICON-IL / COSMO-IL) map types --------------------------------------------------

export type ModelId = 'ecmwf' | 'icon' | 'cosmo';
export const MODELS: { id: ModelId; label: string; sub: string }[] = [
  { id: 'ecmwf', label: 'ECMWF', sub: 'IFS · 0.1°' },
  { id: 'icon', label: 'ICON שמ״ט', sub: 'ICON-IL · 2.5 ק״מ' },
  { id: 'cosmo', label: 'COSMO שמ״ט', sub: 'COSMO-IL · 2.5 ק״מ' },
];

/** Levels a model actually carries: 'sfc' plus whatever pressure levels its manifest lists. */
export function modelLevels(manifestLevels: string[]): LevelId[] {
  const up = LEVELS.filter((l) => l.id !== 'sfc' && manifestLevels.includes(l.id)).map((l) => l.id);
  return ['sfc', ...up];
}

/** Effective levels for a parameter on a given model (param support ∩ model support). */
export function paramLevels(p: ParamDef, avail: LevelId[]): LevelId[] {
  return p.levels.filter((l) => avail.includes(l));
}
