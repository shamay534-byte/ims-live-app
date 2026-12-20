// Tiny client-side error ring buffer. Captures window errors, unhandled promise rejections and
// our own swallowed exceptions into sessionStorage, so the error-boundary screen can show *what*
// actually threw — crucial for faults that only reproduce on the user's device (iOS Safari) and
// never in our headless test browser. Every function is defensive: it must never itself throw.

const KEY = '__ims_err_log';
const MAX = 20;

export function pushErr(entry: string): void {
  try {
    if (typeof sessionStorage === 'undefined') return;
    const raw = sessionStorage.getItem(KEY);
    const arr: string[] = raw ? JSON.parse(raw) : [];
    const t = new Date().toISOString().slice(11, 23); // HH:MM:SS.mmm
    arr.push(`[${t}] ${entry}`);
    while (arr.length > MAX) arr.shift();
    sessionStorage.setItem(KEY, JSON.stringify(arr));
  } catch {
    /* storage unavailable (private mode, quota) — diagnostics are best-effort */
  }
}

export function readErrLog(): string {
  try {
    if (typeof sessionStorage === 'undefined') return '';
    const raw = sessionStorage.getItem(KEY);
    const arr: string[] = raw ? JSON.parse(raw) : [];
    return arr.join('\n\n');
  } catch {
    return '';
  }
}

export function describeErr(e: unknown): string {
  if (e == null) return String(e);
  if (typeof e === 'string') return e;
  const o = e as { message?: unknown; stack?: unknown; name?: unknown };
  const head = [o.name, o.message].filter(Boolean).join(': ') || String(e);
  return o.stack ? `${head}\n${o.stack}` : head;
}
