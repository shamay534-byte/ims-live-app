'use client';
import { useEffect, useState } from 'react';
import { describeErr, pushErr, readErrLog } from '@/lib/errlog';

/**
 * Route-level error boundary. Replaces Next's default bare "Application error" screen with a
 * Hebrew message and a one-tap recovery, so a transient client exception (e.g. the GPU dropping
 * the WebGL context on mobile) never leaves the user stuck on a dead page. A collapsible panel
 * shows the actual error + the global error log, so device-only faults can be reported.
 */
export default function Error({ error, reset }: { error: Error & { digest?: string }; reset: () => void }) {
  const [copied, setCopied] = useState(false);
  useEffect(() => {
    // eslint-disable-next-line no-console
    console.error('App error boundary:', error);
    pushErr(`BOUNDARY(error): ${describeErr(error)}${error.digest ? ` [digest ${error.digest}]` : ''}`);
  }, [error]);

  const dump =
    `${describeErr(error)}${error.digest ? `\ndigest: ${error.digest}` : ''}` +
    `\nUA: ${typeof navigator !== 'undefined' ? navigator.userAgent : ''}` +
    `\n\n— יומן שגיאות —\n${readErrLog()}`;

  return (
    <div
      dir="rtl"
      style={{
        position: 'fixed', inset: 0, display: 'flex', flexDirection: 'column',
        alignItems: 'center', justifyContent: 'center', gap: 16, padding: 24, textAlign: 'center',
        background: '#0b1626', color: '#e2e8f0',
        font: '16px/1.5 Rubik, system-ui, -apple-system, sans-serif',
      }}
    >
      <div style={{ fontSize: 40 }}>🛰️</div>
      <h1 style={{ fontSize: 20, fontWeight: 600, margin: 0 }}>משהו השתבש בטעינת המפה</h1>
      <p style={{ margin: 0, maxWidth: 360, color: '#94a3b8' }}>
        לפעמים הדפדפן בנייד משחרר את זיכרון הגרפיקה. אפשר לטעון מחדש וזה אמור לחזור לעבוד.
      </p>
      <div style={{ display: 'flex', gap: 10 }}>
        <button
          onClick={() => reset()}
          style={{ padding: '10px 18px', borderRadius: 10, border: 0, background: '#38bdf8', color: '#04121f', fontWeight: 600, cursor: 'pointer' }}
        >
          נסה שוב
        </button>
        <button
          onClick={() => { if (typeof window !== 'undefined') window.location.reload(); }}
          style={{ padding: '10px 18px', borderRadius: 10, border: '1px solid #334155', background: 'transparent', color: '#e2e8f0', fontWeight: 600, cursor: 'pointer' }}
        >
          טען מחדש
        </button>
      </div>
      <details style={{ maxWidth: 'min(92vw, 560px)', width: '100%', marginTop: 4 }}>
        <summary style={{ cursor: 'pointer', color: '#64748b', fontSize: 13 }}>פרטים טכניים</summary>
        <button
          onClick={() => {
            try { navigator.clipboard?.writeText(dump); setCopied(true); setTimeout(() => setCopied(false), 1500); } catch { /* no clipboard */ }
          }}
          style={{ margin: '8px 0', padding: '6px 12px', borderRadius: 8, border: '1px solid #334155', background: 'transparent', color: '#e2e8f0', fontSize: 13, cursor: 'pointer' }}
        >
          {copied ? 'הועתק ✓' : 'העתק'}
        </button>
        <pre
          dir="ltr"
          style={{
            textAlign: 'left', whiteSpace: 'pre-wrap', wordBreak: 'break-word', overflow: 'auto',
            maxHeight: '38vh', margin: 0, padding: 12, borderRadius: 10, background: '#060d18',
            border: '1px solid #1e293b', color: '#cbd5e1', fontSize: 11, lineHeight: 1.45,
          }}
        >
          {dump}
        </pre>
      </details>
    </div>
  );
}
