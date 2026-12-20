'use client';
import { useEffect, useState } from 'react';
import { describeErr, pushErr, readErrLog } from '@/lib/errlog';

/**
 * Last-resort boundary for errors thrown in the root layout itself. Must render its own
 * <html>/<body>. Mirrors app/error.tsx with a Hebrew recovery screen plus a collapsible panel
 * that shows the actual error + the global error log (for faults that only reproduce on-device).
 */
export default function GlobalError({ error, reset }: { error: Error & { digest?: string }; reset: () => void }) {
  const [copied, setCopied] = useState(false);
  useEffect(() => {
    pushErr(`BOUNDARY(global): ${describeErr(error)}${error.digest ? ` [digest ${error.digest}]` : ''}`);
  }, [error]);

  const dump =
    `${describeErr(error)}${error.digest ? `\ndigest: ${error.digest}` : ''}` +
    `\nUA: ${typeof navigator !== 'undefined' ? navigator.userAgent : ''}` +
    `\n\n— יומן שגיאות —\n${readErrLog()}`;

  return (
    <html lang="he" dir="rtl">
      <body style={{ margin: 0 }}>
        <div
          style={{
            position: 'fixed', inset: 0, display: 'flex', flexDirection: 'column',
            alignItems: 'center', justifyContent: 'center', gap: 16, padding: 24, textAlign: 'center',
            background: '#0b1626', color: '#e2e8f0',
            font: '16px/1.5 Rubik, system-ui, -apple-system, sans-serif',
          }}
        >
          <div style={{ fontSize: 40 }}>🛰️</div>
          <h1 style={{ fontSize: 20, fontWeight: 600, margin: 0 }}>משהו השתבש</h1>
          <p style={{ margin: 0, maxWidth: 360, color: '#94a3b8' }}>אפשר לטעון מחדש וזה אמור לחזור לעבוד.</p>
          <button
            onClick={() => { reset(); if (typeof window !== 'undefined') window.location.reload(); }}
            style={{ padding: '10px 18px', borderRadius: 10, border: 0, background: '#38bdf8', color: '#04121f', fontWeight: 600, cursor: 'pointer' }}
          >
            טען מחדש
          </button>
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
      </body>
    </html>
  );
}
