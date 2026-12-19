'use client';

/**
 * Last-resort boundary for errors thrown in the root layout itself. Must render its own
 * <html>/<body>. Mirrors app/error.tsx with a Hebrew recovery screen.
 */
export default function GlobalError({ error, reset }: { error: Error & { digest?: string }; reset: () => void }) {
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
        </div>
      </body>
    </html>
  );
}
