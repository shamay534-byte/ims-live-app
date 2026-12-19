'use client';
import { useEffect } from 'react';

/**
 * Route-level error boundary. Replaces Next's default bare "Application error" screen with a
 * Hebrew message and a one-tap recovery, so a transient client exception (e.g. the GPU dropping
 * the WebGL context on mobile) never leaves the user stuck on a dead page.
 */
export default function Error({ error, reset }: { error: Error & { digest?: string }; reset: () => void }) {
  useEffect(() => {
    // eslint-disable-next-line no-console
    console.error('App error boundary:', error);
  }, [error]);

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
    </div>
  );
}
