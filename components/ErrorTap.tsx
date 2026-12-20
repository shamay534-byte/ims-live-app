'use client';
import { useEffect } from 'react';
import { describeErr, pushErr } from '@/lib/errlog';

/**
 * Installs global error listeners so that even asynchronous failures (a throw inside MapLibre's
 * own render loop, a lost WebGL context, a rejected fetch) are recorded. The error-boundary
 * screens read this log to show what actually went wrong. Renders nothing.
 */
export default function ErrorTap() {
  useEffect(() => {
    const onErr = (e: ErrorEvent) =>
      pushErr(`window.onerror: ${e.message} @ ${e.filename}:${e.lineno}:${e.colno}` + (e.error?.stack ? `\n${e.error.stack}` : ''));
    const onRej = (e: PromiseRejectionEvent) => pushErr(`unhandledrejection: ${describeErr(e.reason)}`);
    window.addEventListener('error', onErr);
    window.addEventListener('unhandledrejection', onRej);
    return () => {
      window.removeEventListener('error', onErr);
      window.removeEventListener('unhandledrejection', onRej);
    };
  }, []);
  return null;
}
