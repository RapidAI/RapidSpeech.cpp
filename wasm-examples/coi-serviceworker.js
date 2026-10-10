/*! coi-serviceworker v0.1.7 - based on Guido Zuidhof's MIT-licensed
 * coi-serviceworker (https://github.com/gzuidhof/coi-serviceworker).
 *
 * On hosts that won't let you set COOP/COEP response headers (HuggingFace
 * static spaces, ModelScope Studio static, GitHub Pages, etc.) this script
 * registers a service worker that intercepts every fetch and rewrites the
 * response headers to:
 *   Cross-Origin-Opener-Policy:   same-origin
 *   Cross-Origin-Embedder-Policy: credentialless   (or require-corp)
 * which is enough to flip `crossOriginIsolated` to `true` so SharedArrayBuffer
 * / WASM pthreads work.
 *
 * Usage: load this script as the FIRST thing on the page (in <head>, before
 *        the WASM glue). The first load registers + reloads itself; the
 *        second load is the one that actually runs cross-origin-isolated.
 */

if (typeof window === 'undefined') {
  // ── Service-worker side ──────────────────────────────────────
  self.addEventListener('install', () => self.skipWaiting());
  self.addEventListener('activate', (event) => event.waitUntil(self.clients.claim()));

  let coepCredentialless = true; // default to the relaxed mode; safer cross-origin
  self.addEventListener('message', (ev) => {
    if (!ev.data) return;
    if (ev.data.type === 'deregister') {
      self.registration.unregister()
        .then(() => self.clients.matchAll())
        .then((clients) => clients.forEach((c) => c.navigate(c.url)));
    } else if (ev.data.type === 'coepCredentialless') {
      coepCredentialless = !!ev.data.value;
    }
  });

  self.addEventListener('fetch', (event) => {
    const r = event.request;
    if (r.cache === 'only-if-cached' && r.mode !== 'same-origin') return;

    const request = (coepCredentialless && r.mode === 'no-cors')
      ? new Request(r, { credentials: 'omit', cache: r.cache, mode: 'no-cors' })
      : r;

    event.respondWith(
      fetch(request)
        .then((response) => {
          if (response.status === 0) return response; // opaque
          const h = new Headers(response.headers);
          h.set('Cross-Origin-Embedder-Policy',
                coepCredentialless ? 'credentialless' : 'require-corp');
          if (!coepCredentialless) h.set('Cross-Origin-Resource-Policy', 'cross-origin');
          h.set('Cross-Origin-Opener-Policy', 'same-origin');
          return new Response(response.body, {
            status: response.status,
            statusText: response.statusText,
            headers: h,
          });
        })
        .catch((e) => console.error('[COI SW] fetch failed:', e))
    );
  });
} else {
  // ── Page side ────────────────────────────────────────────────
  (() => {
    const reloadedBySelf = window.sessionStorage.getItem('coiReloadedBySelf');
    window.sessionStorage.removeItem('coiReloadedBySelf');

    window.coi = {
      shouldRegister:   () => !reloadedBySelf,
      shouldDeregister: () => false,
      coepCredentialless: () => true,
      coepDegrade:        () => true,
      doReload: () => window.location.reload(),
      quiet: false,
      ...window.coi,
    };

    const n = navigator;
    if (n.serviceWorker && n.serviceWorker.controller) {
      n.serviceWorker.controller.postMessage({
        type: 'coepCredentialless',
        value: window.coi.coepCredentialless(),
      });
      if (window.coi.shouldDeregister()) {
        n.serviceWorker.controller.postMessage({ type: 'deregister' });
      }
    }

    if (window.crossOriginIsolated || !window.coi.shouldRegister()) return;

    if (!window.isSecureContext) {
      !window.coi.quiet && console.log('[COI] insecure context — service worker not registered.');
      return;
    }

    n.serviceWorker.register(window.document.currentScript.src).then(
      (registration) => {
        !window.coi.quiet && console.log('[COI] service worker registered', registration.scope);

        registration.addEventListener('updatefound', () => {
          !window.coi.quiet && console.log('[COI] update found — reloading.');
          window.sessionStorage.setItem('coiReloadedBySelf', 'updatedworker');
          window.coi.doReload();
        });

        // Registered but not yet controlling this page → reload once.
        if (registration.active && !n.serviceWorker.controller) {
          !window.coi.quiet && console.log('[COI] reloading to take control.');
          window.sessionStorage.setItem('coiReloadedBySelf', 'notcontrolling');
          window.coi.doReload();
        }
      },
      (err) => {
        !window.coi.quiet && console.error('[COI] service worker failed to register:', err);
      }
    );
  })();
}
