// Hash router with lazy view loading and an error boundary: a broken view can never blank the whole application.
import { parseHash, routeById } from './routes.js';
import { mount, h } from './dom.js';
import { loadingState, errorState } from '../components/states.js';

export function createRouter({ outlet, ctx, onRoute }) {
  let token = 0, current = null, first = true;
  async function show() {
    const route = routeById(parseHash(location.hash)); const my = ++token;
    if (current && current.cleanup) { try { current.cleanup(); } catch (e) { console.error(e); } }
    current = null; mount(outlet, loadingState(`Loading ${route.title}…`));
    document.title = `${route.title} · MATCH ANALYSIS AI`; if (onRoute) onRoute(route);
    try {
      const mod = await import(new URL('../' + route.module, import.meta.url).href);
      if (my !== token) return;
      const holder = h('div', { class: 'view-root', dataset: { route: route.id } }); mount(outlet, holder);
      const cleanup = await mod.default.mount(holder, { ...ctx, route });
      if (my !== token) { if (cleanup) cleanup(); return; }
      current = { cleanup }; if (!first) outlet.focus({ preventScroll: true }); first = false;
    } catch (err) {
      if (my !== token) return; console.error(err);
      mount(outlet, errorState(err, { title: `Could not open ${route.title}`, onRetry: show }));
    }
  }
  addEventListener('hashchange', show); show();
  return { show, navigate: (id) => { location.hash = `#/${id}`; } };
}
