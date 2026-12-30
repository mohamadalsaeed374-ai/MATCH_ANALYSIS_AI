// Safe DOM construction. Data NEVER goes through innerHTML: text is always set as text nodes.
const SVG_NS = 'http://www.w3.org/2000/svg';

function appendAll(el, children) {
  for (const c of children) {
    if (c == null || c === false || c === true) continue;
    if (Array.isArray(c)) appendAll(el, c);
    else el.append(c instanceof Node ? c : document.createTextNode(String(c)));
  }
}

function applyProps(el, props, isSvg) {
  for (const [k, v] of Object.entries(props || {})) {
    if (v == null || v === false) continue;
    if (k === 'class') el.setAttribute('class', v);
    else if (k === 'dataset') Object.assign(el.dataset, v);
    else if (k === 'style' && typeof v === 'object') Object.assign(el.style, v);
    else if (k.startsWith('on') && typeof v === 'function') el.addEventListener(k.slice(2).toLowerCase(), v);
    else if (!isSvg && (k === 'value' || k === 'checked' || k === 'disabled' || k === 'selected')) el[k] = v;
    else el.setAttribute(k, v === true ? '' : String(v));
  }
}

export function h(tag, props, ...children) { const el = document.createElement(tag); applyProps(el, props, false); appendAll(el, children); return el; }
export function svg(tag, attrs, ...children) { const el = document.createElementNS(SVG_NS, tag); applyProps(el, attrs, true); appendAll(el, children); return el; }
export function mount(parent, ...nodes) { parent.replaceChildren(); appendAll(parent, nodes); return parent; }
export function el$(sel, root = document) { return root.querySelector(sel); }
