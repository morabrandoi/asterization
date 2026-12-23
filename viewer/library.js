// The fonts on hand: the ones that ship with the site, plus any made in this browser. Also switches views.
globalThis.Library = (() => {
  const KEY = 'asterized-fonts', pick = document.getElementById('font'), heard = [];
  const saved = (() => { try { return JSON.parse(localStorage.getItem(KEY)) ?? []; } catch { return []; } })();
  const list = [...ASTERIZED, ...saved.filter(f => f?.glyphs)], show = i => { pick.replaceChildren(...list.map(f => new Option(f.font))); pick.selectedIndex = i; };
  show(0); pick.addEventListener('change', () => heard.forEach(f => f()));
  const views = {}, order = ['write', 'read', 'make'];
  function turn() {
    const name = order.includes(location.hash.slice(1)) ? location.hash.slice(1) : 'write';
    for (const v of order) { document.getElementById(v).hidden = v !== name; const a = document.querySelector(`nav a[href="#${v}"]`); v === name ? a.setAttribute('aria-current', 'page') : a.removeAttribute('aria-current'); if (views[v]) views[v].on = v === name; }
    views[name]?.enter?.();
  }
  addEventListener('hashchange', turn);
  return {
    list, turn,
    get font() { return list[pick.selectedIndex] ?? list[0]; },
    get index() { return Math.max(0, pick.selectedIndex); },
    changed(f) { heard.push(f); },
    view(name, v) { views[name] = v; if (order.every(o => views[o])) turn(); },
    add(font) {
      const at = list.findIndex((f, i) => i >= ASTERIZED.length && f.font === font.font); if (at >= 0) list[at] = font; else list.push(font);
      show(at >= 0 ? at : list.length - 1); let kept = true; try { localStorage.setItem(KEY, JSON.stringify(list.slice(ASTERIZED.length))); } catch { kept = false; }
      heard.forEach(f => f()); return kept;
    },
    calm: matchMedia('(prefers-reduced-motion: reduce)').matches, SKY: '#17131a', MASS: '#a08fa8',
    smooth: (a, b, x) => { x = Math.min(1, Math.max(0, (x - a) / (b - a))); return x * x * (3 - 2 * x); },
  };
})();
