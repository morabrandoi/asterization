// The fonts on hand: the ones that ship with the site, plus any made in this browser. Also switches views.
globalThis.Library = (() => {
  const KEY = 'asterized-fonts', pick = document.getElementById('font'), heard = [], trips = new Map();
  const saved = (() => { try { return JSON.parse(localStorage.getItem(KEY)) ?? []; } catch { return []; } })();
  const list = [...ASTERIZED, ...saved.filter(f => f?.glyphs)]; let now = 0;
  const show = i => { now = i; pick.replaceChildren(...list.map(f => new Option(f.font))); pick.selectedIndex = i; };

  // Only the first font is in the page from the start. The others, and the emoji, are fetched when first needed.
  function load(f) {
    if (f.glyphs) return Promise.resolve(f);
    if (!trips.has(f)) trips.set(f, fetch(f.file).then(r => { if (!r.ok) throw new Error(`${r.status}`); return r.json(); })
      .then(d => { delete f.file; return Object.assign(f, d, { rules: ASTERIZED[0].rules }); }).catch(e => { trips.delete(f); throw e; }));
    return trips.get(f);
  }
  show(0);
  pick.addEventListener('change', async () => {
    const i = pick.selectedIndex, o = pick.options[i];
    try { await load(list[i]); } catch { if (pick.options[i] === o) { o.textContent = `${list[i].font} (could not load)`; setTimeout(() => { o.textContent = list[i].font; }, 4000); if (pick.selectedIndex === i) pick.selectedIndex = now; } return; }
    if (pick.selectedIndex !== i || pick.options[i] !== o) return;      // something else was picked meanwhile
    now = i; heard.forEach(f => f());
  });

  // Emoji are borrowed by every font. Phones and laptops type them with invisible extras, such as skin tone, and with
  // solid twins of shapes that can only be drawn here as outlines.
  const has = new Set(globalThis.EMOJI?.has), TWIN = { '❤': '♡', '♥': '♡', '★': '☆', '⭐': '☆', '♦': '♢', '🙂': '☺', '🙁': '☹', '✔': '✓', '✅': '☑', '✘': '✗', '❌': '✗', '🎵': '♪', '🎶': '♫', '🌙': '☾', '👆': '☝', '✏': '✎', '😮': '😦', '😲': '😧' };
  const plain = text => [...text.replace(/[\ufe0e\ufe0f\u200d\u{1f3fb}-\u{1f3ff}]/gu, '')].map(c => !has.has(c) && has.has(TWIN[c]) ? TWIN[c] : c).join('');

  const views = {}, order = ['write', 'read', 'make'];
  function turn() {
    const name = order.includes(location.hash.slice(1)) ? location.hash.slice(1) : 'write';
    for (const v of order) { document.getElementById(v).hidden = v !== name; const a = document.querySelector(`nav a[href="#${v}"]`); v === name ? a.setAttribute('aria-current', 'page') : a.removeAttribute('aria-current'); if (views[v]) views[v].on = v === name; }
    views[name]?.enter?.();
  }
  addEventListener('hashchange', turn);
  return {
    list, turn, plain, emoji: [...has],
    get font() { return list[now]; },
    // Fetch the emoji if this text has any. Resolves to them, or to null when there is nothing to add.
    async lend(text) { if (![...text].some(c => has.has(c))) return null; try { return await load(EMOJI); } catch { return null; } },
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
