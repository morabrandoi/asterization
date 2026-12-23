// Play, pause and scrub one clock. Shared by the typed words and the whole-page view.
globalThis.Reel = ({ play, time, mark }) => {
  const { smooth, calm } = Library, SECONDS = 3.4, REVEAL = 1.015;      // real seconds per writing-time; the moment it reads best
  let from = 0, to = 1, live = false, rest = 0, swing = false, scrubbing = false;
  const r = {
    t: 0, playing: !calm, REVEAL,
    set(on) { r.playing = on; play.textContent = on ? 'Pause' : 'Play'; },
    load(a, b) { from = a; to = b; live = true; rest = 0; swing = !calm; r.t = calm ? REVEAL : a; mark.style.left = `calc(8px + (100% - 16px) * ${(REVEAL - a) / (b - a)})`; time.value = (r.t - a) / (b - a); },
    seek(t) { r.t = t; swing = false; r.set(false); },
    lean: () => swing && live ? 1 - smooth(-0.9, 0.93, r.t) : 0,        // each run starts from the side and swings round to the front
    face() { swing = false; },
    // Returns true when it starts over.
    step(dt, held) {
      if (!live) return false; let again = false;
      const near = 1 - smooth(0.012, 0.09, Math.abs(r.t - REVEAL));     // time thickens as the words line up, and waits while you look around
      if (r.playing && !scrubbing && !(held && near > 0.5)) {
        r.t += dt / SECONDS * (1 - 0.965 * near) * (r.t > REVEAL ? 0.65 : 1);      // and leaves more slowly than it came
        if (r.t >= to) { r.t = to; rest += dt; if (rest > 0.5) { r.t = from; rest = 0; swing = !calm; again = true; } }
      }
      if (!scrubbing) time.value = (r.t - from) / (to - from); return again;
    },
  };
  play.onclick = () => r.set(!r.playing); r.set(r.playing);
  time.addEventListener('pointerdown', () => { scrubbing = true; }); for (const e of ['pointerup', 'pointercancel']) addEventListener(e, () => { scrubbing = false; });
  time.addEventListener('input', () => { if (live) r.seek(from + time.value * (to - from)); });
  return r;
};
