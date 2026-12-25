// Draws trails in 3D on a WebGL canvas. Color is depth: each bit of stroke blends from one color far away to its
// neighbor up close, measured from wherever the camera is now.
//
// A strip is a run of points, each { x, y, z, time } + [joined to next?, size, color pair, -]. A trail at time t is the
// part of the strip written within the last `life`, so the points are uploaded once and never touched again.
globalThis.Ink = canvas => {
  const gl = canvas.getContext('webgl2', { alpha: false, antialias: false }); if (!gl) return null;
  const VS = `#version 300 es
  layout(location=0) in vec4 A; layout(location=1) in vec4 B; layout(location=2) in vec4 F;
  uniform vec4 cam; uniform vec2 origin, res; uniform vec3 off; uniform vec3 when; uniform float scale, width, range, eye;
  flat out vec2 a, b; flat out vec2 da, fa; flat out float w, pair; out vec2 p;
  vec3 look(vec3 q) { vec3 v = q * scale + off; float x = v.x * cam.x + v.z * cam.y, z = v.z * cam.x - v.x * cam.y; return vec3(origin.x + x, origin.y - (v.y * cam.z - z * cam.w), z * cam.z + v.y * cam.w); }
  void main() {
    float t = when.x, old = t - when.y - when.z, s0 = A.w, s1 = B.w;
    if (F.x < .5 || s0 > t || s1 < old) { gl_Position = vec4(2., 2., 2., 1.); return; }
    vec3 P = A.xyz, Q = B.xyz; float d = max(s1 - s0, 1e-9), u0 = clamp((old - s0) / d, 0., 1.), u1 = clamp((t - s0) / d, 0., 1.);
    vec3 m = look(mix(P, Q, u0)), n = look(mix(P, Q, u1)); float big = 1.;
    if (eye > 0.) {                                 // in perspective, from this far in front of the page. Nothing behind the eye
      if (max(m.z, n.z) > eye * .9) { gl_Position = vec4(2., 2., 2., 1.); return; }
      float f = eye / (eye - m.z), g = eye / (eye - n.z); m.xy = res * .5 + (m.xy - res * .5) * f; n.xy = res * .5 + (n.xy - res * .5) * g; big = (f + g) * .5;
    }
    a = m.xy; b = n.xy; da = (vec2(m.z, n.z) - off.z * cam.x * cam.z) / (range * scale); pair = F.z; w = width * F.y * 255. / 64. * big;
    fa = clamp((mix(vec2(s0), vec2(s1), vec2(u0, u1)) - old) / max(when.z, 1e-6), 0., 1.);
    vec2 k = b - a; float L = length(k); k = L > 1e-4 ? k / L : vec2(1., 0.);
    vec2 c = vec2(gl_VertexID & 1, gl_VertexID >> 1) * 2. - 1.; float e = w * .5 + 1.;
    p = (c.x < 0. ? a : b) + k * c.x * e + vec2(-k.y, k.x) * c.y * e;
    gl_Position = vec4(p / res * vec2(2., -2.) + vec2(-1., 1.), 0., 1.);
  }`, FS = `#version 300 es
  precision highp float;
  flat in vec2 a, b; flat in vec2 da, fa; flat in float w, pair; in vec2 p; uniform vec3 sky, near, far, near2, far2; uniform float alpha; out vec4 o;
  void main() {
    vec2 k = b - a; float h = clamp(dot(p - a, k) / max(dot(k, k), 1e-6), 0., 1.), f = mix(fa.x, fa.y, h), z = clamp(.5 + .5 * mix(da.x, da.y, h), 0., 1.);
    float cover = clamp(w * .5 * (.35 + .65 * f) - length(p - a - k * h) + .5, 0., 1.);
    o = vec4(mix(sky, pair > .5 ? mix(far2, near2, z) : mix(far, near, z), cover * f * f * alpha), 1.);
  }`;
  const make = (type, src) => { const s = gl.createShader(type); gl.shaderSource(s, src); gl.compileShader(s); if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw Error(gl.getShaderInfoLog(s)); return s; };
  const pr = gl.createProgram(); gl.attachShader(pr, make(gl.VERTEX_SHADER, VS)); gl.attachShader(pr, make(gl.FRAGMENT_SHADER, FS)); gl.linkProgram(pr); gl.useProgram(pr);
  const U = new Proxy({}, { get: (o, k) => o[k] ??= gl.getUniformLocation(pr, k) }), rgb = h => [1, 3, 5].map(i => parseInt(h.slice(i, i + 2), 16) / 255);
  gl.enable(gl.BLEND); gl.blendEquation(gl.MAX); for (const i of [0, 1, 2]) { gl.enableVertexAttribArray(i); gl.vertexAttribDivisor(i, 1); }
  let W = 1, H = 1, dpr = 1;
  return {
    GOLD: '#ffd36b', CORAL: '#ff6d5e',
    canvas, pack: Ink.pack,
    strip(buffer, count, live) { const id = live?.id ?? gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, id); gl.bufferData(gl.ARRAY_BUFFER, buffer, live ? gl.DYNAMIC_DRAW : gl.STATIC_DRAW); return { id, count }; },
    free(s) { gl.deleteBuffer(s.id); },
    begin(sky, size) {                              // size: { width, height } for a canvas that is not on the page
      const r = size ?? canvas.getBoundingClientRect(); dpr = Math.min(2, devicePixelRatio || 1); W = r.width; H = r.height; const w = Math.round(W * dpr), h = Math.round(H * dpr); if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
      gl.viewport(0, 0, w, h); const c = rgb(sky); gl.clearColor(...c, 1); gl.clear(gl.COLOR_BUFFER_BIT); gl.uniform3fv(U.sky, c); gl.uniform2f(U.res, w, h); gl.uniform1f(U.eye, Ink.eye * h); return { W, H };
    },
    // Lengths in CSS pixels; x, y is the point the camera turns about, dx, dy, dz the strip's offset from it. A strip's color does not depend on its dz.
    draw(s, { t, life, fade, x, y, dx = 0, dy = 0, dz = 0, scale, yaw = 0, pitch = 0, width, range, alpha = 1, near, far, near2 = near, far2 = far, from = 0, count = s.count }) {
      gl.bindBuffer(gl.ARRAY_BUFFER, s.id); const o = 20 * from;
      gl.vertexAttribPointer(0, 4, gl.FLOAT, false, 20, o); gl.vertexAttribPointer(1, 4, gl.FLOAT, false, 20, o + 20); gl.vertexAttribPointer(2, 4, gl.UNSIGNED_BYTE, true, 20, o + 16);
      gl.uniform4f(U.cam, Math.cos(yaw), Math.sin(yaw), Math.cos(pitch), Math.sin(pitch)); gl.uniform2f(U.origin, x * dpr, y * dpr); gl.uniform3f(U.off, dx * dpr, dy * dpr, dz * dpr);
      gl.uniform3f(U.when, t, life, fade); gl.uniform1f(U.scale, scale * dpr); gl.uniform1f(U.width, width * dpr); gl.uniform1f(U.range, range); gl.uniform1f(U.alpha, alpha);
      gl.uniform3fv(U.near, rgb(near)); gl.uniform3fv(U.far, rgb(far)); gl.uniform3fv(U.near2, rgb(near2)); gl.uniform3fv(U.far2, rgb(far2));
      gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, count - 1);
    },
  };
};
Ink.eye = 0;                                               // how far off the eye is, in heights of the canvas. 0 is infinitely far: no perspective, which is how the letters are solved
// Points for a strip, to be filled one by one.
Ink.pack = n => { const buf = new ArrayBuffer(20 * n), f = new Float32Array(buf), u = new Uint8Array(buf); let k = 0; return { put(x, y, z, t, joined, size = 1, pair = 0) { f[5 * k] = x; f[5 * k + 1] = y; f[5 * k + 2] = z; f[5 * k + 3] = t; u[20 * k + 16] = joined ? 255 : 0; u[20 * k + 17] = Math.min(255, size * 64); u[20 * k + 18] = pair ? 255 : 0; k++; }, get buffer() { return buf; }, get count() { return k; } }; };
// Drag to turn the camera; let go and it springs back to head-on. sideways: turn only that way. scrolls: up and down on the keyboard are left to the page.
// back: glide back instead, taking this many seconds from as far round as it goes, and less from nearer.
globalThis.Tilt = (el, { onGrab = () => {}, onTap = () => {}, sideways = false, scrolls = sideways, back = 0 } = {}) => {
  const s = { yaw: 0, pitch: 0, held: null }, soft = (x, lim) => lim * Math.tanh(x / lim); let vy = 0, vp = 0, home = null;
  const grab = (x, y) => { onGrab(s); home = null; vy = vp = 0; s.held = { x, y, yaw: s.yaw, pitch: s.pitch, moved: false }; el.classList.add('held'); }, drop = () => { if (back && s.held) home = { yaw: s.yaw, pitch: s.pitch, at: 0, long: back * Math.sqrt(Math.min(1, Math.hypot(s.yaw / 1.5, s.pitch / 1.1))) }; s.held = null; el.classList.remove('held'); };
  el.addEventListener('pointerdown', e => { if (e.button) return; grab(e.clientX, e.clientY); try { el.setPointerCapture(e.pointerId); } catch { } });
  el.addEventListener('pointermove', e => { const h = s.held; if (!h) return; const dx = e.clientX - h.x, dy = e.clientY - h.y; if (Math.hypot(dx, dy) > 5) h.moved = true; if (!h.moved) return; s.yaw = soft(h.yaw + dx / Math.min(el.clientWidth, 700) * 2.6, 1.5); if (!sideways) s.pitch = soft(h.pitch + dy / 420, 1.1); });
  el.addEventListener('pointerup', e => { if (s.held && !s.held.moved) onTap(e); drop(); }); el.addEventListener('pointercancel', drop); el.addEventListener('lostpointercapture', drop);
  el.addEventListener('keydown', e => { const d = { ArrowLeft: [-.12, 0], ArrowRight: [.12, 0], ArrowUp: [0, -.1], ArrowDown: [0, .1] }[e.key]; if (!d || (scrolls && d[1])) return; e.preventDefault(); if (!s.held) grab(0, 0); s.yaw = soft(s.yaw + d[0], 1.5); s.pitch = soft(s.pitch + d[1], 1.1); });
  el.addEventListener('keyup', drop); el.addEventListener('blur', drop);
  s.step = dt => {
    if (s.held) return; if (back) { if (!home) return; home.at += dt; const f = Math.min(1, home.at / (home.long || 1e-6)), left = 1 - f * f * (3 - 2 * f); s.yaw = home.yaw * left; s.pitch = home.pitch * left; if (f === 1) home = null; return; }
    for (let i = 0; i < 4; i++) { const h = dt / 4; vy += (-95 * s.yaw - 11 * vy) * h; s.yaw += vy * h; vp += (-95 * s.pitch - 11 * vp) * h; s.pitch += vp * h; }
  };
  return s;
};
