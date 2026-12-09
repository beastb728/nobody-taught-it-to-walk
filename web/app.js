import * as THREE from 'three'
import {OrbitControls} from './vendor/OrbitControls.js'
const $ = s => document.querySelector(s), $$ = s => [...document.querySelectorAll(s)]
const LEGS = ['front-left', 'back-left', 'back-right', 'front-right'], SKY = 0xb9c3ea
const SKIN = [0x4f9be8, 0x9a6be8, 0xff6a2b]          // race: early, middle, newest

// ---------- scene ----------
THREE.Object3D.DEFAULT_UP.set(0, 0, 1)
const gl = new THREE.WebGLRenderer({canvas: $('#view'), antialias: true})
gl.setPixelRatio(Math.min(devicePixelRatio, 1.5)); gl.shadowMap.enabled = true; gl.shadowMap.type = THREE.PCFSoftShadowMap
const scene = new THREE.Scene(); scene.background = new THREE.Color(SKY); scene.fog = new THREE.Fog(SKY, 10, 24)
const cam = new THREE.PerspectiveCamera(42, 1, .05, 60); cam.position.set(-2.6, -4.6, 3)
const orbit = new OrbitControls(cam, gl.domElement)
Object.assign(orbit, {enableDamping: true, maxPolarAngle: 1.45, minDistance: 1.5, maxDistance: 16})
scene.add(new THREE.HemisphereLight(0xe8ecff, 0x6a5f9a, 1.7))
const sun = new THREE.DirectionalLight(0xfff1dc, 2.6); sun.castShadow = true; sun.shadow.mapSize.set(2048, 2048)
Object.assign(sun.shadow.camera, {left: -5, right: 5, top: 5, bottom: -5, far: 20}); sun.shadow.bias = -.0006; sun.shadow.normalBias = .02
scene.add(sun, sun.target)
const world = new THREE.Group(); scene.add(world)
let N = 121, HALF = 6, H = new Float32Array(N * N)
const landGeo = new THREE.PlaneGeometry(12, 12, N - 1, N - 1)
landGeo.setAttribute('color', new THREE.BufferAttribute(new Float32Array(N * N * 3), 3))
const land = new THREE.Mesh(landGeo, new THREE.MeshStandardMaterial({vertexColors: true, roughness: .95, flatShading: true}))
land.receiveShadow = land.castShadow = true; world.add(land)
const slab = new THREE.Mesh(new THREE.BoxGeometry(12, 12, .5), new THREE.MeshStandardMaterial({color: 0x57508c})); slab.position.z = -1.2; world.add(slab)
const grid = new THREE.GridHelper(12, 12, 0x6d66a8, 0x6d66a8); grid.rotation.x = Math.PI / 2; grid.position.z = .004
grid.material.transparent = true; grid.material.opacity = .28; world.add(grid)
let iceOn = false
function paint() {
  const p = landGeo.attributes.position, c = landGeo.attributes.color, k = new THREE.Color()
  const base = new THREE.Color(iceOn ? 0xd6f1fb : 0xa9a3dc), high = new THREE.Color(0xf6e2b8), low = new THREE.Color(0x2b2550)
  for (let j = 0; j < N; j++) for (let i = 0; i < N; i++) {          // three's rows run from +y down
    const v = j * N + i, h = H[(N - 1 - j) * N + i]
    p.setZ(v, h); k.copy(base).lerp(h > 0 ? high : low, Math.min(1, h > 0 ? h * 2.2 : -h * 1.6)); c.setXYZ(v, k.r, k.g, k.b)
  }
  p.needsUpdate = c.needsUpdate = true; landGeo.computeVertexNormals(); landGeo.computeBoundingSphere()
  land.material.roughness = iceOn ? .15 : .95
}
const beacons = [0, 1, 2].map(() => {
  const g = new THREE.Group(), m = new THREE.MeshBasicMaterial({color: 0xe0246f, transparent: true, opacity: .85})
  const ring = new THREE.Mesh(new THREE.TorusGeometry(.32, .025, 8, 40), m), pin = new THREE.Mesh(new THREE.OctahedronGeometry(.1), m)
  pin.position.z = .6; g.add(ring, pin); g.pin = pin; world.add(g); return g })
const rockMesh = [...Array(6)].map(() => { const m = new THREE.Mesh(new THREE.IcosahedronGeometry(.165, 1), new THREE.MeshStandardMaterial({color: 0x5b5470, flatShading: true})); m.castShadow = true; m.visible = false; world.add(m); return m })

// ---------- the creature ----------
function limb(len, r, mat) { const m = new THREE.Mesh(new THREE.CapsuleGeometry(r, len, 6, 14), mat); m.castShadow = true; return m }
class Blob {
  constructor(color) {
    const jelly = this.mat = new THREE.MeshPhysicalMaterial({color, roughness: .22, clearcoat: 1, clearcoatRoughness: .15, transparent: true, opacity: .9, emissive: color, emissiveIntensity: .16})
    this.g = new THREE.Group(); world.add(this.g)
    this.skin = new THREE.Mesh(new THREE.SphereGeometry(1, 40, 28), jelly); this.skin.castShadow = true; this.g.add(this.skin)
    this.eyes = new THREE.Group(); this.g.add(this.eyes)
    for (const s of [-1, 1]) {
      const e = new THREE.Mesh(new THREE.SphereGeometry(.052, 18, 14), new THREE.MeshStandardMaterial({color: 0xffffff, roughness: .2}))
      const p = new THREE.Mesh(new THREE.SphereGeometry(.028, 14, 10), new THREE.MeshStandardMaterial({color: 0x1c1a3b, roughness: .1}))
      e.position.set(.185, s * .075, .075); p.position.x = .032; e.add(p); this.eyes.add(e) }
    this.hips = []; this.knees = []; this.alive = [1, 1, 1, 1]; this.squash = 0; this.sv = 0; this.lz = 0; this.lv = 0; this.look = 0
    for (let k = 0; k < 4; k++) {
      const a = Math.PI / 4 + k * Math.PI / 2, mount = new THREE.Group(), hip = new THREE.Group(), knee = new THREE.Group()
      mount.position.set(.17 * Math.cos(a), .17 * Math.sin(a), 0); mount.rotation.z = a
      const up = limb(.15, .05, jelly); up.rotation.z = Math.PI / 2; up.position.x = .075
      const lo = limb(.25, .044, jelly); lo.position.set(.05, 0, -.115); lo.rotation.set(Math.PI / 2, 0, 0); lo.rotation.order = 'YXZ'; lo.rotation.y = -Math.atan2(.1, .23)
      knee.position.x = .15; knee.add(lo); hip.add(up, knee); mount.add(hip); this.g.add(mount); this.hips.push(hip); this.knees.push(knee) }
  }
  pose(q, alive, target, dt) {
    this.g.position.set(q[0], q[1], q[2]); this.g.quaternion.set(q[4], q[5], q[6], q[3])
    const v = (q[2] - this.lz) / dt, acc = THREE.MathUtils.clamp((v - this.lv) / dt, -40, 40); this.lz = q[2]; this.lv = v
    this.sv += (-260 * this.squash - 13 * this.sv - acc * .5) * dt; this.squash = THREE.MathUtils.clamp(this.squash + this.sv * dt, -.28, .28)
    const s = 1 + this.squash, w = 1 / Math.sqrt(s); this.skin.scale.set(.235 * w, .235 * w, .15 * s)
    const d = new THREE.Vector3(target[0], target[1], q[2]).sub(this.g.position).applyQuaternion(this.g.quaternion.clone().invert())
    let da = Math.atan2(d.y, d.x) - this.look; da = Math.atan2(Math.sin(da), Math.cos(da)); this.look += da * Math.min(1, dt * 7); this.eyes.rotation.z = this.look
    for (let k = 0; k < 4; k++) {
      this.hips[k].rotation.z = q[7 + 2 * k]; this.knees[k].rotation.y = q[8 + 2 * k]
      if (this.alive[k] && !alive[k] && this.g.visible) tear(this.hips[k])
      this.hips[k].visible = !!alive[k]; this.alive[k] = alive[k] }
  }
}
const debris = []
function tear(hip) {
  const m = hip.clone(); hip.updateWorldMatrix(true, false); world.updateWorldMatrix(true, false)
  world.worldToLocal(hip.getWorldPosition(m.position)); hip.getWorldQuaternion(m.quaternion); m.visible = true; world.add(m)
  const out = new THREE.Vector3(1, 0, 0).applyQuaternion(m.quaternion)
  debris.push({m, v: out.multiplyScalar(1.8).setZ(2.4), life: 4}) }
const blobs = SKIN.map(c => new Blob(c)); blobs.forEach(b => b.g.visible = false)
const tags = SKIN.map(() => { const d = document.createElement('div'); d.className = 'tag'; d.hidden = true; $('#tags').append(d); return d })

// ---------- link to the server ----------
let ws, prev = null, cur = null, tCur = 0, mode = '', lapse = 0
const say = o => ws?.readyState === 1 && ws.send(JSON.stringify(o))
function connect() {
  ws = new WebSocket(`ws://${location.host}/ws`)
  ws.onmessage = e => { const m = JSON.parse(e.data)
    if (m.land) { const b = Uint8Array.from(atob(m.land), c => c.charCodeAt(0)); H = Float32Array.from(new Int16Array(b.buffer), v => v / 1000); paint() }
    else if (m.snaps) brains(m)
    else { prev = cur; cur = m; tCur = performance.now(); hud(m) } }
  ws.onclose = () => { $('#status').textContent = 'The world stopped. Run ./run.sh to bring it back.'; setTimeout(connect, 1500) } }
connect()

// ---------- panels ----------
const NS = 'http://www.w3.org/2000/svg'
const el = (t, a, p) => { const e = document.createElementNS(NS, t); for (const k in a) e.setAttribute(k, a[k]); p?.append(e); return e }
const legUI = LEGS.map((name, k) => {                                // drawn from above, front at the top
  const a = -(Math.PI / 4 + k * Math.PI / 2) - Math.PI / 2, x = Math.cos(a), y = Math.sin(a)
  const g = el('g', {tabindex: 0, role: 'button'}, $('#body')), L = {x1: 34 * x, y1: 34 * y, x2: 76 * x, y2: 76 * y, 'stroke-linecap': 'round'}
  const rim = el('line', {...L, class: 'rim', stroke: '#1c1a3b', 'stroke-width': 25}, g); el('line', {...L, stroke: '#fff', 'stroke-width': 21}, g)
  const fill = el('line', {...L, stroke: '#ff6a2b', 'stroke-width': 21}, g)
  const rip = () => say({op: 'leg', k}); g.onclick = rip; g.onkeydown = e => (e.key === 'Enter' || e.key === ' ') && (e.preventDefault(), rip())
  return {g, rim, fill} })
el('circle', {r: 36, fill: '#ff6a2b', stroke: '#1c1a3b', 'stroke-width': 2}, $('#body'))
for (const x of [-11, 11]) { el('circle', {cx: x, cy: -21, r: 7, fill: '#fff'}, $('#body')); el('circle', {cx: x, cy: -23, r: 3.6, fill: '#1c1a3b'}, $('#body')) }
const nctx = $('#neurons').getContext('2d')
function cells(v, y, h, scale, cols) { const w = 256 / cols; v.forEach((a, i) => { const t = Math.min(1, Math.abs(a) * scale)
  nctx.fillStyle = a > 0 ? `rgba(255,106,43,${t})` : `rgba(90,160,255,${t})`; nctx.fillRect((i % cols) * w, y + (i / cols | 0) * h, w - 1, h - 1) }) }
let lastHud = 0
function hud(m) {
  if (m.mode !== mode) { mode = m.mode; $$('[data-go]').forEach(b => b.setAttribute('aria-pressed', b.dataset.go === (mode === 'free' ? 'flat' : mode))); $('#brain').disabled = $('#lapse').disabled = mode === 'race' }
  if (m.ice !== iceOn) { iceOn = m.ice; paint() }
  if (performance.now() - lastHud < 100) return; lastHud = performance.now()
  const me = m.c[m.c.length - 1], b = m.mind
  $('#status').textContent = mode === 'race' ? `Race clock ${m.clock.toFixed(1)} s` : `Generation ${me.gen}. Reached ${me.arrived}, fell ${me.falls}.` + (me.down ? ' It’s down!' : '')
  legUI.forEach((u, k) => { u.fill.setAttribute('stroke-opacity', b.legs[k]); u.rim.setAttribute('stroke-dasharray', me.alive[k] ? 'none' : '5 9')
    u.g.setAttribute('aria-label', `${LEGS[k]} leg, ${me.alive[k] ? 'attached' : 'ripped off'}`) })
  const gone = LEGS.filter((_, k) => b.legs[k] < .5), lost = LEGS.filter((_, k) => !me.alive[k])
  $('#belief').textContent = me.down ? 'It’s been knocked over. It will get a fresh start in a second.' : gone.length ? `“My ${gone.join(' and ')} leg${gone.length > 1 ? 's are' : ' is'} gone.”` : lost.length ? 'It hasn’t noticed yet…' : '“All four legs are working.”'
  $('#fric').textContent = Math.max(0, b.fric).toFixed(2); $('#grav').textContent = b.grav.toFixed(2) + ' g'; $('#speed').textContent = me.speed.toFixed(1) + ' m/s'
  nctx.fillStyle = '#1c1a3b'; nctx.fillRect(0, 0, 256, 76); cells(b.mem, 2, 12, .6, 32); cells(b.hid, 30, 12, .6, 32); cells(b.act, 58, 16, .8, 8)
  if (m.course && mode !== 'free') genes(m.course.genes, `This course: it wins ${Math.round(m.course.p * 100)}% of the time.`) }
function genes(g, text) { $('#genes').innerHTML = Object.entries(g).map(([k, v]) => `<div class="gene"><span>${k}</span><b><i style="width:${v * 100}%"></i></b><span>${Math.round(v * 100)}%</span></div>`).join(''); $('#rival').textContent = text }
function brains(m) {
  const s = $('#brain'), v = s.value
  if (s.options.length !== m.snaps.length + 1) { s.innerHTML = '<option value="latest">Newest</option>' + m.snaps.map(g => `<option value="${g}">Generation ${g}${g ? '' : ' (newborn)'}</option>`).join(''); s.value = v }
  $('#train').textContent = m.training ? 'Stop training' : 'Keep training'; $('#train').onclick = () => { say({op: 'train', on: !m.training}); $('#train').textContent = 'One moment…' } }
const SERIES = [['flat', 'Flat', '--a'], ['course', 'Courses', '--b'], ['limp', 'Three legs', '--c']]
let rows = []
async function curves() {
  try { rows = await (await fetch('/metrics')).json() } catch { return }
  if (!rows.length) return
  const last = rows.at(-1), max = last.steps, c = $('#chart'), x = s => 26 + 230 * s / max, y = v => 100 - 92 * v; c.innerHTML = ''
  for (const v of [0, .5, 1]) { el('line', {x1: 26, x2: 256, y1: y(v), y2: y(v), stroke: '#d9d7ea'}, c); el('text', {x: 0, y: y(v) + 3}, c).textContent = v * 100 + '%' }
  el('text', {x: 26, y: 116}, c).textContent = '0'; el('text', {x: 256, y: 116, 'text-anchor': 'end'}, c).textContent = (max / 1e6).toFixed(1) + 'M steps'
  SERIES.forEach(([k, , col]) => el('polyline', {points: rows.map(r => `${x(r.steps)},${y(r[k])}`).join(' '), fill: 'none', style: `stroke:var(${col})`, 'stroke-width': 2, 'stroke-linejoin': 'round'}, c))
  const cross = el('line', {y1: 8, y2: 100, stroke: '#1c1a3b', visibility: 'hidden'}, c)
  const legend = r => $('#legend').innerHTML = SERIES.map(([k, n, col]) => `<span><i style="background:var(${col})"></i>${n} ${Math.round(r[k] * 100)}%</span>`).join('')
  legend(last)
  c.onpointermove = e => { const b = c.getBoundingClientRect(), s = ((e.clientX - b.left) / b.width * 260 - 26) / 230 * max, r = rows.reduce((a, q) => Math.abs(q.steps - s) < Math.abs(a.steps - s) ? q : a)
    cross.setAttribute('x1', x(r.steps)); cross.setAttribute('x2', x(r.steps)); cross.setAttribute('visibility', 'visible'); legend(r); $('#tip').hidden = false; $('#tip').textContent = `At generation ${r.gen}` }
  c.onpointerleave = () => { cross.setAttribute('visibility', 'hidden'); legend(last); $('#tip').hidden = true }
  if (mode === 'free' || !mode) genes(last.genes, `${last.beaten} courses beaten, ${last.hopeless} scrapped as too hard.`) }
curves(); setInterval(curves, 6000)

// ---------- controls ----------
let tool = 'target'
const pick = t => { tool = t; $$('[data-tool]').forEach(b => b.setAttribute('aria-pressed', b.dataset.tool === t)) }
$$('[data-tool]').forEach(b => b.onclick = () => pick(b.dataset.tool))
const stopLapse = () => { clearInterval(lapse); lapse = 0; $('#lapse').textContent = 'Watch it grow up' }
$$('[data-go]').forEach(b => b.onclick = () => { stopLapse(); say({op: b.dataset.go}) })
const tilt = () => say({op: 'tilt', x: +$('#tx').value, y: +$('#ty').value})
$('#tx').oninput = $('#ty').oninput = tilt; $('#g').oninput = e => say({op: 'gravity', v: +e.target.value}); $('#ice').onchange = e => say({op: 'ice', on: e.target.checked})
$('#heal').onclick = () => { $('#tx').value = $('#ty').value = 0; $('#g').value = 9.8; $('#ice').checked = false; tilt(); say({op: 'gravity', v: 9.81}); say({op: 'ice', on: false}); say({op: 'heal'}); if (mode === 'free') say({op: 'flat'}) }
$('#brain').onchange = e => { stopLapse(); say({op: 'brain', v: e.target.value}) }
$('#lapse').onclick = () => {
  if (lapse) return stopLapse()
  const o = [...$('#brain').options].map(x => x.value).filter(v => v !== 'latest'), few = o.length > 9 ? [...o.slice(0, 7), o[o.length >> 1]] : o, seq = [...few, 'latest']; let i = 0
  const next = () => { if (i >= seq.length) return stopLapse(); $('#brain').value = seq[i]; say({op: 'brain', v: seq[i++]}); say({op: 'flat'}) }
  next(); lapse = setInterval(next, 8000); $('#lapse').textContent = 'Stop the time-lapse' }
const ray = new THREE.Raycaster(); let downAt = null
gl.domElement.onpointerdown = e => downAt = [e.clientX, e.clientY]
gl.domElement.onpointerup = e => {
  if (!downAt || e.button || Math.hypot(e.clientX - downAt[0], e.clientY - downAt[1]) > 5) return
  ray.setFromCamera(new THREE.Vector2(e.clientX / innerWidth * 2 - 1, 1 - e.clientY / innerHeight * 2), cam)
  const hit = ray.intersectObject(land)[0]; if (hit) { const p = world.worldToLocal(hit.point.clone()); say({op: tool, x: p.x, y: p.y}) } }
addEventListener('keydown', e => { if (/INPUT|SELECT/.test(e.target.tagName)) return
  const t = {t: 'target', w: 'wall', p: 'pit', b: 'boulder', s: 'shove'}[e.key]; if (t) pick(t); if ('1234'.includes(e.key)) say({op: 'leg', k: +e.key - 1}) })
const fit = () => { gl.setSize(innerWidth, innerHeight, false); cam.aspect = innerWidth / innerHeight; cam.updateProjectionMatrix() }
addEventListener('resize', fit); fit()

// ---------- every frame ----------
const focus = new THREE.Vector3(), down = new THREE.Vector3(0, 0, -1), v3 = new THREE.Vector3(), tq = new THREE.Quaternion(); let last = performance.now()
gl.setAnimationLoop(now => {
  const dt = Math.min(.05, Math.max(.001, (now - last) / 1000)); last = now
  if (cur) {
    const a = Math.min(1, (performance.now() - tCur) / 40), n = cur.c.length
    tq.setFromUnitVectors(new THREE.Vector3(Math.tan(cur.tilt[0]), Math.tan(cur.tilt[1]), -1).normalize(), down); world.quaternion.slerp(tq, Math.min(1, dt * 6))
    blobs.forEach((b, s) => {                                        // a lone creature always wears the orange skin
      const i = n === 1 ? (s === 2 ? 0 : -1) : s, c = cur.c[i]; b.g.visible = !!c; beacons[s].visible = !!c; tags[s].hidden = !c || n === 1; if (!c) return
      const p = prev?.c.length === n ? prev.c[i].q : c.q, jump = Math.hypot(p[0] - c.q[0], p[1] - c.q[1]) > .5
      const flip = p[3]*c.q[3] + p[4]*c.q[4] + p[5]*c.q[5] + p[6]*c.q[6] < 0
      b.pose(jump ? c.q : c.q.map((x, j) => { const y = flip && j > 2 && j < 7 ? -p[j] : p[j]; return y + (x - y) * a }), c.alive, c.target, dt)
      const t = beacons[s]; t.position.set(c.target[0], c.target[1], .03 + H[Math.round((c.target[1] + HALF) * 10) * N + Math.round((c.target[0] + HALF) * 10)]); t.pin.position.z = .6 + Math.sin(now / 350) * .07; t.pin.rotation.z = now / 700
      if (n > 1) { b.g.getWorldPosition(v3); v3.z += .42; v3.project(cam); tags[s].textContent = `Gen ${c.gen}` + (c.finish ? `: ${c.finish} s` : c.falls ? `, fell ${c.falls}×` : ''); tags[s].style.transform = `translate(${(v3.x + 1) / 2 * innerWidth}px,${(1 - v3.y) / 2 * innerHeight}px) translate(-50%,-100%)` } })
    rockMesh.forEach((m, i) => { const r = cur.rocks[i]; m.visible = !!r; if (r) { m.position.set(r[0], r[1], r[2]); m.quaternion.set(r[4], r[5], r[6], r[3]) } })
    v3.set(0, 0, 0); cur.c.forEach(c => v3.add(new THREE.Vector3(c.q[0], c.q[1], Math.max(0, c.q[2])))); v3.divideScalar(n).applyQuaternion(world.quaternion)
    const step = v3.sub(focus).multiplyScalar(Math.min(1, dt * 3)); focus.add(step); cam.position.add(step); orbit.target.copy(focus)
    sun.position.copy(focus).add(new THREE.Vector3(-3, 2.5, 7)); sun.target.position.copy(focus) }
  for (let i = debris.length - 1; i >= 0; i--) { const d = debris[i]; d.life -= dt; d.v.z -= 9.8 * dt; d.m.position.addScaledVector(d.v, dt); d.m.rotateY(6 * dt * (Math.abs(d.v.z) > .3))
    if (d.m.position.z < .06 && d.v.z < 0) { d.m.position.z = .06; d.v.set(d.v.x * .5, d.v.y * .5, -d.v.z * .35) } if (d.life < 0) { world.remove(d.m); debris.splice(i, 1) } }
  orbit.update(); gl.render(scene, cam) })
