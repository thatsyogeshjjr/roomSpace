// Environment library UI: import, progress, rename, delete, default, reprocess, preview (spec §7.5, FR-11).
import { createViewer } from './viewer.js';

const $ = s => document.querySelector(s);
const viewer = createViewer($('#viewer'));
let viewing = null;
let envs = [];

async function api(method, url, body) {
  const opts = { method };
  if (body instanceof FormData) opts.body = body;
  else if (body) { opts.body = JSON.stringify(body); opts.headers = { 'Content-Type': 'application/json' }; }
  const r = await fetch(url, opts);
  const data = await r.json().catch(() => ({}));
  if (!r.ok) throw Object.assign(new Error(data.message || r.statusText), { status: r.status, data });
  return data;
}

function el(tag, props = {}, ...children) {
  const e = Object.assign(document.createElement(tag), props);
  e.append(...children);
  return e;
}

async function refresh() {
  const [list, jobs] = await Promise.all([api('GET', '/api/environments'), api('GET', '/api/jobs')]);
  envs = list;
  const running = jobs.filter(j => j.status === 'running' || j.status === 'queued');
  const ul = $('#envs');
  ul.replaceChildren(...envs.map(m => renderEnv(m, running.find(j => j.env_id === m.id))));
  $('#status').textContent = running.length ? `preparing ${running.length} environment(s)…` : `${envs.length} environment(s)`;
  if (!viewing) {
    const first = envs.find(m => m.default && m.status === 'ready') || envs.find(m => m.status === 'ready');
    if (first) view(first);
  }
  if (running.length) setTimeout(refresh, 800);
}

function renderEnv(m, job) {
  const li = el('li', { className: 'env' + (m.id === viewing ? ' selected' : '') });
  if (m.status === 'ready') li.append(el('img', { src: `/env/${m.id}/scene/preview.jpg?t=${m.processing?.prepared_at}`, alt: `${m.name} preview` }));
  const status = job ? `${job.stage || 'queued'} ${Math.round(job.progress * 100)}%`
    : m.status === 'ready' ? (m.depth?.status === 'ok' ? 'ready · depth' : 'ready · rotation only') : m.status;
  li.append(el('div', { className: 'row' },
    el('span', { className: 'name', textContent: m.name + (m.default ? ' ★' : '') }),
    el('span', { className: 'muted', textContent: status })));
  if (m.error) li.append(el('div', { className: 'error', textContent: `failed at ${m.error.stage}: ${m.error.message}` }));
  const yaw = el('input', { type: 'number', step: 5, value: 0, title: 'Heading offset (degrees)', 'aria-label': 'Heading offset in degrees' });
  api('GET', `/env/${m.id}/settings.json`).then(s => { yaw.value = s.yaw_offset_deg; }).catch(() => {});
  yaw.onchange = async () => {
    await api('PATCH', `/api/environments/${m.id}`, { settings: { yaw_offset_deg: Number(yaw.value) } });
    if (m.id === viewing) view(m);
  };
  li.append(el('div', { className: 'row' },
    button('View', () => view(m), m.status !== 'ready'),
    button('Default', async () => { await api('POST', `/api/environments/${m.id}/default`); refresh(); }),
    button('Rename', async () => {
      const name = prompt('New name', m.name);
      if (name) { await api('PATCH', `/api/environments/${m.id}`, { name }); refresh(); }
    }),
    button('Reprocess', async () => { await api('POST', `/api/environments/${m.id}/reprocess`); refresh(); }, !!job),
    button('Delete', async () => {
      if (!confirm(`Delete "${m.name}"? Its source panorama and generated assets are removed.`)) return;
      await api('DELETE', `/api/environments/${m.id}`);
      if (viewing === m.id) viewing = null;
      refresh();
    }),
    el('label', { className: 'muted' }, 'yaw ', yaw)));
  return li;
}

function button(label, onclick, disabled = false) {
  return el('button', { textContent: label, onclick: () => Promise.resolve(onclick()).catch(e => alert(e.message)), disabled });
}

async function view(m) {
  viewing = m.id;
  const settings = await api('GET', `/env/${m.id}/settings.json`);
  await viewer.load(m.id, settings);
  document.querySelectorAll('.env').forEach((li, i) => li.classList.toggle('selected', envs[i]?.id === m.id));
  await api('POST', `/api/environments/${m.id}/select`).catch(() => {});
}

async function importFile(file, projection) {
  const form = new FormData();
  form.append('file', file);
  if (projection) form.append('projection', projection);
  $('#import-msg').textContent = `importing ${file.name}…`;
  try {
    await api('POST', '/api/environments', form);
    $('#import-msg').textContent = `${file.name} imported; preparing in the background`;
  } catch (e) {
    if (e.data?.stage === 'projection' && !projection &&
        confirm(`${e.message}\n\nImport it as an equirectangular panorama anyway?`)) return importFile(file, 'equirectangular');
    $('#import-msg').textContent = e.status === 409 ? `Already in the library (${e.data.id})` : `Import failed: ${e.message}`;
  }
  refresh();
}

const drop = $('#drop');
drop.onclick = e => { if (e.target === drop) $('#file').click(); };
drop.onkeydown = e => { if (e.key === 'Enter' || e.key === ' ') $('#file').click(); };
$('#file').onchange = e => [...e.target.files].forEach(f => importFile(f));
document.body.addEventListener('dragover', e => { e.preventDefault(); drop.classList.add('over'); });
document.body.addEventListener('dragleave', () => drop.classList.remove('over'));
document.body.addEventListener('drop', e => {
  e.preventDefault();
  drop.classList.remove('over');
  [...e.dataTransfer.files].forEach(f => importFile(f));
});

// --- live output panel (present when the host runs the live pipeline) -------------------------
let controlsInit = false;

function row(dt, dd, bad = false) {
  return [el('dt', { textContent: dt }), el('dd', { textContent: dd, className: bad ? 'bad' : '' })];
}

async function pollStatus() {
  let s;
  try { s = await api('GET', '/api/status'); } catch { return; } // library-only host: no live panel
  $('#live').hidden = false;
  if (!$('#preview').src) $('#preview').src = '/preview.mjpg';
  const vc = s.virtual_camera, ph = s.phone, seg = s.segmentation;
  $('#live-status').replaceChildren(
    ...row('Virtual camera', vc.active ? `active — ${vc.device}` : (vc.error || 'off'), !vc.active),
    ...row('Phone', ph.connected ? `${ph.device || 'connected'} (${ph.pose_source || '?'})` : 'not connected', !ph.connected),
    ...row('Session token', s.session_token),
    ...row('Tracking', s.tracking, s.tracking !== 'tracking'),
    ...row('Camera', s.camera),
    ...row('Environment', s.environment || 'none selected', !s.environment),
    ...(s.environment_error ? row('Problem', s.environment_error, true) : []),
    ...row('Matting', seg.available ? `${seg.model}, ${seg.inference_ms} ms${seg.frozen ? ' · nobody in view: frozen on last frame' : ''}`
      : `off — ${seg.error} (person hidden)`, !seg.available),
    ...row('Face guard', seg.face_guard || 'off (run python -m models.fetch)', !seg.face_guard),
    ...row('Output', `${s.output_size.join('×')} · ${s.fps} FPS · ${s.degrade} · motion ${s.motion}`, s.degrade !== 'full'),
    ...row('Stages (ms)', Object.entries(s.timings_ms).map(([k, v]) => `${k} ${v}`).join(' · ')));
  if (!controlsInit) {
    controlsInit = true;
    $('#fx-on').checked = s.postfx.enabled;
    $('#col-on').checked = s.colour.enabled;
    $('#col-strength').value = s.colour.strength;
    $('#fx-intensity').value = 1;
    $('#fx-rate').value = 1;
    $('#fx-blur').value = s.postfx.blur;
    $('#fx-pixelation').value = s.postfx.pixelation;
    $('#fx-compression').value = s.postfx.compression;
    $('#fx-motion-pix').value = s.postfx.motion_pixelation;
    $('#fx-motion-blur').value = s.postfx.motion_blur;
    $('#lk-relight').value = s.look.relight;
    $('#lk-wrap').value = s.look.light_wrap;
    $('#lk-dof').value = s.look.dof_sigma;
    $('#lk-decon').checked = s.look.decontaminate;
    $('#lk-sharp').checked = s.look.match_sharpness;
  }
}

const setting = body => api('POST', '/api/settings', body).catch(e => alert(e.message));
$('#fx-on').onchange = e => setting({ postfx: { enabled: e.target.checked } });
$('#fx-intensity').onchange = e => setting({ postfx: { intensity: Number(e.target.value) } });
$('#fx-rate').onchange = e => setting({ postfx: { event_rate: Number(e.target.value) } });
for (const [id, key] of [['fx-blur', 'blur'], ['fx-pixelation', 'pixelation'], ['fx-compression', 'compression'],
                         ['fx-motion-pix', 'motion_pixelation'], ['fx-motion-blur', 'motion_blur']]) {
  $('#' + id).onchange = e => setting({ postfx: { [key]: Number(e.target.value) } });
}
$('#person-photo').onchange = async e => {
  const form = new FormData();
  form.append('file', e.target.files[0]);
  $('#person-msg').textContent = 'learning…';
  try {
    await api('POST', '/api/person-photo', form);
    $('#person-msg').textContent = 'Learnt your head shape and colours from the photo.';
  } catch (err) {
    $('#person-msg').textContent = `Could not use that photo: ${err.message}`;
  }
};
for (const [id, key] of [['lk-relight', 'relight'], ['lk-wrap', 'light_wrap'], ['lk-dof', 'dof_sigma']]) {
  $('#' + id).onchange = e => setting({ look: { [key]: Number(e.target.value) } });
}
$('#lk-decon').onchange = e => setting({ look: { decontaminate: e.target.checked } });
$('#lk-sharp').onchange = e => setting({ look: { match_sharpness: e.target.checked } });
$('#col-on').onchange = e => setting({ colour: { enabled: e.target.checked } });
$('#col-strength').onchange = e => setting({ colour: { strength: Number(e.target.value) } });
$('#mv-scale').onchange = e => setting({ render: { movement_scale: Number(e.target.value) } });
$('#recenter').onclick = () => api('POST', '/api/recenter');
$('#vcam').onclick = () => api('POST', '/api/virtual-camera/start').then(pollStatus);

refresh();
pollStatus();
setInterval(pollStatus, 1000);
export { viewer };
