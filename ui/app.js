const FIELDS = [
  {
    id: 'job',
    title: 'Job',
    blurb: 'Name, device, and where checkpoints / cache / samples are written.',
    open: true,
    keys: [
      ['job.name', 'Job name', 'text'],
      ['job.device', 'Device', 'select', ['cuda', 'cpu']],
      ['job.output_path', 'Output path', 'text'],
    ],
  },
  {
    id: 'dataset',
    title: 'Dataset',
    blurb: 'Pick the audio folder. Chunking / normalize affect preprocess (DAV). Captions & trigger live in song.txt on the Datasets page.',
    open: true,
    keys: [
      ['dataset.chunk_seconds', 'Chunk duration (s)', 'number'],
      ['dataset.chunk_overlap_seconds', 'Chunk overlap (s)', 'number'],
      ['dataset.normalize', 'Audio normalize', 'select', ['none', 'peak', 'lufs']],
      ['dataset.vocal_forward', 'Vocal-forward (Demucs)', 'bool'],
    ],
    advanced: {
      title: 'Dataset advanced',
      open: false,
      keys: [
        ['dataset.sample_rate', 'Sample rate', 'number'],
        ['dataset.caption_dropout_rate', 'Caption dropout', 'number'],
        ['dataset.shuffle', 'Shuffle chunks', 'bool'],
        ['dataset.normalize_peak_db', 'Peak target dBFS', 'number'],
        ['dataset.normalize_lufs', 'LUFS target', 'number'],
        ['dataset.lyrics_fallback', 'Default lyrics fallback', 'textarea'],
        ['dataset.extensions', 'Audio extensions (comma)', 'list'],
        ['trigger.caption_template', 'Fallback caption template', 'textarea'],
      ],
    },
  },
  {
    id: 'preprocess',
    title: 'Preprocess / VRAM',
    blurb: 'Only matters when the cache is built or rebuilt. Use the VRAM benchmark below after saving.',
    open: true,
    keys: [
      ['preprocess.dav_window_seconds', 'DAV window seconds (0=auto)', 'number'],
      ['preprocess.target_vram_fraction', 'Auto target VRAM fraction', 'number'],
      ['preprocess.text_offload', 'Text Hybrid-LM offload', 'select', ['auto', 'gpu', 'kv', 'layers']],
    ],
    advanced: {
      title: 'Preprocess advanced',
      open: false,
      keys: [
        ['preprocess.dav_invert_steps', 'DAV invert steps', 'number'],
        ['preprocess.allow_cpu_overflow', 'Allow CPU overflow on DAV OOM', 'bool'],
      ],
    },
  },
  {
    id: 'network',
    title: 'Network (LoRA)',
    blurb: 'Which DiT layers get LoRA adapters. Rank 32 / alpha 32 is the usual Music 3 starting point.',
    open: true,
    keys: [
      ['network.linear_rank', 'Linear rank', 'number'],
      ['network.linear_alpha', 'Linear alpha', 'number'],
      ['network.dropout', 'Dropout', 'number'],
    ],
    advanced: {
      title: 'Module targeting',
      open: false,
      keys: [
        ['network.type', 'Type', 'select', ['lora']],
        ['network.target_modules', 'Target modules (comma)', 'list'],
        ['network.only_if_contains', 'only_if_contains', 'list'],
        ['network.ignore_if_contains', 'ignore_if_contains', 'list'],
      ],
    },
  },
  {
    id: 'train',
    title: 'Training',
    blurb: 'How long and how hard to train. Crop seconds is the biggest speed knob after cache is ready.',
    open: true,
    keys: [
      ['train.steps', 'Steps', 'number'],
      ['train.learning_rate', 'Learning rate', 'number'],
      ['train.batch_size', 'Batch size', 'number'],
      ['train.gradient_accumulation', 'Gradient accumulation', 'number'],
      ['train.train_crop_seconds', 'Train crop seconds (0=full)', 'number'],
      ['train.gradient_checkpointing', 'Gradient checkpointing', 'bool'],
      ['train.auto_resume', 'Auto-resume latest checkpoint', 'bool'],
      ['train.skip_preprocess_if_cached', 'Skip preprocess if cache fresh', 'bool'],
    ],
    advanced: {
      title: 'Training advanced',
      open: false,
      keys: [
        ['train.epochs', 'Epochs (optional)', 'number'],
        ['train.lr_scheduler', 'LR scheduler', 'select', ['constant', 'cosine', 'linear']],
        ['train.warmup_steps', 'Warmup steps', 'number'],
        ['train.optimizer', 'Optimizer', 'select', ['adamw8bit', 'adamw', 'adafactor']],
        ['train.weight_decay', 'Weight decay', 'number'],
        ['train.max_grad_norm', 'Max grad norm', 'number'],
        ['train.dtype', 'Train dtype', 'select', ['bf16', 'fp16', 'fp32']],
        ['train.crop_coverage', 'Crop coverage sampling', 'bool'],
        ['train.allow_tf32', 'Allow TF32 (Ampere+ speed)', 'bool'],
        ['train.ema_decay', 'EMA decay (0=off)', 'number'],
        ['train.early_stop_patience', 'Early stop patience (0=off)', 'number'],
        ['train.holdout_fraction', 'Holdout fraction (0=off)', 'number'],
        ['train.holdout_every_n_steps', 'Holdout every N steps', 'number'],
        ['train.resume_from', 'Resume from LoRA (blank=auto)', 'text'],
        ['train.force_preprocess', 'Force full preprocess', 'bool'],
        ['train.force_dav', 'Force DAV redo (keep text)', 'bool'],
        ['train.cache_text_embeddings', 'Cache text embeddings', 'bool'],
        ['train.unload_text_encoder', 'Unload text encoder after cache', 'bool'],
        ['train.noise_scheduler', 'Noise scheduler', 'select', ['flowmatch']],
        ['train.timestep_sampling', 'Timestep sampling', 'select', ['sigmoid', 'uniform', 'shift']],
        ['train.sigmoid_scale', 'Sigmoid scale', 'number'],
        ['train.shift', 'Flow shift', 'number'],
        ['train.seed', 'Seed', 'number'],
      ],
    },
  },
  {
    id: 'save',
    title: 'Checkpoints / best',
    blurb: 'Periodic step saves + Side-Step-style best LoRA from the MA loss filter.',
    open: true,
    keys: [
      ['save.every_n_steps', 'Save every N steps', 'number'],
      ['save.keep_best', 'Keep best LoRA (MA filter)', 'bool'],
      ['save.copy_to_comfy', 'Copy latest to ComfyUI', 'bool'],
      ['save.copy_best_to_comfy', 'Copy best to ComfyUI', 'bool'],
    ],
    advanced: {
      title: 'Save advanced',
      open: false,
      keys: [
        ['save.max_checkpoints', 'Max step checkpoints', 'number'],
        ['save.dtype', 'Save dtype', 'select', ['bf16', 'fp16', 'fp32']],
        ['save.best_after_steps', 'Best tracking starts after step', 'number'],
        ['save.best_ma_window', 'Best MA window (steps)', 'number'],
        ['save.best_min_delta', 'Best min improvement Δ', 'number'],
        ['save.best_metric', 'Best metric', 'select', ['train_ma', 'holdout']],
        ['save.save_ema', 'Also save EMA best when EMA on', 'bool'],
      ],
    },
  },
  {
    id: 'sample',
    title: 'Mid-train samples',
    blurb: 'Short WAVs during training so you can hear progress without opening ComfyUI. Add multiple prompts below.',
    open: false,
    keys: [
      ['sample.disable', 'Disable sampling', 'bool'],
      ['sample.every_n_steps', 'Sample every N steps', 'number'],
      ['sample.duration_seconds', 'Sample duration (s)', 'number'],
      ['sample.sample_first', 'Also sample at step 1', 'bool'],
    ],
    advanced: {
      title: 'Sample advanced',
      open: false,
      keys: [
        ['sample.cfg', 'CFG', 'number'],
        ['sample.sampler_steps', 'Sampler steps', 'number'],
        ['sample.seed', 'Sample seed', 'number'],
      ],
    },
  },
  {
    id: 'model',
    title: 'Model paths',
    blurb: 'fp16 DiT + Hybrid-LM + DAV. Defaults come from Settings; override per job if needed.',
    open: false,
    keys: [
      ['model.dit_path', 'DiT (fp16 only)', 'text'],
      ['model.text_encoder_path', 'Text encoder', 'text'],
      ['model.vae_path', 'DAV VAE', 'text'],
      ['model.dav_encoder_path', 'Optional dav.pth encoder', 'text'],
      ['model.low_vram', 'Low VRAM mode', 'bool'],
    ],
  },
  {
    id: 'logging',
    title: 'Logging',
    blurb: 'Console / chart cadence. TensorBoard is optional.',
    open: false,
    keys: [
      ['logging.every_n_steps', 'Log every N steps', 'number'],
      ['logging.tensorboard', 'TensorBoard', 'bool'],
    ],
  },
]

const JOB_PRESETS = {
  identity: {
    label: 'Voice identity',
    hint: '16s tiles + 16s crop + 20% group holdout. Needs 3+ source groups (songs or tagged cuts).',
    patch: {
      'dataset.chunk_seconds': 16,
      'train.train_crop_seconds': 16,
      'train.crop_coverage': true,
      'train.holdout_fraction': 0.2,
      'train.holdout_every_n_steps': 10,
      'train.gradient_checkpointing': true,
      'train.ema_decay': 0,
      'sample.sample_first': true,
      'sample.every_n_steps': 100,
      'sample.duration_seconds': 16,
      'save.every_n_steps': 50,
      'save.best_metric': 'holdout',
    },
  },
  speed: {
    label: 'Speed',
    hint: '16s tiles, no EMA, samples every 200 steps.',
    patch: {
      'dataset.chunk_seconds': 16,
      'train.train_crop_seconds': 16,
      'train.crop_coverage': true,
      'train.gradient_checkpointing': true,
      'train.allow_tf32': true,
      'train.ema_decay': 0,
      'sample.every_n_steps': 200,
      'sample.duration_seconds': 16,
      'sample.sample_first': false,
      'save.every_n_steps': 50,
    },
  },
  quality: {
    label: 'Quality',
    hint: '45s chunks + full crop + EMA + cosine. Slow text cache — skip this on 8–16 GB.',
    patch: {
      'dataset.chunk_seconds': 45,
      'train.train_crop_seconds': 0,
      'train.crop_coverage': true,
      'train.gradient_checkpointing': true,
      'train.allow_tf32': true,
      'train.ema_decay': 0.999,
      'train.warmup_steps': 50,
      'train.lr_scheduler': 'cosine',
      'sample.every_n_steps': 100,
      'sample.duration_seconds': 20,
      'save.every_n_steps': 50,
      'save.save_ema': true,
      'dataset.normalize': 'peak',
    },
  },
  nosample: {
    label: 'No samples',
    hint: 'No mid-train WAVs. Faster; listen in ComfyUI instead.',
    patch: {
      'sample.disable': true,
    },
  },
}

function gpuPatch ({
  crop, accum, ckpt, lowVram, frac, davWin, sampleDur, sampleSteps, sampleEvery,
  batch = 1, textOffload = 'auto', chunk = null,
}) {
  const patch = {
    'train.train_crop_seconds': crop,
    'train.crop_coverage': true,
    'train.gradient_checkpointing': ckpt,
    'train.batch_size': batch,
    'train.gradient_accumulation': accum,
    'train.allow_tf32': true,
    'model.low_vram': lowVram,
    'preprocess.target_vram_fraction': frac,
    'preprocess.dav_window_seconds': davWin,
    'preprocess.allow_cpu_overflow': false,
    'preprocess.text_offload': textOffload,
    'sample.duration_seconds': sampleDur,
    'sample.sampler_steps': sampleSteps,
    'sample.every_n_steps': sampleEvery,
    'sample.disable': false,
  }
  if (chunk != null) patch['dataset.chunk_seconds'] = chunk
  return patch
}

const GPU_PRESETS = [
  {
    id: 'gpu-6',
    vram: 6,
    cards: 'RTX 4050 / 3050 6GB',
    hint: 'Very tight. 8s chunks, Hybrid-LM offload, short samples. Benchmark before a long run.',
    patch: gpuPatch({
      crop: 8, accum: 8, ckpt: true, lowVram: true, frac: 0.62, davWin: 1.5,
      sampleDur: 8, sampleSteps: 16, sampleEvery: 300, textOffload: 'layers', chunk: 8,
    }),
  },
  {
    id: 'gpu-8',
    vram: 8,
    cards: 'RTX 4060 / 4060 Ti 8GB / 3070 / 3070 Ti / 3060 Ti / 2080 Super',
    hint: '8 GB: 12s chunks, low-VRAM text offload, accum 8. Keep Quality off.',
    patch: gpuPatch({
      crop: 12, accum: 8, ckpt: true, lowVram: true, frac: 0.68, davWin: 2,
      sampleDur: 8, sampleSteps: 20, sampleEvery: 250, textOffload: 'kv', chunk: 12,
    }),
  },
  {
    id: 'gpu-10',
    vram: 10,
    cards: 'RTX 3080 10GB',
    hint: '10 GB: 16s tiles, checkpointing on, accum 6.',
    patch: gpuPatch({
      crop: 16, accum: 6, ckpt: true, lowVram: true, frac: 0.7, davWin: 2,
      sampleDur: 10, sampleSteps: 20, sampleEvery: 200, textOffload: 'auto', chunk: 16,
    }),
  },
  {
    id: 'gpu-11',
    vram: 11,
    cards: 'RTX 2080 Ti',
    hint: '11 GB: 16s tiles (DAV + text encode the full tile).',
    patch: gpuPatch({
      crop: 16, accum: 4, ckpt: true, lowVram: false, frac: 0.72, davWin: 0,
      sampleDur: 12, sampleSteps: 24, sampleEvery: 200, textOffload: 'auto', chunk: 16,
    }),
  },
  {
    id: 'gpu-12',
    vram: 12,
    cards: 'RTX 4070 / 4070 Super / 4070 Ti 12GB / 3060 12GB / 3080 12GB / 3080 Ti / 5070',
    hint: '12 GB: 16s tiles, accum 4. Confirm with VRAM benchmark if you OOM.',
    patch: gpuPatch({
      crop: 16, accum: 4, ckpt: true, lowVram: false, frac: 0.75, davWin: 0,
      sampleDur: 12, sampleSteps: 24, sampleEvery: 150, textOffload: 'auto', chunk: 16,
    }),
  },
  {
    id: 'gpu-16',
    vram: 16,
    cards: 'RTX 4080 / 4080 Super / 4070 Ti Super / 4060 Ti 16GB / 5070 Ti / 5080',
    hint: '16 GB: 20s tiles, GPU text encode. Quality (45s chunks) is optional from here up.',
    patch: gpuPatch({
      crop: 20, accum: 4, ckpt: true, lowVram: false, frac: 0.8, davWin: 0,
      sampleDur: 16, sampleSteps: 30, sampleEvery: 100, textOffload: 'gpu', chunk: 20,
    }),
  },
  {
    id: 'gpu-20',
    vram: 20,
    cards: 'RTX 4000 Ada / RTX A4500',
    hint: '20 GB: 16s tiles, full crop of each tile, accum 2. Quality uses 45s chunks.',
    patch: gpuPatch({
      crop: 0, accum: 2, ckpt: true, lowVram: false, frac: 0.82, davWin: 0,
      sampleDur: 20, sampleSteps: 30, sampleEvery: 100, textOffload: 'gpu', chunk: 16,
    }),
  },
  {
    id: 'gpu-24',
    vram: 24,
    cards: 'RTX 4090 / 3090 / 3090 Ti',
    hint: '24 GB: 16s tiles, checkpointing off. Quality preset switches to 45s chunks.',
    patch: gpuPatch({
      crop: 0, accum: 2, ckpt: false, lowVram: false, frac: 0.85, davWin: 0,
      sampleDur: 20, sampleSteps: 30, sampleEvery: 100, textOffload: 'gpu', chunk: 16,
    }),
  },
  {
    id: 'gpu-32',
    vram: 32,
    cards: 'RTX 5090',
    hint: '32 GB: 16s tiles, checkpointing off, accum 2. Quality preset uses 45s chunks.',
    patch: gpuPatch({
      crop: 0, accum: 2, ckpt: false, lowVram: false, frac: 0.85, davWin: 0,
      sampleDur: 20, sampleSteps: 30, sampleEvery: 100, textOffload: 'gpu', chunk: 16,
    }),
  },
  {
    id: 'gpu-48',
    vram: 48,
    cards: 'RTX 6000 Ada / RTX A6000',
    hint: '48 GB: 16s tiles, accum 1, checkpointing off. Quality preset uses 45s chunks.',
    patch: gpuPatch({
      crop: 0, accum: 1, ckpt: false, lowVram: false, frac: 0.88, davWin: 0,
      sampleDur: 20, sampleSteps: 30, sampleEvery: 100, textOffload: 'gpu', chunk: 16,
    }),
  },
]

const SETTING_FIELDS = [
  ['models_root', 'Shared models root (weights only)'],
  ['music3_root', 'MiniMax Music 3 root (MiniMaxAI/MiniMax-Music3)'],
  ['dit_path', 'DiT fp16 path'],
  ['text_encoder_path', 'Text encoder / Hybrid-LM path'],
  ['vae_path', 'DAV VAE path'],
  ['dav_encoder_path', 'Optional DAV encoder (dav.pth)'],
  ['lora_copy_dir', 'Copy LoRA to'],
  ['workflows_copy_dir', 'Copy workflows to'],
  ['custom_nodes_dir', 'Custom nodes dir (optional)'],
  ['datasets_dir', 'Datasets dir'],
  ['output_dir', 'Output dir'],
  ['ui_port', 'UI port'],
  ['ui_token', 'Optional UI token'],
  ['notify_webhook_url', 'Notify webhook URL (Discord/Slack)'],
  ['notify_on_done', 'Webhook on job finished', 'bool'],
  ['notify_on_best', 'Webhook on new best', 'bool'],
]

let docs = {}
let current = null
let editingName = null
let pollTimer = null
let pollInFlight = false
let lastJobNames = ''
let lastLogText = null
let lastSampleKey = ''
let lastChartKey = ''
let lastExtrasAt = 0
let lastBestStepSeen = null
let lastHealthKey = ''
let lastSparkKey = ''
const jobStall = {}
let logFilter = localStorage.getItem('m3_log_filter') || 'all'
let sampleFilter = localStorage.getItem('m3_sample_filter') || 'all'
let lastNotifyStatus = ''
let lastNotifyBestStep = null
let sampleFilesCache = []
let datasetCatalog = []
const token = localStorage.getItem('m3_ui_token') || ''

function headers () {
  const h = { 'Content-Type': 'application/json' }
  if (token) h['x-ui-token'] = token
  return h
}

async function api (path, opts = {}) {
  const res = await fetch(path, { headers: headers(), ...opts })
  if (!res.ok) {
    let detail = res.statusText
    try { detail = (await res.json()).detail || detail } catch (err) {}
    throw new Error(detail)
  }
  return res.json()
}

function get (obj, path) {
  return path.split('.').reduce((acc, key) => {
    if (acc == null) return acc
    if (Object.prototype.hasOwnProperty.call(acc, key)) return acc[key]
    if (/^\d+$/.test(key)) return acc[Number(key)]
    return acc[key]
  }, obj)
}

function set (obj, path, value) {
  const parts = path.split('.')
  let cur = obj
  for (let i = 0; i < parts.length - 1; i++) {
    const raw = parts[i]
    const key = /^\d+$/.test(raw) ? Number(raw) : raw
    const next = parts[i + 1]
    const nextIsIndex = /^\d+$/.test(next)
    if (cur[key] == null || typeof cur[key] !== 'object') cur[key] = nextIsIndex ? [] : {}
    cur = cur[key]
  }
  const lastRaw = parts[parts.length - 1]
  const last = /^\d+$/.test(lastRaw) ? Number(lastRaw) : lastRaw
  cur[last] = value
}

function escapeHtml (value) {
  return String(value)
    .replace(/&/g, '&amp;')
    .replace(/"/g, '&quot;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
}

function setText (el, value) {
  const next = value == null ? '' : String(value)
  if (el && el.textContent !== next) el.textContent = next
}

function setHtml (el, html) {
  if (!el) return
  if (el.getAttribute('data-html') === html) return
  el.setAttribute('data-html', html)
  el.innerHTML = html
}

function helpText (key) {
  return docs[key] || 'No extra notes for this field.'
}

function help (key) {
  return `<button type="button" class="help" data-tip="${escapeHtml(helpText(key))}" aria-label="Help: ${escapeHtml(key)}">?</button>`
}

function tooltipEl () {
  return document.getElementById('tooltip')
}

function hideTooltip () {
  const el = tooltipEl()
  if (el) el.hidden = true
}

function showTooltip (anchor) {
  const el = tooltipEl()
  if (!el) return
  el.hidden = false
  el.textContent = anchor.getAttribute('data-tip') || ''
  const rect = anchor.getBoundingClientRect()
  el.style.left = '0px'
  el.style.top = '0px'
  requestAnimationFrame(() => {
    const width = el.offsetWidth
    const height = el.offsetHeight
    let left = rect.left
    let top = rect.bottom + 8
    if (left + width > window.innerWidth - 12) left = window.innerWidth - width - 12
    if (top + height > window.innerHeight - 12) top = rect.top - height - 8
    el.style.left = Math.max(12, left) + 'px'
    el.style.top = Math.max(12, top) + 'px'
  })
}

document.addEventListener('pointerover', (ev) => {
  const btn = ev.target.closest && ev.target.closest('.help[data-tip]')
  if (btn) showTooltip(btn)
})
document.addEventListener('pointerout', (ev) => {
  const btn = ev.target.closest && ev.target.closest('.help[data-tip]')
  if (!btn) return
  if (btn.contains(ev.relatedTarget)) return
  hideTooltip()
})
document.addEventListener('click', (ev) => {
  const btn = ev.target.closest && ev.target.closest('.help[data-tip]')
  if (!btn) return
  ev.preventDefault()
  ev.stopPropagation()
  showTooltip(btn)
}, true)
document.addEventListener('scroll', hideTooltip, true)
window.addEventListener('resize', hideTooltip)

function showFieldDetails () {
  return localStorage.getItem('m3_field_details') === '1'
}

function sectionOpen (id, fallback) {
  const key = 'm3_section_' + id
  const stored = localStorage.getItem(key)
  if (stored === '1') return true
  if (stored === '0') return false
  return Boolean(fallback)
}

function setSectionOpen (id, open) {
  localStorage.setItem('m3_section_' + id, open ? '1' : '0')
}

function panelCollapsed (id, fallback) {
  const key = 'm3_panel_' + id
  const stored = localStorage.getItem(key)
  if (stored === '1') return true
  if (stored === '0') return false
  return Boolean(fallback)
}

function setPanelCollapsed (id, collapsed) {
  localStorage.setItem('m3_panel_' + id, collapsed ? '1' : '0')
}

function initRunFolds () {
  const defaults = { stats: true, chart: false, log: false, samples: false }
  document.querySelectorAll('#view-run details[data-panel]').forEach((el) => {
    const id = el.dataset.panel
    el.open = !panelCollapsed(id, defaults[id])
    el.addEventListener('toggle', () => {
      setPanelCollapsed(id, !el.open)
      if (id === 'chart' && el.open) lastChartKey = ''
    })
  })
  document.querySelectorAll('[data-fold-toggle]').forEach((btn) => {
    btn.addEventListener('click', () => {
      const id = btn.dataset.foldToggle
      const el = document.querySelector(`#view-run details[data-panel="${id}"]`)
      if (!el) return
      el.open = !el.open
    })
  })
  document.querySelectorAll('[data-log-filter]').forEach((btn) => {
    btn.classList.toggle('active', btn.dataset.logFilter === logFilter)
    btn.addEventListener('click', (ev) => {
      ev.preventDefault()
      ev.stopPropagation()
      logFilter = btn.dataset.logFilter || 'all'
      localStorage.setItem('m3_log_filter', logFilter)
      document.querySelectorAll('[data-log-filter]').forEach((b) => {
        b.classList.toggle('active', b.dataset.logFilter === logFilter)
      })
      const logEl = document.getElementById('log-tail')
      if (logEl && lastLogText != null) logEl.innerHTML = renderColoredLog(lastLogText, logFilter)
    })
  })
  const bestStat = document.getElementById('stat-best')
  if (bestStat) {
    bestStat.addEventListener('click', async () => {
      if (!editingName) return alert('Open a job on Live Run first')
      try {
        const res = await api('/api/jobs/' + encodeURIComponent(editingName) + '/reveal-best', { method: 'POST' })
        if (res.path) {
          bestStat.classList.add('tone-pulse')
          setTimeout(() => bestStat.classList.remove('tone-pulse'), 1200)
        }
      } catch (err) {
        alert(err.message)
      }
    })
  }
  document.querySelectorAll('[data-sample-filter]').forEach((btn) => {
    btn.classList.toggle('active', btn.dataset.sampleFilter === sampleFilter)
    btn.addEventListener('click', (ev) => {
      ev.preventDefault()
      ev.stopPropagation()
      sampleFilter = btn.dataset.sampleFilter || 'all'
      localStorage.setItem('m3_sample_filter', sampleFilter)
      document.querySelectorAll('[data-sample-filter]').forEach((b) => {
        b.classList.toggle('active', b.dataset.sampleFilter === sampleFilter)
      })
      lastSampleKey = ''
      renderSampleBrowser(sampleFilesCache)
    })
  })
}

function fieldHtml (path, label, type, options) {
  const id = 'f-' + path.replace(/\./g, '-')
  const tip = help(path)
  const detail = helpText(path)
  const detailHtml = detail
    ? `<small class="field-detail">${escapeHtml(detail)}</small>`
    : ''
  const wide = (type === 'textarea' || type === 'list' || path.includes('_path') || path.includes('template'))
    ? ' wide'
    : ''
  let control = ''
  if (type === 'bool') {
    control = `<input id="${id}" data-path="${path}" type="checkbox" />`
  } else if (type === 'select') {
    const opts = (options || []).map((o) => `<option value="${o}">${o}</option>`).join('')
    control = `<select id="${id}" data-path="${path}">${opts}</select>`
  } else if (type === 'textarea' || type === 'list') {
    control = `<textarea id="${id}" data-path="${path}" data-type="${type}"></textarea>`
  } else {
    control = `<input id="${id}" data-path="${path}" type="${type}" />`
  }
  return `<label class="field-block${wide}"><span class="field-label">${label}${tip}</span>${detailHtml}${control}</label>`
}

function keysHtml (keys) {
  return (keys || []).map((k) => fieldHtml(...k)).join('')
}

function sectionHtml (block, config) {
  const open = sectionOpen(block.id, block.open !== false)
  const extra = block.id === 'dataset' ? datasetPickerHtml(config) : ''
  const advanced = block.advanced
  const advId = block.id + '_adv'
  const advOpen = advanced ? sectionOpen(advId, advanced.open) : false
  const advHtml = advanced
    ? `<details class="adv-block" data-section="${advId}" ${advOpen ? 'open' : ''}>
        <summary>${escapeHtml(advanced.title || 'Advanced')}</summary>
        <div class="grid">${keysHtml(advanced.keys)}</div>
      </details>`
    : ''
  return `
    <details class="card section-card" data-section="${block.id}" ${open ? 'open' : ''}>
      <summary class="section-summary">
        <span class="section-title">${escapeHtml(block.title)}</span>
        <span class="section-chevron" aria-hidden="true"></span>
      </summary>
      ${block.blurb ? `<p class="section-blurb">${escapeHtml(block.blurb)}</p>` : ''}
      <div class="grid">${extra}${keysHtml(block.keys)}</div>
      ${block.id === 'sample' ? '<div id="sample-prompts-host" class="sample-prompts-host"></div>' : ''}
      ${advHtml}
    </details>`
}

function toast (title, detail = '', tone = 'info') {
  const root = document.getElementById('toasts')
  if (!root) return
  const el = document.createElement('div')
  el.className = 'toast tone-' + tone
  el.innerHTML = `<strong>${escapeHtml(title)}</strong>${detail ? `<span>${escapeHtml(detail)}</span>` : ''}`
  root.appendChild(el)
  requestAnimationFrame(() => el.classList.add('show'))
  setTimeout(() => {
    el.classList.remove('show')
    setTimeout(() => el.remove(), 280)
  }, 5200)
  if (localStorage.getItem('m3_notify_sound') !== '0') playNotifyBeep(tone)
}

function playNotifyBeep (tone) {
  try {
    const ctx = new (window.AudioContext || window.webkitAudioContext)()
    const o = ctx.createOscillator()
    const g = ctx.createGain()
    o.type = 'sine'
    o.frequency.value = tone === 'bad' ? 220 : (tone === 'best' || tone === 'ok' ? 880 : 520)
    g.gain.value = 0.04
    o.connect(g)
    g.connect(ctx.destination)
    o.start()
    g.gain.exponentialRampToValueAtTime(0.0001, ctx.currentTime + 0.35)
    o.stop(ctx.currentTime + 0.36)
    setTimeout(() => ctx.close(), 500)
  } catch (err) {}
}

function pinnedSampleKey (jobName, rel) {
  return 'm3_pin_' + jobName + '::' + rel
}

function isSamplePinned (jobName, rel) {
  return localStorage.getItem(pinnedSampleKey(jobName, rel)) === '1'
}

function toggleSamplePin (jobName, rel) {
  const key = pinnedSampleKey(jobName, rel)
  if (localStorage.getItem(key) === '1') localStorage.removeItem(key)
  else localStorage.setItem(key, '1')
}

function renderSamplePromptsEditor (config) {
  const host = document.getElementById('sample-prompts-host')
  if (!host) return
  const prompts = (get(config, 'sample.prompts') || []).slice()
  if (!prompts.length) prompts.push({ caption: '', lyrics: '' })
  host.innerHTML = `
    <div class="prompt-editor">
      <div class="prompt-editor-head">
        <strong>Sample prompts</strong>
        <button type="button" class="btn-ghost" id="add-sample-prompt">Add prompt</button>
      </div>
      ${prompts.map((p, i) => `
        <div class="prompt-card" data-prompt-idx="${i}">
          <div class="prompt-card-head">
            <span>Prompt ${i + 1}</span>
            <button type="button" class="btn-ghost prompt-remove" data-remove="${i}" ${prompts.length <= 1 ? 'disabled' : ''}>Remove</button>
          </div>
          <label class="wide"><span>Caption</span>
            <textarea data-prompt-field="caption" data-idx="${i}">${escapeHtml(p.caption || '')}</textarea>
          </label>
          <label class="wide"><span>Lyrics</span>
            <textarea data-prompt-field="lyrics" data-idx="${i}">${escapeHtml(p.lyrics || '')}</textarea>
          </label>
        </div>
      `).join('')}
    </div>`
  host.querySelector('#add-sample-prompt')?.addEventListener('click', () => {
    const cfg = readForm()
    const list = get(cfg, 'sample.prompts') || []
    list.push({
      caption: 'Global Metadata: pop ballad, 80 BPM, intimate.\n\nVocal Details: [trigger], lead singer.\n\nArrangement: soft piano.',
      lyrics: '[Verse]\n…\n\n[Chorus]\n…',
    })
    set(cfg, 'sample.prompts', list)
    current = cfg
    renderSamplePromptsEditor(cfg)
    const json = document.getElementById('job-json')
    if (json) json.value = JSON.stringify(cfg, null, 2)
  })
  host.querySelectorAll('[data-remove]').forEach((btn) => {
    btn.addEventListener('click', () => {
      const cfg = readForm()
      const list = (get(cfg, 'sample.prompts') || []).slice()
      const idx = Number(btn.dataset.remove)
      list.splice(idx, 1)
      if (!list.length) list.push({ caption: '', lyrics: '' })
      set(cfg, 'sample.prompts', list)
      current = cfg
      renderSamplePromptsEditor(cfg)
      const json = document.getElementById('job-json')
      if (json) json.value = JSON.stringify(cfg, null, 2)
    })
  })
  host.querySelectorAll('[data-prompt-field]').forEach((el) => {
    el.addEventListener('input', () => {
      const cfg = readForm()
      const list = (get(cfg, 'sample.prompts') || []).slice()
      const idx = Number(el.dataset.idx)
      if (!list[idx]) list[idx] = { caption: '', lyrics: '' }
      list[idx][el.dataset.promptField] = el.value
      set(cfg, 'sample.prompts', list)
      current = cfg
      const json = document.getElementById('job-json')
      if (json) json.value = JSON.stringify(cfg, null, 2)
    })
  })
}

function folderDatasetName (folder) {
  return String(folder || '').split(/[/\\]/).filter(Boolean).pop() || ''
}

function matchDataset (folder) {
  const name = folderDatasetName(folder)
  return datasetCatalog.find((ds) => ds.path === folder || ds.name === name) || null
}

function datasetPickerHtml (config) {
  const selected = matchDataset(get(config, 'dataset.folder')) || datasetCatalog[0]
  const opts = datasetCatalog.length
    ? datasetCatalog.map((ds) => {
      const isSel = selected && ds.name === selected.name
      const tag = ds.trigger ? ' · ' + ds.trigger : ''
      return `<option value="${escapeHtml(ds.name)}" ${isSel ? 'selected' : ''}>${escapeHtml(ds.name)} (${ds.clips} clips${escapeHtml(tag)})</option>`
    }).join('')
    : '<option value="">No datasets yet — create one on the Datasets page</option>'
  const trigger = (selected && selected.trigger) || get(config, 'trigger.word') || ''
  const path = (selected && selected.path) || get(config, 'dataset.folder') || ''
  return `
    <div class="dataset-callout">
      <label class="wide"><span>Load dataset${help('dataset.folder')}</span>
        <select id="job-dataset">${opts}</select>
      </label>
      <label><span>Trigger word (from dataset)${help('trigger.word')}</span>
        <input id="job-dataset-trigger" value="${escapeHtml(trigger)}" readonly />
      </label>
      <label class="wide"><span>Folder</span>
        <input id="job-dataset-path" value="${escapeHtml(path)}" readonly />
      </label>
      <p class="callout-note">Captions, lyrics, and the trigger live in the dataset song.txt files. Change them on the Datasets page.</p>
    </div>
  `
}

function applyDatasetChoice (name, { fillJobName = false } = {}) {
  const ds = datasetCatalog.find((item) => item.name === name)
  if (!ds || !current) return
  set(current, 'dataset.folder', ds.path)
  set(current, 'trigger.word', ds.trigger || '')
  const triggerEl = document.getElementById('job-dataset-trigger')
  const pathEl = document.getElementById('job-dataset-path')
  if (triggerEl) triggerEl.value = ds.trigger || ''
  if (pathEl) pathEl.value = ds.path || ''
  if (fillJobName) {
    const nameEl = document.getElementById('f-job-name')
    const currentName = (nameEl && nameEl.value) || get(current, 'job.name') || ''
    if (!currentName || currentName === 'voice_lora') {
      set(current, 'job.name', ds.name)
      if (nameEl) nameEl.value = ds.name
    }
  }
  const json = document.getElementById('job-json')
  if (json) json.value = JSON.stringify(current, null, 2)
}

async function renderForm (config) {
  try {
    const data = await api('/api/datasets')
    datasetCatalog = data.datasets || []
  } catch (err) {
    datasetCatalog = []
  }
  const form = document.getElementById('job-form')
  const detailsOn = showFieldDetails()
  form.classList.toggle('show-details', detailsOn)
  form.innerHTML = `
    <div class="form-toolbar card">
      <div>
        <strong>Job settings</strong>
        <p class="muted">Essentials are expanded. Open Advanced inside each section for power-user knobs. Full raw edit is on the Advanced JSON tab.</p>
      </div>
      <label class="check toolbar-check">
        <input id="toggle-field-details" type="checkbox" ${detailsOn ? 'checked' : ''} />
        <span>Show field descriptions</span>
      </label>
    </div>
    ${FIELDS.map((block) => sectionHtml(block, config)).join('')}
  `
  form.querySelectorAll('[data-path]').forEach((el) => {
    const value = get(config, el.dataset.path)
    if (el.type === 'checkbox') el.checked = Boolean(value)
    else if (el.dataset.type === 'list') el.value = Array.isArray(value) ? value.join(', ') : (value || '')
    else el.value = value == null ? '' : value
  })
  form.querySelectorAll('details[data-section]').forEach((el) => {
    el.addEventListener('toggle', () => setSectionOpen(el.dataset.section, el.open))
  })
  const detailsToggle = document.getElementById('toggle-field-details')
  if (detailsToggle) {
    detailsToggle.addEventListener('change', () => {
      localStorage.setItem('m3_field_details', detailsToggle.checked ? '1' : '0')
      form.classList.toggle('show-details', detailsToggle.checked)
    })
  }
  const picker = document.getElementById('job-dataset')
  if (picker) {
    if (!get(config, 'dataset.folder') && datasetCatalog[0]) applyDatasetChoice(datasetCatalog[0].name, { fillJobName: !editingName })
    else applyDatasetChoice(picker.value)
    picker.addEventListener('change', () => applyDatasetChoice(picker.value, { fillJobName: !editingName }))
  }
  document.getElementById('job-json').value = JSON.stringify(config, null, 2)
  renderSamplePromptsEditor(config)
}

function readForm () {
  let config
  try {
    config = JSON.parse(document.getElementById('job-json').value)
  } catch (err) {
    config = {}
  }
  if (!document.getElementById('job-form').classList.contains('hidden')) {
    document.getElementById('job-form').querySelectorAll('[data-path]').forEach((el) => {
      let value
      if (el.type === 'checkbox') value = el.checked
      else if (el.dataset.type === 'list') value = el.value.split(',').map((s) => s.trim()).filter(Boolean)
      else if (el.type === 'number') value = el.value === '' ? null : Number(el.value)
      else value = el.value
      set(config, el.dataset.path, value)
    })
    const pathEl = document.getElementById('job-dataset-path')
    const triggerEl = document.getElementById('job-dataset-trigger')
    if (pathEl && pathEl.value) set(config, 'dataset.folder', pathEl.value)
    if (triggerEl) set(config, 'trigger.word', triggerEl.value)
    const promptHost = document.getElementById('sample-prompts-host')
    if (promptHost) {
      const prompts = []
      promptHost.querySelectorAll('.prompt-card').forEach((card) => {
        const caption = card.querySelector('[data-prompt-field="caption"]')
        const lyrics = card.querySelector('[data-prompt-field="lyrics"]')
        prompts.push({
          caption: caption ? caption.value : '',
          lyrics: lyrics ? lyrics.value : '',
        })
      })
      if (prompts.length) set(config, 'sample.prompts', prompts)
    }
  }
  return config
}

function show (view) {
  document.querySelectorAll('.view').forEach((el) => el.classList.add('hidden'))
  document.getElementById('view-' + view).classList.remove('hidden')
  // Live Run is not a sidebar page — keep Jobs highlighted while watching a run.
  const navView = view === 'run' ? 'jobs' : view
  document.querySelectorAll('.sidebar nav button').forEach((btn) => {
    btn.classList.toggle('active', btn.dataset.view === navView)
  })
}

const JOB_ACTIVE = new Set(['queued', 'preprocessing', 'training', 'sampling', 'stopping'])

function jobIsActive (status) {
  return JOB_ACTIVE.has(String(status || ''))
}

function jobCanStart (status) {
  return !jobIsActive(status)
}

function jobCanStop (status) {
  return jobIsActive(status)
}

function jobCanLive (job) {
  const status = job && job.status
  if (jobIsActive(status)) return true
  const s = String(status || '')
  if (s === 'done' || s === 'stopped' || s === 'error') return true
  return Number(job && job.step) > 0
}

function jobCanForceSample (status) {
  const s = String(status || '')
  return s === 'training' || s === 'sampling'
}

function setBtnEnabled (el, on, titleWhenOff = '') {
  if (!el) return
  el.disabled = !on
  if (titleWhenOff) el.title = on ? '' : titleWhenOff
}

function syncJobCardActions (card, job) {
  const status = job.status
  setBtnEnabled(card.querySelector('[data-act="start"]'), jobCanStart(status), 'Job is already running')
  setBtnEnabled(card.querySelector('[data-act="stop"]'), jobCanStop(status), 'Nothing to stop')
  setBtnEnabled(card.querySelector('[data-act="run"]'), jobCanLive(job), 'Live opens after a run has logs, samples, or a LoRA')
}

function syncRunControls (job) {
  const status = job && job.status
  setBtnEnabled(document.getElementById('start-job'), jobCanStart(status), 'Already running')
  setBtnEnabled(document.getElementById('stop-job'), jobCanStop(status), 'Nothing to stop')
  setBtnEnabled(document.getElementById('force-sample'), jobCanForceSample(status), 'Force Sample only while training')
}

function statusBadge (status, phase) {
  const label = displayStatus(status, phase)
  return `<span class="badge ${status}">${label}</span>`
}

function displayStatus (status, phase) {
  const s = String(status || 'idle')
  const p = String(phase || '')
  if (s === 'preprocessing') {
    if (p === 'demucs') return 'vocal split'
    if (p === 'dav_encode' || p === 'dav_load' || p === 'dav_done') return 'DAV encode'
    if (p === 'text_load' || p === 'text_encode' || p === 'text_skip') return 'text cache'
    if (p === 'preprocess_done') return 'preprocess done'
    return 'preprocess'
  }
  return s
}

function jobCardHtml (job) {
  const name = escapeHtml(job.name)
  const status = job.status
  return `
    <div class="job-card" data-job="${name}">
      <div>
        <h3 data-job-title>${name} ${statusBadge(status, job.phase)}</h3>
        <div class="job-card-meta">
          <span data-job-step></span>
          <span data-job-loss></span>
          <span data-job-best></span>
          <span data-job-elapsed></span>
          <span data-job-vram></span>
        </div>
        <div class="muted job-card-msg" data-job-msg></div>
      </div>
      <div class="job-card-actions">
        <button class="btn-ghost" data-act="open" data-name="${name}">Open</button>
        <button data-act="run" data-name="${name}" ${jobCanLive(job) ? '' : 'disabled'} title="${jobCanLive(job) ? 'Chart, console, and samples' : 'Live opens after a run has logs, samples, or a LoRA'}">Live</button>
        <button data-act="start" data-name="${name}" ${jobCanStart(status) ? '' : 'disabled'} title="${jobCanStart(status) ? '' : 'Job is already running'}">Start</button>
        <button class="btn-ghost" data-act="stop" data-name="${name}" ${jobCanStop(status) ? '' : 'disabled'} title="${jobCanStop(status) ? '' : 'Nothing to stop'}">Stop</button>
        <button class="btn-ghost" data-act="dataset" data-name="${name}">Dataset</button>
        <button class="btn-ghost" data-act="clone" data-name="${name}">Clone</button>
        <button class="btn-ghost" data-act="delete" data-name="${name}">Delete</button>
      </div>
    </div>`
}

function patchJobCard (card, job) {
  setHtml(card.querySelector('[data-job-title]'), `${escapeHtml(job.name)} ${statusBadge(job.status, job.phase)}`)
  setText(card.querySelector('[data-job-step]'), `step ${job.step}${job.steps_total ? '/' + job.steps_total : ''}`)
  setText(card.querySelector('[data-job-loss]'), `loss ${job.loss == null ? '—' : Number(job.loss).toFixed(4)}`)
  const bestEl = card.querySelector('[data-job-best]')
  if (bestEl) {
    setText(
      bestEl,
      job.best_loss == null
        ? 'best —'
        : `best ${Number(job.best_loss).toFixed(4)}${job.best_step ? ' @' + job.best_step : ''}`
    )
  }
  setText(card.querySelector('[data-job-elapsed]'), fmtElapsed(job.elapsed))
  setText(card.querySelector('[data-job-vram]'), `VRAM ${(Number(job.vram_gb) || 0).toFixed(1)} GiB`)
  const stall = runStallSeconds(job)
  const msg = job.message
    ? `${job.message}${job.progress ? ' · ' + Number(job.progress).toFixed(0) + '%' : ''}${
      stall >= 8 && (job.status === 'preprocessing' || job.phase === 'demucs')
        ? ' · ' + fmtElapsed(stall) + ' this song'
        : ''
    }`
    : ''
  setText(card.querySelector('[data-job-msg]'), msg)
  syncJobCardActions(card, job)
}

async function refreshJobs () {
  const data = await api('/api/jobs')
  const root = document.getElementById('jobs-list')
  if (!data.jobs.length) {
    lastJobNames = ''
    if (root.querySelector('.empty-state')) return
    root.innerHTML = `
      <div class="empty-state">
        <h3>No jobs yet</h3>
        <p>Create a job to preprocess your dataset and train a Music 3 voice LoRA.</p>
        <button class="primary" data-go="new">New Job</button>
      </div>`
    root.querySelector('[data-go="new"]').addEventListener('click', async () => {
      show('new')
      if (current) await renderForm(current)
    })
    return
  }
  const names = data.jobs.map((job) => job.name).join('\n')
  if (names !== lastJobNames) {
    lastJobNames = names
    root.innerHTML = data.jobs.map(jobCardHtml).join('')
  }
  data.jobs.forEach((job) => {
    const card = root.querySelector('[data-job="' + CSS.escape(job.name) + '"]')
    if (card) patchJobCard(card, job)
  })
}

async function openJob (name) {
  const job = await api('/api/jobs/' + encodeURIComponent(name))
  editingName = name
  current = job.config
  document.getElementById('editor-title').textContent = 'Edit ' + name
  await renderForm(current)
  show('new')
}

async function openRun (name) {
  editingName = name
  lastLogText = null
  lastSampleKey = ''
  lastChartKey = ''
  lastExtrasAt = 0
  lastNotifyStatus = ''
  lastNotifyBestStep = null
  lastBestStepSeen = null
  document.getElementById('run-title').textContent = 'Live Run · ' + name
  show('run')
  await tickRun()
}

function latestRunPoints (points) {
  // Sparkline / "current run" health: from the last step regression onward.
  if (!points.length) return []
  let start = 0
  for (let i = 1; i < points.length; i++) {
    const prev = Number(points[i - 1].step) || 0
    const cur = Number(points[i].step) || 0
    if (cur < prev) start = i
  }
  return points.slice(start)
}

function chartPoints (points) {
  // Full metrics.jsonl history (resumes included). Not truncated on step reset.
  return Array.isArray(points) ? points : []
}

function resumeBreakIndices (points) {
  const breaks = []
  for (let i = 1; i < points.length; i++) {
    const prev = Number(points[i - 1].step) || 0
    const cur = Number(points[i].step) || 0
    if (cur < prev) breaks.push(i)
  }
  return breaks
}

function drawChart (points) {
  const canvas = document.getElementById('loss-chart')
  if (!canvas) return
  const series = chartPoints(points)
  const breaks = resumeBreakIndices(series)
  const frame = canvas.parentElement
  const dpr = Math.max(1, Math.min(2, window.devicePixelRatio || 1))
  // Measure the frame, never the canvas — setting canvas.width used to inflate clientWidth forever.
  const cssW = Math.max(200, Math.floor((frame && frame.clientWidth) || 640))
  const cssH = 220
  const pixelW = Math.round(cssW * dpr)
  const pixelH = Math.round(cssH * dpr)
  if (canvas.width !== pixelW || canvas.height !== pixelH) {
    canvas.width = pixelW
    canvas.height = pixelH
  }
  canvas.style.width = '100%'
  canvas.style.height = cssH + 'px'
  const ctx = canvas.getContext('2d')
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0)

  const pad = { top: 18, right: 16, bottom: 28, left: 48 }
  const w = cssW
  const h = cssH
  const plotW = w - pad.left - pad.right
  const plotH = h - pad.top - pad.bottom

  ctx.clearRect(0, 0, w, h)
  const bg = ctx.createLinearGradient(0, 0, 0, h)
  bg.addColorStop(0, '#12161e')
  bg.addColorStop(1, '#0c0f14')
  ctx.fillStyle = bg
  ctx.fillRect(0, 0, w, h)

  if (!series.length) {
    ctx.fillStyle = '#6b7380'
    ctx.font = '12px IBM Plex Sans, sans-serif'
    ctx.fillText('Waiting for loss metrics…', pad.left, h / 2)
    return
  }

  const losses = series.map((p) => p.loss).filter((n) => typeof n === 'number')
  const mas = series.map((p) => p.smoothed_loss).filter((n) => typeof n === 'number')
  if (!losses.length && !mas.length) return

  // Y-range from MA when present (steadier); include raw loss so spikes still fit.
  const scaleVals = (mas.length ? mas : losses).concat(losses)
  let min = Math.min(...scaleVals)
  let max = Math.max(...scaleVals)
  if (min === max) {
    min -= 0.05
    max += 0.05
  } else {
    const padY = Math.max((max - min) * 0.15, 0.02)
    min -= padY
    max += padY
  }

  function xAt (i) {
    if (series.length === 1) return pad.left + plotW / 2
    return pad.left + (i / (series.length - 1)) * plotW
  }
  function yAt (value) {
    return pad.top + (1 - (value - min) / (max - min || 1)) * plotH
  }

  // Grid + axis labels
  ctx.strokeStyle = 'rgba(255,255,255,0.06)'
  ctx.lineWidth = 1
  ctx.fillStyle = '#6b7380'
  ctx.font = '10px IBM Plex Mono, monospace'
  ctx.textAlign = 'right'
  ctx.textBaseline = 'middle'
  const ticks = 4
  for (let t = 0; t <= ticks; t++) {
    const frac = t / ticks
    const value = max - (max - min) * frac
    const y = pad.top + plotH * frac
    ctx.beginPath()
    ctx.moveTo(pad.left, y)
    ctx.lineTo(pad.left + plotW, y)
    ctx.stroke()
    ctx.fillText(value.toFixed(3), pad.left - 8, y)
  }

  const stepLabels = [
    series[0],
    series[Math.floor((series.length - 1) / 2)],
    series[series.length - 1],
  ].filter(Boolean)
  ctx.textAlign = 'center'
  ctx.textBaseline = 'top'
  const seen = new Set()
  stepLabels.forEach((p) => {
    const i = series.indexOf(p)
    if (i < 0 || seen.has(i)) return
    seen.add(i)
    ctx.fillText('s' + (p.step ?? i + 1), xAt(i), pad.top + plotH + 8)
  })

  function buildPath (key) {
    const pts = []
    series.forEach((p, i) => {
      const value = p[key]
      if (typeof value !== 'number') return
      pts.push({ x: xAt(i), y: yAt(value), i, value })
    })
    return pts
  }

  function strokeSmooth (pts, color, width, fill) {
    if (!pts.length) return
    const breakSet = new Set(breaks)
    // Split into contiguous segments so resume resets don't draw a fake diagonal.
    const segments = []
    let cur = []
    pts.forEach((p) => {
      if (breakSet.has(p.i) && cur.length) {
        segments.push(cur)
        cur = []
      }
      cur.push(p)
    })
    if (cur.length) segments.push(cur)

    segments.forEach((seg) => {
      if (fill && seg.length) {
        ctx.beginPath()
        ctx.moveTo(seg[0].x, seg[0].y)
        for (let i = 1; i < seg.length; i++) ctx.lineTo(seg[i].x, seg[i].y)
        ctx.lineTo(seg[seg.length - 1].x, pad.top + plotH)
        ctx.lineTo(seg[0].x, pad.top + plotH)
        ctx.closePath()
        const grad = ctx.createLinearGradient(0, pad.top, 0, pad.top + plotH)
        grad.addColorStop(0, 'rgba(96, 165, 250, 0.28)')
        grad.addColorStop(1, 'rgba(96, 165, 250, 0.01)')
        ctx.fillStyle = grad
        ctx.fill()
      }
      ctx.beginPath()
      ctx.moveTo(seg[0].x, seg[0].y)
      for (let i = 1; i < seg.length; i++) ctx.lineTo(seg[i].x, seg[i].y)
      ctx.strokeStyle = color
      ctx.lineWidth = width
      ctx.lineJoin = 'round'
      ctx.lineCap = 'round'
      ctx.stroke()
    })
  }

  const lossPts = buildPath('loss')
  const maPts = buildPath('smoothed_loss')
  strokeSmooth(lossPts, '#60a5fa', 2.25, true)
  strokeSmooth(maPts, '#4ade80', 2.5, false)

  // Soft dots on raw loss
  ctx.fillStyle = 'rgba(96, 165, 250, 0.9)'
  lossPts.forEach((p) => {
    ctx.beginPath()
    ctx.arc(p.x, p.y, series.length > 80 ? 1.5 : 2.4, 0, Math.PI * 2)
    ctx.fill()
  })

  // Resume markers (step counter went backwards)
  breaks.forEach((i) => {
    const x = xAt(i)
    ctx.beginPath()
    ctx.setLineDash([3, 3])
    ctx.strokeStyle = 'rgba(234, 179, 8, 0.55)'
    ctx.lineWidth = 1
    ctx.moveTo(x, pad.top)
    ctx.lineTo(x, pad.top + plotH)
    ctx.stroke()
    ctx.setLineDash([])
  })

  series.forEach((p, i) => {
    if (!p.is_best) return
    const value = typeof p.smoothed_loss === 'number' ? p.smoothed_loss : p.loss
    if (typeof value !== 'number') return
    const x = xAt(i)
    const y = yAt(value)
    ctx.beginPath()
    ctx.fillStyle = 'rgba(250, 204, 21, 0.22)'
    ctx.arc(x, y, 8, 0, Math.PI * 2)
    ctx.fill()
    ctx.beginPath()
    ctx.fillStyle = '#facc15'
    ctx.arc(x, y, 3.8, 0, Math.PI * 2)
    ctx.fill()
    ctx.strokeStyle = '#fff7c2'
    ctx.lineWidth = 1
    ctx.stroke()
  })
}

function fmtElapsed (seconds) {
  const s = Math.max(0, Math.round(Number(seconds) || 0))
  const h = Math.floor(s / 3600)
  const m = Math.floor((s % 3600) / 60)
  const r = s % 60
  if (h) return h + ':' + String(m).padStart(2, '0') + ':' + String(r).padStart(2, '0')
  return m + ':' + String(r).padStart(2, '0')
}

function fmtClock (etaSeconds) {
  if (etaSeconds == null || Number.isNaN(Number(etaSeconds))) return ''
  const d = new Date(Date.now() + Math.max(0, Number(etaSeconds)) * 1000)
  return d.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })
}

function fmtEtaLine (job) {
  const bits = []
  if (job.eta_seconds != null) {
    const finish = fmtClock(job.eta_seconds)
    const label = (job.phase === 'text_encode' || job.phase === 'text_load')
      ? 'All text ~ '
      : (job.phase === 'demucs' ? 'Demucs ~ ' : (job.phase === 'dav_encode' ? 'DAV ~ ' : 'This phase ~ '))
    bits.push(label + fmtElapsed(job.eta_seconds) + (finish ? ' (done ~ ' + finish + ')' : ''))
  }
  if (job.next_phase) {
    if (job.next_eta_seconds != null) {
      bits.push('Next: ' + job.next_phase + ' ~ ' + fmtElapsed(job.next_eta_seconds))
    } else {
      bits.push('Next: ' + job.next_phase)
    }
  }
  if (job.eta_seconds != null && job.next_eta_seconds != null) {
    const total = Number(job.eta_seconds) + Number(job.next_eta_seconds)
    const finish = fmtClock(total)
    bits.push('Through next ~ ' + fmtElapsed(total) + (finish ? ' (~ ' + finish + ')' : ''))
  }
  return bits.join(' · ')
}

function statusTone (status) {
  const s = String(status || 'idle').toLowerCase()
  if (s === 'done' || s === 'idle') return 'ok'
  if (s === 'error') return 'bad'
  if (s === 'stopped' || s === 'stopping') return 'warn'
  if (s === 'training' || s === 'sampling' || s === 'preprocessing' || s === 'queued') return 'info'
  return 'muted'
}

function setStatTone (name, tone) {
  const el = document.querySelector(`[data-stat="${name}"]`)
  if (!el) return
  el.classList.remove('tone-ok', 'tone-warn', 'tone-bad', 'tone-info', 'tone-best', 'tone-pulse')
  if (tone) el.classList.add('tone-' + tone)
}

function fmtDelta (curr, prev, digits = 4) {
  if (curr == null || prev == null || Number.isNaN(Number(curr)) || Number.isNaN(Number(prev))) return { text: '', tone: '' }
  const d = Number(curr) - Number(prev)
  if (Math.abs(d) < 1e-6) return { text: 'flat', tone: 'muted' }
  const arrow = d < 0 ? '↓' : '↑'
  // For loss, down is good
  const tone = d < 0 ? 'ok' : 'warn'
  return { text: `${arrow}${Math.abs(d).toFixed(digits)}`, tone }
}

function vramTone (job) {
  const pct = Number(job.vram_pct)
  const gb = Number(job.vram_gb) || 0
  const total = Number(job.vram_total_gb) || 0
  if (total > 0 && !Number.isNaN(pct)) {
    if (pct < 70) return { tone: 'ok', hint: `${pct.toFixed(0)}% of ${total.toFixed(1)} GiB` }
    if (pct < 88) return { tone: 'warn', hint: `${pct.toFixed(0)}% of ${total.toFixed(1)} GiB` }
    return { tone: 'bad', hint: `${pct.toFixed(0)}% of ${total.toFixed(1)} GiB` }
  }
  if (gb <= 0) return { tone: 'muted', hint: '' }
  if (gb < 9) return { tone: 'ok', hint: 'comfortable' }
  if (gb < 10.5) return { tone: 'warn', hint: 'getting high' }
  return { tone: 'bad', hint: 'near limit?' }
}

function colorizeLogLine (line) {
  const safe = escapeHtml(line)
  const lower = line.toLowerCase()
  if (/error|traceback|oom|cuda out of memory|exception|failed/.test(lower)) {
    return `<span class="log-line log-err" data-kind="errors">${safe}</span>`
  }
  if (/best lora|new best|best @/.test(lower)) {
    return `<span class="log-line log-best" data-kind="best">${safe}</span>`
  }
  if (/early stop|stopped|stopping|warn/.test(lower)) {
    return `<span class="log-line log-warn" data-kind="errors">${safe}</span>`
  }
  if (/auto-resume|resume|tf32|checkpoint|saved|copied|finished|job finished|done/.test(lower)) {
    return `<span class="log-line log-ok" data-kind="best">${safe}</span>`
  }
  if (/sampling|sample|force sample/.test(lower)) {
    return `<span class="log-line log-info" data-kind="samples">${safe}</span>`
  }
  if (/step \d+/.test(lower) && /loss=/.test(lower)) {
    return `<span class="log-line log-step" data-kind="steps">${safe}</span>`
  }
  return `<span class="log-line" data-kind="other">${safe}</span>`
}

function lineMatchesFilter (line, filter) {
  if (filter === 'all') return true
  const lower = line.toLowerCase()
  if (filter === 'errors') return /error|traceback|oom|cuda out of memory|exception|failed|warn|early stop/.test(lower)
  if (filter === 'best') return /best lora|new best|best @|checkpoint|saved|copied|auto-resume|resume/.test(lower)
  if (filter === 'samples') return /sampling|sample|force sample/.test(lower)
  if (filter === 'steps') return /step \d+/.test(lower) && /loss=/.test(lower)
  return true
}

function renderColoredLog (text, filter) {
  const lines = String(text || '').split(/\r?\n/)
  const mode = filter || 'all'
  const kept = mode === 'all'
    ? lines
    : lines.filter((line) => line && lineMatchesFilter(line, mode))
  if (!kept.length || (kept.length === 1 && !kept[0])) {
    return `<span class="log-line log-empty muted">(no lines match this filter)</span>`
  }
  return kept.map(colorizeLogLine).join('\n')
}

function paintSparkline (points) {
  const svg = document.getElementById('run-spark')
  if (!svg) return
  const series = latestRunPoints(points || [])
    .map((p) => (typeof p.smoothed_loss === 'number' ? p.smoothed_loss : p.loss))
    .filter((v) => typeof v === 'number')
  const key = series.length ? series.length + ':' + series[series.length - 1].toFixed(5) : '0'
  if (key === lastSparkKey) return
  lastSparkKey = key
  if (series.length < 2) {
    svg.innerHTML = ''
    svg.classList.add('is-empty')
    return
  }
  svg.classList.remove('is-empty')
  const slice = series.slice(-48)
  const min = Math.min(...slice)
  const max = Math.max(...slice)
  const span = Math.max(1e-6, max - min)
  const w = 120
  const h = 28
  const pad = 2
  const coords = slice.map((v, i) => {
    const x = pad + (i / Math.max(1, slice.length - 1)) * (w - pad * 2)
    const y = pad + (1 - (v - min) / span) * (h - pad * 2)
    return `${x.toFixed(1)},${y.toFixed(1)}`
  })
  const improving = slice[slice.length - 1] <= slice[0]
  const stroke = improving ? '#4ade80' : '#fbbf24'
  const fill = improving ? 'rgba(74, 222, 128, 0.18)' : 'rgba(251, 191, 36, 0.16)'
  const area = `${pad},${h - pad} ${coords.join(' ')} ${w - pad},${h - pad}`
  svg.innerHTML = `
    <polygon points="${area}" fill="${fill}"></polygon>
    <polyline points="${coords.join(' ')}" fill="none" stroke="${stroke}" stroke-width="1.6" stroke-linejoin="round" stroke-linecap="round"></polyline>
  `
}

function lossVsBestTone (ma, best) {
  if (ma == null || best == null) return 'muted'
  const gap = Number(ma) - Number(best)
  if (gap <= 0.0005) return 'best'
  if (gap < 0.02) return 'ok'
  if (gap < 0.08) return 'warn'
  return 'bad'
}

function applyRunChrome (job) {
  const tone = statusTone(job.status)
  const card = document.getElementById('run-progress')
  if (card) {
    card.classList.remove('tone-ok', 'tone-warn', 'tone-bad', 'tone-info', 'is-active')
    card.classList.add('tone-' + tone)
    if (['training', 'sampling', 'preprocessing', 'queued'].includes(String(job.status || ''))) {
      card.classList.add('is-active')
    }
  }
  const bar = document.getElementById('run-bar')
  if (bar) {
    bar.classList.remove('bar-ok', 'bar-warn', 'bar-bad', 'bar-info')
    bar.classList.add('bar-' + (tone === 'muted' ? 'info' : tone))
  }
  const pill = document.getElementById('run-status-pill')
  if (pill) {
    pill.className = 'run-pill tone-' + tone
    pill.textContent = displayStatus(job.status, job.phase)
  }
}

function buildHealthChips (job, points) {
  const chips = []
  const status = String(job.status || 'idle')
  chips.push({ text: displayStatus(status, job.phase), tone: statusTone(status) })

  const series = latestRunPoints(points || [])
  const last = series[series.length - 1]
  const prev = series.length > 1 ? series[series.length - 2] : null
  if (last && typeof last.smoothed_loss === 'number' && prev && typeof prev.smoothed_loss === 'number') {
    const d = last.smoothed_loss - prev.smoothed_loss
    if (d < -0.0005) chips.push({ text: 'MA improving', tone: 'ok' })
    else if (d > 0.0005) chips.push({ text: 'MA rising', tone: 'warn' })
    else chips.push({ text: 'MA flat', tone: 'muted' })
  }

  if (job.best_loss != null && job.smoothed_loss != null) {
    const gap = Number(job.smoothed_loss) - Number(job.best_loss)
    if (gap <= 0.0005) chips.push({ text: 'at best', tone: 'best' })
    else chips.push({ text: `+${gap.toFixed(4)} vs best`, tone: lossVsBestTone(job.smoothed_loss, job.best_loss) })
  }

  const vram = vramTone(job)
  if (vram.hint) chips.push({ text: `VRAM ${vram.hint}`, tone: vram.tone })

  if (job.step_seconds != null) {
    const pace = Number(job.step_seconds)
    if (pace > 0 && pace < 20) chips.push({ text: 'fast steps', tone: 'ok' })
    else if (pace >= 45) chips.push({ text: 'slow steps', tone: 'warn' })
  }

  if (job.sample_pending) chips.push({ text: 'sample queued', tone: 'info' })
  if (status === 'error') chips.push({ text: 'check console', tone: 'bad' })
  if (status === 'done') chips.push({ text: 'ready for ComfyUI', tone: 'ok' })

  return chips
}

function runStallSeconds (job) {
  const name = job.name || '_run'
  const key = [job.phase, job.message, job.detail, job.current, job.status].join('|')
  const now = Date.now()
  const prev = jobStall[name]
  if (!prev || prev.key !== key) jobStall[name] = { key, at: now }
  return (now - jobStall[name].at) / 1000
}

function runDetailText (job, stall) {
  if (job.error) return job.error
  const loading = /loading |demucs|vocal split/i.test(job.message || '')
  const quiet = stall >= 4 && (job.status === 'preprocessing' || job.phase === 'demucs' || job.phase === 'dav_encode')
  if (quiet && loading) {
    return `Demucs vocal split on CPU — often 1–3 min/song. DAV encode is a few seconds after this. · ${fmtElapsed(stall)} on this song`
  }
  if (quiet && job.detail) return `${job.detail} · ${fmtElapsed(stall)} on this step`
  if (job.detail) return stall >= 4 ? `${job.detail} · ${fmtElapsed(stall)} on this step` : job.detail
  if (job.status === 'preprocessing') {
    return stall >= 4
      ? `Still working · ${fmtElapsed(stall)} on this step. If vocal-forward is on, this is Demucs, not DAV.`
      : 'Songs are encoded once into the job cache, then training reuses those latents.'
  }
  return ''
}

function pipelineHtml (job) {
  const phase = job.phase || job.status || 'idle'
  const davLabel = phase === 'demucs' ? '2 · Vocal split' : '2 · DAV encode'
  const davTip = phase === 'demucs' ? 'Demucs stem (slow)' : 'Cache latents'
  const steps = [
    { id: 'preprocess', label: '1 · Dataset', tip: 'Scan songs once' },
    { id: 'dav_encode', label: davLabel, tip: davTip },
    { id: 'text_encode', label: '3 · Text cache', tip: 'Caption / lyrics cond' },
    { id: 'training', label: '4 · Train LoRA', tip: 'Reuse cache each step' },
  ]
  const order = {
    idle: -1, queued: 0, weights: 0, dav_load: 0, preprocess: 0,
    demucs: 1, dav_encode: 1, dav_done: 1, text_load: 2, text_encode: 2, text_skip: 2, preprocess_done: 2,
    training: 3, sampling: 3, done: 4, stopped: 4, error: 4, stopping: 3,
  }
  const active = order[phase] ?? order[job.status] ?? -1
  const fail = String(job.status) === 'error'
  return steps.map((step, index) => {
    let cls = 'run-step'
    if (fail && active === index) cls += ' error'
    else if (active > index) cls += ' done'
    else if (active === index) cls += ' active'
    return `<div class="${cls}"><strong>${step.label}</strong><span>${step.tip}</span></div>`
  }).join('')
}

async function tickRun () {
  if (!editingName) return
  const job = await api('/api/jobs/' + encodeURIComponent(editingName))
  syncRunControls(job)
  const runTitle = document.getElementById('run-title')
  if (runTitle) {
    runTitle.textContent = (jobIsActive(job.status) ? 'Live Run · ' : 'Run · ') + editingName
  }
  const pct = Math.max(0, Math.min(100, Number(job.progress) || 0))
  applyRunChrome(job)
  setHtml(document.getElementById('run-pipeline'), pipelineHtml(job))
  const stall = runStallSeconds(job)
  setText(document.getElementById('run-message'), job.message || job.status || 'Idle')
  setText(document.getElementById('run-detail'), runDetailText(job, stall))
  setText(document.getElementById('run-percent'), pct.toFixed(0) + '%')
  const finishEl = document.getElementById('run-finish')
  if (finishEl) {
    const finish = job.eta_seconds != null ? fmtClock(job.eta_seconds) : ''
    setText(finishEl, finish ? 'done ~ ' + finish : '')
  }
  const bar = document.getElementById('run-bar')
  if (bar) bar.style.width = pct + '%'
  const count = job.total ? `${job.current || 0} / ${job.total}` : ''
  const etaLine = fmtEtaLine(job)
  setText(document.getElementById('run-eta'), [count, etaLine].filter(Boolean).join(' · '))

  const isText = (job.phase === 'text_encode' || job.phase === 'text_load' || job.phase === 'text_skip')
  const isTrain = (job.phase === 'training' || job.status === 'training' || job.status === 'sampling')
  setText(document.getElementById('st-status'), displayStatus(job.status, job.phase))
  setStatTone('status', statusTone(job.status))
  setText(document.getElementById('st-phase'), job.phase || '—')
  setStatTone('phase', isTrain || isText ? 'info' : (job.status === 'done' ? 'ok' : 'muted'))
  setText(document.getElementById('st-count-label'), isTrain ? 'Step' : (isText ? 'Chunks' : 'Songs'))
  setText(
    document.getElementById('st-count'),
    isTrain
      ? `${job.step || 0} / ${job.steps_total || '—'}`
      : (job.total ? `${job.current || 0} / ${job.total}` : '—')
  )
  setStatTone('count', isTrain ? 'info' : 'muted')

  setText(document.getElementById('st-loss'), job.loss == null ? '—' : Number(job.loss).toFixed(5))
  setText(
    document.getElementById('st-ma'),
    job.smoothed_loss == null ? '—' : Number(job.smoothed_loss).toFixed(5)
  )
  setText(
    document.getElementById('st-best'),
    job.best_loss == null ? '—' : Number(job.best_loss).toFixed(5)
  )
  const bestStepEl = document.getElementById('st-best-step')
  if (bestStepEl) {
    setText(bestStepEl, job.best_step ? ('at step ' + job.best_step) : '—')
  }

  const bestTone = lossVsBestTone(job.smoothed_loss, job.best_loss)
  setStatTone('ma', bestTone === 'best' ? 'best' : bestTone)
  if (job.best_step && job.best_step !== lastBestStepSeen) {
    setStatTone('best', 'best')
    document.querySelector('[data-stat="best"]')?.classList.add('tone-pulse')
    lastBestStepSeen = job.best_step
  } else {
    setStatTone('best', job.best_loss != null ? 'ok' : 'muted')
  }

  const ago = document.getElementById('st-best-ago')
  if (ago) {
    if (job.best_step && job.step) {
      const behind = Math.max(0, Number(job.step) - Number(job.best_step))
      setText(ago, behind === 0 ? 'just now' : behind + ' steps ago')
      ago.className = 'stat-delta' + (behind === 0 ? ' tone-best' : behind > 100 ? ' tone-warn' : '')
    } else if (job.best_step) {
      setText(ago, 'click to open file')
      ago.className = 'stat-delta'
    } else setText(ago, '')
  }

  const vram = vramTone(job)
  const totalBit = job.vram_total_gb ? ` / ${Number(job.vram_total_gb).toFixed(1)}` : ''
  const pctBit = job.vram_pct != null && job.vram_total_gb ? ` (${Number(job.vram_pct).toFixed(0)}%)` : ''
  setText(
    document.getElementById('st-vram'),
    ((Number(job.vram_gb) || 0).toFixed(2) + totalBit + ' GiB' + pctBit)
  )
  setStatTone('vram', vram.tone)
  const vhint = document.getElementById('st-vram-hint')
  if (vhint) {
    setText(vhint, vram.hint)
    vhint.className = 'stat-delta tone-' + (vram.tone || 'muted')
  }

  setText(
    document.getElementById('st-lr'),
    job.lr == null ? '—' : Number(job.lr).toExponential(2)
  )
  setText(
    document.getElementById('st-pace'),
    job.step_seconds == null ? '—' : Number(job.step_seconds).toFixed(0) + 's'
  )
  setStatTone('eta', job.eta_seconds != null ? 'info' : 'muted')
  setText(document.getElementById('st-elapsed'), fmtElapsed(job.elapsed))
  setText(document.getElementById('st-eta'), job.eta_seconds != null ? fmtElapsed(job.eta_seconds) : '—')
  setText(
    document.getElementById('st-next'),
    job.next_phase
      ? (job.next_eta_seconds != null ? `${job.next_phase} ~ ${fmtElapsed(job.next_eta_seconds)}` : job.next_phase)
      : '—'
  )
  setText(document.getElementById('st-action'), job.action || '—')
  setText(document.getElementById('st-micro'), job.microbatch || '—')
  setText(document.getElementById('st-window'), job.window || '—')
  setText(
    document.getElementById('st-holdout'),
    job.holdout_ma != null
      ? Number(job.holdout_ma).toFixed(5)
      : (job.holdout_loss != null ? Number(job.holdout_loss).toFixed(5) : '—')
  )
  setText(document.getElementById('st-best-metric'), job.best_metric || '—')
  setText(
    document.getElementById('st-sigma'),
    job.sigma == null || job.sigma === '' ? '—' : Number(job.sigma).toFixed(3)
  )
  const liveBits = [
    job.detail,
    job.microbatch ? 'accum ' + job.microbatch : '',
    job.window ? 'window ' + job.window : '',
    job.latent_frames ? job.latent_frames + ' latent frames' : '',
  ].filter(Boolean)
  setText(document.getElementById('run-live'), liveBits.join(' · ') || 'Waiting for the next train tick…')
  const forceBtn = document.getElementById('force-sample')
  if (forceBtn) {
    const canForce = isTrain && (job.status === 'training' || job.status === 'sampling')
    forceBtn.disabled = !canForce
    forceBtn.textContent = job.sample_pending ? 'Sample queued…' : 'Force Sample'
  }
  const datasetNote = job.dataset_summary
    ? `Dataset: ${job.dataset_summary.files} file(s), ${job.dataset_summary.source_groups} source group(s), ~${job.dataset_summary.estimated_chunks} chunks.`
    : ''
  const warningNote = (job.warnings || []).length
    ? ' Warnings: ' + job.warnings.join(' ')
    : ''
  setText(
    document.getElementById('run-explain'),
    (isTrain
      ? 'Green = improving / at best. Amber = rising or behind best. Red = error / VRAM hot. Yellow spark on Best = new best LoRA written.'
      : 'Preprocess encodes each song once into DAV latents + text embeddings. This is the slow part without a DAV encoder. Training comes after and reuses the cache.')
      + (datasetNote ? ' ' + datasetNote : '')
      + warningNote
  )

  const now = Date.now()
  if (lastExtrasAt && now - lastExtrasAt < 2000) return
  lastExtrasAt = now

  const extras = await Promise.all([
    api('/api/jobs/' + encodeURIComponent(editingName) + '/logs'),
    api('/api/jobs/' + encodeURIComponent(editingName) + '/metrics'),
    api('/api/jobs/' + encodeURIComponent(editingName) + '/samples'),
  ])
  const logs = extras[0]
  const metrics = extras[1]
  const samples = extras[2]
  const points = metrics.points || []

  const series = latestRunPoints(points)
  const lastPt = series[series.length - 1]
  const prevPt = series.length > 1 ? series[series.length - 2] : null
  const lossDelta = fmtDelta(lastPt && lastPt.loss, prevPt && prevPt.loss)
  const maDelta = fmtDelta(lastPt && lastPt.smoothed_loss, prevPt && prevPt.smoothed_loss)
  const lossDeltaEl = document.getElementById('st-loss-delta')
  const maDeltaEl = document.getElementById('st-ma-delta')
  if (lossDeltaEl) {
    setText(lossDeltaEl, lossDelta.text)
    lossDeltaEl.className = 'stat-delta' + (lossDelta.tone ? ' tone-' + lossDelta.tone : '')
    setStatTone('loss', lossDelta.tone === 'ok' ? 'ok' : (lossDelta.tone === 'warn' ? 'warn' : 'muted'))
  }
  if (maDeltaEl) {
    setText(maDeltaEl, maDelta.text)
    maDeltaEl.className = 'stat-delta' + (maDelta.tone ? ' tone-' + maDelta.tone : '')
  }

  const chips = buildHealthChips(job, points)
  const healthKey = chips.map((c) => c.text + c.tone).join('|')
  if (healthKey !== lastHealthKey) {
    lastHealthKey = healthKey
    setHtml(
      document.getElementById('run-health'),
      chips.map((c) => `<span class="health-chip tone-${c.tone}">${escapeHtml(c.text)}</span>`).join('')
    )
  }

  const logEl = document.getElementById('log-tail')
  const nextLog = logs.text || ''
  if (nextLog !== lastLogText) {
    const atBottom = logEl.scrollHeight - logEl.scrollTop - logEl.clientHeight < 40
    lastLogText = nextLog
    logEl.innerHTML = renderColoredLog(nextLog, logFilter)
    if (atBottom) logEl.scrollTop = logEl.scrollHeight
  }

  paintSparkline(points)

  const chartKey = points.length
    ? points.length + ':' + points[points.length - 1].step + ':' + points[points.length - 1].loss
      + ':' + (points[points.length - 1].smoothed_loss ?? '')
      + ':' + (points[points.length - 1].best_step ?? '')
    : '0'
  if (chartKey !== lastChartKey) {
    lastChartKey = chartKey
    drawChart(points)
    document.getElementById('loss-chart').style.opacity = points.length ? '1' : '0.35'
  }

  const sampleKey = (samples.files || []).map((f) => f.rel + ':' + (f.step ?? '')).join('\n') + '|' + sampleFilter
  if (sampleKey !== lastSampleKey) {
    lastSampleKey = sampleKey
    sampleFilesCache = samples.files || []
    renderSampleBrowser(sampleFilesCache)
  }

  maybeNotifyRun(job)
}

function renderSampleBrowser (files) {
  const root = document.getElementById('sample-list')
  if (!root || !editingName) return
  let list = files.slice()
  const latestStep = list.reduce((m, f) => (f.step != null && f.step > m ? f.step : m), -1)
  if (sampleFilter === 'pinned') list = list.filter((f) => isSamplePinned(editingName, f.rel))
  if (sampleFilter === 'latest') list = list.filter((f) => f.step === latestStep)
  const html = list.map((f, i) => {
    const pinned = isSamplePinned(editingName, f.rel)
    const stepLabel = f.step != null ? `step ${f.step}` : 'sample'
    const newest = f.step === latestStep
    return `
      <div class="sample-item${newest ? ' is-newest' : ''}${pinned ? ' is-pinned' : ''}">
        <div class="sample-meta">
          <div class="sample-tags">
            <span class="health-chip tone-info">${escapeHtml(stepLabel)}</span>
            ${f.prompt ? `<span class="health-chip">${escapeHtml(f.prompt)}</span>` : ''}
            ${newest ? '<span class="health-chip tone-ok">latest</span>' : ''}
            ${pinned ? '<span class="health-chip tone-best">pinned</span>' : ''}
          </div>
          <button type="button" class="btn-ghost sample-pin" data-rel="${escapeHtml(f.rel)}">${pinned ? 'Unpin' : 'Pin'}</button>
        </div>
        <div class="sample-name" title="${escapeHtml(f.rel)}">${escapeHtml(f.rel)}</div>
        <audio controls src="/api/jobs/${encodeURIComponent(editingName)}/samples/${f.rel}"></audio>
      </div>`
  }).join('') || `<p class="muted">${sampleFilter === 'pinned' ? 'No pinned samples yet.' : 'No samples yet — they appear every sample.every_n_steps (or Force Sample).'}</p>`
  setHtml(root, html)
  root.querySelectorAll('.sample-pin').forEach((btn) => {
    btn.addEventListener('click', (ev) => {
      ev.preventDefault()
      toggleSamplePin(editingName, btn.dataset.rel)
      renderSampleBrowser(sampleFilesCache)
    })
  })
}

function maybeNotifyRun (job) {
  const status = String(job.status || '')
  // First poll after opening Live Run: seed only, avoid replaying past events.
  if (lastNotifyStatus === '' && lastNotifyBestStep == null) {
    lastNotifyStatus = status || 'idle'
    lastNotifyBestStep = job.best_step || null
    return
  }
  if (status && status !== lastNotifyStatus) {
    if (status === 'done') toast('Job finished', job.name || editingName || '', 'ok')
    if (status === 'error') toast('Job error', job.error || job.message || '', 'bad')
    if (status === 'stopped') toast('Job stopped', job.name || editingName || '', 'warn')
    lastNotifyStatus = status
  }
  if (job.best_step && job.best_step !== lastNotifyBestStep) {
    toast('New best LoRA', `step ${job.best_step} · ${Number(job.best_loss).toFixed(5)}`, 'best')
    lastNotifyBestStep = job.best_step
  }
}

async function saveJob () {
  const config = readForm()
  const name = config.job && config.job.name
  if (!name) throw new Error('Job name is required')
  const exists = editingName === name
  if (exists) await api('/api/jobs/' + encodeURIComponent(name), { method: 'PUT', body: JSON.stringify(config) })
  else await api('/api/jobs', { method: 'POST', body: JSON.stringify(config) })
  editingName = name
  await refreshJobs()
  alert('Saved ' + name)
}

const APP_ABOUT = {
  name: 'MiniMax Music 3 LoRA',
    version: '1.5.2',
  date: '2026-08-14',
  blurb: 'Local fp16 DiT LoRA trainer. Does not import ComfyUI Python. MIT.',
  changes: [
    'Live reopens after done / stopped / error so you can still read the chart, console, and samples.',
    'start.bat quotes PYTHONPATH (repo path has a space), skips pip when the venv is ready, and waits for the UI before opening the browser.',
    'Job names are sanitized like dataset names so they cannot escape jobs/ or output/jobs/.',
    'Caption-only sidecar edits rebuild text, not DAV. cache_text_embeddings cannot be turned off. Delete job warns that cache and LoRAs go too.',
    'Default chunks are 16s tiles (2s overlap). DAV and Hybrid-LM encode the full tile so training is not stuck on the first 16s of a 45s window.',
    'Text cache fingerprints full-chunk span. Short or crop-capped cond files are rebuilt; changing crop no longer forces a DAV redo.',
    'Mid-train CFG uses sample_uncond.pt encoded at sample duration, not the shorter train uncond.',
    'GPU presets match chunk to crop on 8–16 GB. Quality uses 45s chunks.',
  ],
}

function modelStatusCard (data) {
  if (!data || data.error) {
    return `<div class="card"><h2>Music 3 checkpoints</h2><p class="warn">${escapeHtml((data && data.error) || 'Status unavailable')}</p></div>`
  }
  const rows = (items) => Object.values(items || {}).map((item) => `
    <div class="model-row">
      <div><strong>${escapeHtml(item.label)}</strong><div class="muted">${escapeHtml(item.path || 'Set models root first')}</div></div>
      <span class="${item.ready ? 'ok' : 'warn'}">${item.ready ? 'ready' : 'missing'}</span>
    </div>`).join('')
  const requiredKeys = Object.keys(data.models || {})
  const optionalKeys = Object.keys(data.optional_models || {})
  const missingRequired = requiredKeys.filter((key) => !(data.models[key] || {}).ready)
  const missingOptional = optionalKeys.filter((key) => !(data.optional_models[key] || {}).ready)
  return `<div class="card"><h2>Music 3 checkpoints</h2>
    <p class="muted">Required Music 3 weights download only after you confirm. Optional dav.pth makes preprocess a one-pass encode.</p>
    <div class="model-list">${rows(data.models)}${rows(data.optional_models)}</div>
    <div class="row">
      ${missingRequired.length ? `<button type="button" class="primary" data-model-download="${missingRequired.join(',')}">Download missing required</button>` : '<span class="ok">All required checkpoints ready</span>'}
      ${missingOptional.length ? `<button type="button" class="btn-ghost" data-model-download="${missingOptional.join(',')}">Download optional dav.pth</button>` : ''}
    </div>
  </div>`
}

async function loadSettings () {
  const settings = await api('/api/settings')
  let models = null
  try { models = await api('/api/models') } catch (err) { models = { error: err.message } }
  const form = document.getElementById('settings-form')
  const soundOn = localStorage.getItem('m3_notify_sound') !== '0'
  form.innerHTML = `
    ${modelStatusCard(models)}
    <div class="card"><h2>Comfy / model paths</h2><div class="grid">${SETTING_FIELDS.filter(([k]) => !k.startsWith('notify_')).map(([key, label, type]) => {
      if (type === 'bool') {
        return `<label class="check wide"><input data-s="${key}" type="checkbox" ${settings[key] ? 'checked' : ''}/><span>${label}${help(key)}</span></label>`
      }
      return `<label class="wide"><span>${label}${help(key)}</span><input class="field" data-s="${key}" value="${(settings[key] ?? '').toString().replace(/"/g, '&quot;')}" /></label>`
    }).join('')}</div><p class="muted">INT8 convrot DiT is not offered as a train target.</p></div>
    <div class="card"><h2>Notifications</h2><div class="grid">
      <label class="wide"><span>Webhook URL${help('notify_webhook_url')}</span><input class="field" data-s="notify_webhook_url" value="${(settings.notify_webhook_url ?? '').toString().replace(/"/g, '&quot;')}" placeholder="https://discord.com/api/webhooks/…" /></label>
      <label class="check"><input data-s="notify_on_done" type="checkbox" ${settings.notify_on_done !== false ? 'checked' : ''}/><span>Webhook on finished${help('notify_on_done')}</span></label>
      <label class="check"><input data-s="notify_on_best" type="checkbox" ${settings.notify_on_best !== false ? 'checked' : ''}/><span>Webhook on new best${help('notify_on_best')}</span></label>
      <label class="check"><input id="notify-sound" type="checkbox" ${soundOn ? 'checked' : ''}/><span>Play UI sound on toast</span></label>
    </div><p class="muted">Toasts always appear in the UI. Webhooks need a server restart to pick up new settings mid-run.</p></div>
    <div class="card about-card">
      <h2>About</h2>
      <div class="about-head">
        <strong>${APP_ABOUT.name}</strong>
        <span class="badge">${APP_ABOUT.version}</span>
        <span class="muted">${APP_ABOUT.date}</span>
      </div>
      <p class="muted about-blurb">${APP_ABOUT.blurb}</p>
      <h3 class="about-sub">Latest changes</h3>
      <ul class="about-changes">${APP_ABOUT.changes.map((line) => `<li>${line}</li>`).join('')}</ul>
    </div>`
  document.getElementById('notify-sound')?.addEventListener('change', (ev) => {
    localStorage.setItem('m3_notify_sound', ev.target.checked ? '1' : '0')
  })
}

document.getElementById('settings-form').addEventListener('click', async (ev) => {
  const btn = ev.target.closest('[data-model-download]')
  if (!btn) return
  const keys = btn.dataset.modelDownload.split(',').filter(Boolean)
  if (!keys.length) return
  if (!confirm('Download the selected Music 3 checkpoint(s) from Hugging Face now?')) return
  btn.disabled = true
  try {
    const result = await api('/api/models/download', {
      method: 'POST',
      body: JSON.stringify({ keys }),
    })
    await loadSettings()
    alert(`Downloaded ${result.downloaded.length} checkpoint(s).`)
  } catch (err) {
    btn.disabled = false
    alert(err.message)
  }
})

document.querySelectorAll('.sidebar nav button').forEach((btn) => {
  btn.addEventListener('click', async () => {
    show(btn.dataset.view)
    if (btn.dataset.view === 'jobs') await refreshJobs()
    if (btn.dataset.view === 'datasets') await refreshDatasets()
    if (btn.dataset.view === 'new' && current) await renderForm(current)
    if (btn.dataset.view === 'settings') await loadSettings()
  })
})
document.querySelector('[data-go="new"]').addEventListener('click', async () => {
  show('new')
  if (current) await renderForm(current)
})
document.getElementById('tab-form').addEventListener('click', () => {
  document.getElementById('job-form').classList.remove('hidden')
  document.getElementById('job-json').classList.add('hidden')
  document.getElementById('tab-form').classList.add('active')
  document.getElementById('tab-json').classList.remove('active')
})
document.getElementById('tab-json').addEventListener('click', () => {
  document.getElementById('job-json').value = JSON.stringify(readForm(), null, 2)
  document.getElementById('job-form').classList.add('hidden')
  document.getElementById('job-json').classList.remove('hidden')
  document.getElementById('tab-form').classList.remove('active')
  document.getElementById('tab-json').classList.add('active')
})

function findPreset (key) {
  if (JOB_PRESETS[key]) return JOB_PRESETS[key]
  return GPU_PRESETS.find((item) => item.id === key) || null
}

function setPresetHint (text) {
  const el = document.getElementById('preset-hint')
  if (el) el.textContent = text || ''
}

function fillGpuPresetSelect () {
  const select = document.getElementById('gpu-preset')
  if (!select || select.dataset.filled === '1') return
  const groups = new Map()
  GPU_PRESETS.forEach((item) => {
    const list = groups.get(item.vram) || []
    list.push(item)
    groups.set(item.vram, list)
  })
  groups.forEach((items, vram) => {
    const group = document.createElement('optgroup')
    group.label = vram + ' GB'
    items.forEach((item) => {
      const opt = document.createElement('option')
      opt.value = item.id
      opt.textContent = vram + ' GB · ' + item.cards
      group.appendChild(opt)
    })
    select.appendChild(group)
  })
  select.dataset.filled = '1'
}

function applyJobPreset (key) {
  const preset = findPreset(key)
  if (!preset || !current) return
  const base = readForm()
  Object.entries(preset.patch).forEach(([path, value]) => set(base, path, value))
  current = base
  renderForm(current)
  const json = document.getElementById('job-json')
  if (json) json.value = JSON.stringify(current, null, 2)
  const gpu = GPU_PRESETS.find((item) => item.id === key)
  const name = gpu ? (gpu.vram + ' GB · ' + gpu.cards) : (preset.label || key)
  setPresetHint('Applied ' + name + (preset.hint ? ' — ' + preset.hint : ''))
}

document.getElementById('job-presets').addEventListener('click', (ev) => {
  const btn = ev.target.closest('[data-preset]')
  if (!btn) return
  applyJobPreset(btn.dataset.preset)
})
document.getElementById('gpu-preset')?.addEventListener('change', (ev) => {
  const key = ev.target.value
  if (!key) return
  applyJobPreset(key)
})
fillGpuPresetSelect()

document.getElementById('save-job').addEventListener('click', () => saveJob().catch((err) => alert(err.message)))
document.getElementById('save-settings').addEventListener('click', async () => {
  const payload = {}
  document.querySelectorAll('[data-s]').forEach((el) => {
    if (el.type === 'checkbox') payload[el.dataset.s] = el.checked
    else if (el.dataset.s === 'ui_port') payload[el.dataset.s] = Number(el.value)
    else payload[el.dataset.s] = el.value
  })
  await api('/api/settings', { method: 'PUT', body: JSON.stringify(payload) })
  if (payload.ui_token) localStorage.setItem('m3_ui_token', payload.ui_token)
  alert('Settings saved')
})
document.getElementById('jobs-list').addEventListener('click', async (ev) => {
  const btn = ev.target.closest('button')
  if (!btn || btn.disabled) return
  const name = btn.dataset.name
  try {
    if (btn.dataset.act === 'open') await openJob(name)
    if (btn.dataset.act === 'run') await openRun(name)
    if (btn.dataset.act === 'start') { await api('/api/jobs/' + encodeURIComponent(name) + '/start', { method: 'POST' }); await openRun(name) }
    if (btn.dataset.act === 'stop') { await api('/api/jobs/' + encodeURIComponent(name) + '/stop', { method: 'POST' }); await refreshJobs() }
    if (btn.dataset.act === 'dataset') {
      const job = await api('/api/jobs/' + encodeURIComponent(name))
      const folder = (job.config && job.config.dataset && job.config.dataset.folder) || ''
      const dsName = folder.split(/[/\\]/).filter(Boolean).pop() || name
      await openDataset(dsName)
    }
    if (btn.dataset.act === 'clone') {
      const next = prompt('Clone as', name + '_copy')
      if (!next) return
      await api('/api/jobs/' + encodeURIComponent(name) + '/clone', { method: 'POST', body: JSON.stringify({ name: next }) })
      await refreshJobs()
    }
    if (btn.dataset.act === 'delete') {
      if (!confirm('Delete job ' + name + '? This removes its JSON, DAV/text cache, LoRAs, logs, and sample WAVs.')) return
      await api('/api/jobs/' + encodeURIComponent(name), { method: 'DELETE' })
      await refreshJobs()
    }
  } catch (err) {
    alert(err.message)
  }
})
document.getElementById('back-jobs').addEventListener('click', async () => {
  show('jobs')
  await refreshJobs()
})
document.getElementById('start-job').addEventListener('click', async () => {
  if (!editingName) return alert('Open a job first')
  const btn = document.getElementById('start-job')
  if (btn.disabled) return
  try {
    await api('/api/jobs/' + encodeURIComponent(editingName) + '/start', { method: 'POST' })
    await tickRun()
  } catch (err) { alert(err.message) }
})
document.getElementById('force-sample').addEventListener('click', async () => {
  if (!editingName) return alert('Open a job first')
  const btn = document.getElementById('force-sample')
  if (btn.disabled) return
  try {
    btn.disabled = true
    await api('/api/jobs/' + encodeURIComponent(editingName) + '/sample', { method: 'POST' })
    await tickRun()
  } catch (err) {
    alert(err.message)
    await tickRun().catch(() => {})
  }
})
document.getElementById('stop-job').addEventListener('click', async () => {
  if (!editingName) return
  const btn = document.getElementById('stop-job')
  if (btn.disabled) return
  try {
    await api('/api/jobs/' + encodeURIComponent(editingName) + '/stop', { method: 'POST' })
    tickBench().catch(() => {})
    await tickRun().catch(() => {})
  } catch (err) { alert(err.message) }
})

let dsName = null
let dsData = null
let dsClip = null

function fmtTime (seconds) {
  if (seconds == null || Number.isNaN(seconds)) return '—'
  const s = Math.round(seconds)
  return Math.floor(s / 60) + ':' + String(s % 60).padStart(2, '0')
}

function fmtSize (bytes) {
  if (bytes < 1024 * 1024) return (bytes / 1024).toFixed(0) + ' KB'
  return (bytes / (1024 * 1024)).toFixed(1) + ' MB'
}

async function apiUpload (path, formData) {
  const h = {}
  if (token) h['x-ui-token'] = token
  const res = await fetch(path, { method: 'POST', headers: h, body: formData })
  if (!res.ok) {
    let detail = res.statusText
    try { detail = (await res.json()).detail || detail } catch (err) {}
    throw new Error(detail)
  }
  return res.json()
}

function authAudioUrl (path) {
  return path
}

async function refreshDatasets () {
  const data = await api('/api/datasets')
  const root = document.getElementById('ds-folders')
  if (!data.datasets.length) {
    root.innerHTML = `<p class="muted">No datasets yet. Create one to start.</p>`
  } else {
    root.innerHTML = data.datasets.map((ds) => {
      const bits = [`${ds.clips} clip${ds.clips === 1 ? '' : 's'}`]
      if (ds.missing_captions) bits.push(`${ds.missing_captions} need caption`)
      if (ds.trigger_conflict) bits.push('trigger conflict')
      return `<button type="button" data-ds="${escapeHtml(ds.name)}" class="${ds.name === dsName ? 'active' : ''}">${escapeHtml(ds.name)} <span class="muted">· ${bits.join(' · ')}</span></button>`
    }).join('')
  }
  if (!dsName && data.datasets[0]) await loadDataset(data.datasets[0].name)
  else if (dsName) await loadDataset(dsName)
}

async function openDataset (name) {
  dsName = name
  show('datasets')
  await refreshDatasets()
}

async function loadDataset (name) {
  dsName = name
  document.querySelectorAll('#ds-folders button').forEach((btn) => {
    btn.classList.toggle('active', btn.dataset.ds === name)
  })
  try {
    dsData = await api('/api/datasets/' + encodeURIComponent(name))
  } catch (err) {
    dsData = { name, clips: [], count: 0, missing_captions: 0, missing_lyrics: 0, path: '', total_seconds: 0 }
    document.getElementById('ds-title').textContent = name + ' (empty / missing)'
    document.getElementById('ds-meta').textContent = err.message
    document.getElementById('ds-clips').innerHTML = '<p class="muted">Create this folder or pick another dataset.</p>'
    return
  }
  document.getElementById('ds-title').textContent = dsData.name
  const triggerNote = dsData.trigger ? ' · trigger ' + dsData.trigger : ''
  const triggerWarning = dsData.trigger_conflict
    ? ' · WARNING: conflicting triggers — apply one trigger to all clips before training'
    : ''
  document.getElementById('ds-meta').textContent = `${dsData.path || ''}${triggerNote}${triggerWarning}`
  const stats = document.getElementById('ds-stats')
  if (stats) {
    const cap = dsData.missing_captions
      ? `<span class="warn">${dsData.missing_captions} captions missing</span>`
      : '<span class="ok">captions ok</span>'
    const lyr = dsData.missing_lyrics
      ? `<span class="warn">${dsData.missing_lyrics} lyrics missing</span>`
      : '<span class="ok">lyrics ok</span>'
    stats.innerHTML = `${dsData.count || 0} clips · ${fmtTime(dsData.total_seconds)} · ${cap} · ${lyr}`
  }
  if (!dsClip && dsData.trigger) document.getElementById('ds-trigger').value = dsData.trigger
  renderClips()
  if (dsClip) {
    const found = (dsData.clips || []).find((c) => c.name === dsClip.name)
    if (found) selectClip(found)
  }
}

function renderClips () {
  const clips = dsData && dsData.clips ? dsData.clips : []
  const root = document.getElementById('ds-clips')
  if (!clips.length) {
    root.innerHTML = '<p class="muted">No audio yet. Use Add audio, Import folder, or drop files on the dashed area.</p>'
    return
  }
  root.innerHTML = clips.map((clip) => `
    <div class="ds-clip ${dsClip && dsClip.name === clip.name ? 'active' : ''}" data-clip="${encodeURIComponent(clip.name)}">
      <div>
        <div class="name">${escapeHtml(clip.name)}</div>
        <div class="muted">${fmtTime(clip.duration)} · ${fmtSize(clip.bytes)}</div>
      </div>
      <div class="ds-clip-badges">
        <span class="badge ${clip.has_caption ? 'done' : 'error'}">${clip.has_caption ? 'caption' : 'no caption'}</span>
        <span class="badge ${clip.has_lyrics ? 'done' : 'queued'}">${clip.has_lyrics ? 'lyrics' : 'no lyrics'}</span>
      </div>
    </div>
  `).join('')
}

function drawWave (peaks) {
  const canvas = document.getElementById('ds-wave')
  const ctx = canvas.getContext('2d')
  const w = canvas.width = canvas.clientWidth || 400
  const h = canvas.height
  ctx.fillStyle = '#0b1016'
  ctx.fillRect(0, 0, w, h)
  if (!peaks || !peaks.length) return
  ctx.fillStyle = '#3b82f6'
  const bar = w / peaks.length
  peaks.forEach((p, i) => {
    const bh = Math.max(1, p * (h - 8))
    ctx.fillRect(i * bar, (h - bh) / 2, Math.max(1, bar - 1), bh)
  })
}

function updatePreview () {
  const trigger = document.getElementById('ds-trigger').value || '[trigger]'
  const genre = document.getElementById('ds-genre').value
  const bpm = document.getElementById('ds-bpm').value
  const key = document.getElementById('ds-key').value
  const bits = [genre, bpm ? bpm + ' BPM' : '', key].filter(Boolean).join(', ')
  const vocal = document.getElementById('ds-instrumental').checked
    ? 'instrumental, no lead vocal.'
    : trigger + ', distinctive singer identity, keep the original vocal timbre, phrasing, accent, and emotion.'
  const body = document.getElementById('ds-caption').value
  document.getElementById('ds-preview').textContent =
    'Music 3 prompt preview:\nGlobal Metadata: ' + (bits || 'reference') + '. ' + body +
    '\n\nVocal Details: ' + vocal
}

function displaySourceGroup (value) {
  const v = String(value || '').trim()
  if (!v) return ''
  if (/^[a-zA-Z]:[\\/]/.test(v) || v.startsWith('\\\\') || v.startsWith('/')) return ''
  return v
}

function selectClip (clip) {
  dsClip = clip
  document.getElementById('ds-clip-name').textContent = clip.name
  document.getElementById('ds-caption').value = clip.caption || ''
  document.getElementById('ds-lyrics').value = clip.lyrics || ''
  document.getElementById('ds-genre').value = clip.genre || ''
  document.getElementById('ds-bpm').value = clip.bpm || ''
  document.getElementById('ds-key').value = clip.key || ''
  document.getElementById('ds-signature').value = clip.signature || ''
  document.getElementById('ds-trigger').value = clip.trigger || clip.custom_tag || dsData.trigger || ''
  document.getElementById('ds-source-group').value = displaySourceGroup(clip.source_group)
  document.getElementById('ds-instrumental').checked = Boolean(clip.is_instrumental)
  document.getElementById('ds-player').src = '/api/datasets/' + encodeURIComponent(dsName) + '/files/' + encodeURIComponent(clip.name)
  updatePreview()
  renderClips()
  api('/api/datasets/' + encodeURIComponent(dsName) + '/files/' + encodeURIComponent(clip.name) + '/peaks')
    .then((data) => drawWave(data.peaks))
    .catch(() => drawWave([]))
}

async function uploadFiles (fileList) {
  if (!dsName) throw new Error('Create or select a dataset folder first')
  const form = new FormData()
  for (const file of fileList) form.append('files', file)
  const result = await apiUpload('/api/datasets/' + encodeURIComponent(dsName) + '/files', form)
  dsData = result.dataset
  await refreshDatasets()
}

document.getElementById('ds-folders').addEventListener('click', async (ev) => {
  const btn = ev.target.closest('button')
  if (!btn || !btn.dataset.ds) return
  await loadDataset(btn.dataset.ds)
})
document.getElementById('ds-clips').addEventListener('click', (ev) => {
  const row = ev.target.closest('.ds-clip')
  if (!row || !dsData) return
  const name = decodeURIComponent(row.dataset.clip)
  const clip = dsData.clips.find((c) => c.name === name)
  if (clip) selectClip(clip)
})
document.getElementById('ds-new').addEventListener('click', async () => {
  const name = prompt('Dataset folder name', 'my_voice')
  if (!name) return
  try {
    await api('/api/datasets', { method: 'POST', body: JSON.stringify({ name }) })
    await openDataset(name)
  } catch (err) { alert(err.message) }
})
document.getElementById('ds-upload').addEventListener('click', () => {
  if (!dsName) return alert('Create a dataset folder first')
  document.getElementById('ds-file-input').click()
})
document.getElementById('ds-file-input').addEventListener('change', async (ev) => {
  try {
    if (ev.target.files.length) await uploadFiles(ev.target.files)
  } catch (err) { alert(err.message) }
  ev.target.value = ''
})
document.getElementById('ds-import').addEventListener('click', async () => {
  if (!dsName) return alert('Create a dataset folder first')
  const source = prompt('Folder to copy audio from (full path)')
  if (!source) return
  try {
    await api('/api/datasets/' + encodeURIComponent(dsName) + '/import', { method: 'POST', body: JSON.stringify({ source }) })
    await loadDataset(dsName)
  } catch (err) { alert(err.message) }
})
document.getElementById('ds-reveal').addEventListener('click', async () => {
  if (!dsName) return
  try { await api('/api/datasets/' + encodeURIComponent(dsName) + '/reveal', { method: 'POST' }) } catch (err) { alert(err.message) }
})
document.getElementById('ds-apply').addEventListener('click', async () => {
  if (!dsName) return
  const missing = (dsData && dsData.missing_captions) || 0
  const ok = confirm(
    missing
      ? `Fill missing captions on ${missing} clip(s)?\n\nWrites the default Music 3 caption template into song.txt only where caption is empty. Existing captions stay untouched.`
      : 'No clips are missing captions. Run anyway to re-check? Existing captions will still be left alone.'
  )
  if (!ok) return
  const template = (dsData && dsData.default_caption) || ''
  try {
    const res = await api('/api/datasets/' + encodeURIComponent(dsName) + '/captions/apply', {
      method: 'POST',
      body: JSON.stringify({ template, only_missing: true }),
    })
    await loadDataset(dsName)
    alert(`Filled ${res.written || 0} caption(s).`)
  } catch (err) { alert(err.message) }
})
document.getElementById('ds-use-job').addEventListener('click', async () => {
  if (!dsData) return
  if (!current) current = await api('/api/example')
  set(current, 'dataset.folder', dsData.path)
  const word = (document.getElementById('ds-trigger').value || dsData.trigger || '').trim()
  if (word) set(current, 'trigger.word', word)
  if (!current.job.name || current.job.name === 'voice_lora') current.job.name = dsName
  document.getElementById('editor-title').textContent = 'New Job · ' + dsName
  await renderForm(current)
  show('new')
})
document.getElementById('ds-delete-folder').addEventListener('click', async () => {
  if (!dsName) return
  if (!confirm('Delete dataset folder ' + dsName + ' and all clips?')) return
  try {
    await api('/api/datasets/' + encodeURIComponent(dsName), { method: 'DELETE' })
    dsName = null
    dsClip = null
    await refreshDatasets()
  } catch (err) { alert(err.message) }
})
document.getElementById('ds-save').addEventListener('click', async () => {
  if (!dsName || !dsClip) return alert('Select a clip')
  try {
    await api('/api/datasets/' + encodeURIComponent(dsName) + '/files/' + encodeURIComponent(dsClip.name) + '/sidecar', {
      method: 'PUT',
      body: JSON.stringify({
        caption: document.getElementById('ds-caption').value,
        lyrics: document.getElementById('ds-lyrics').value,
        genre: document.getElementById('ds-genre').value,
        bpm: document.getElementById('ds-bpm').value,
        key: document.getElementById('ds-key').value,
        signature: document.getElementById('ds-signature').value,
        custom_tag: document.getElementById('ds-trigger').value,
        source_group: document.getElementById('ds-source-group').value,
        is_instrumental: document.getElementById('ds-instrumental').checked,
      }),
    })
    await loadDataset(dsName)
  } catch (err) { alert(err.message) }
})
document.getElementById('ds-rename').addEventListener('click', async () => {
  if (!dsName || !dsClip) return
  const next = prompt('Rename file', dsClip.name)
  if (!next || next === dsClip.name) return
  try {
    const clip = await api('/api/datasets/' + encodeURIComponent(dsName) + '/files/' + encodeURIComponent(dsClip.name), {
      method: 'PUT',
      body: JSON.stringify({ name: next }),
    })
    dsClip = clip
    await loadDataset(dsName)
  } catch (err) { alert(err.message) }
})
document.getElementById('ds-delete-clip').addEventListener('click', async () => {
  if (!dsName || !dsClip) return
  if (!confirm('Delete ' + dsClip.name + '?')) return
  try {
    await api('/api/datasets/' + encodeURIComponent(dsName) + '/files/' + encodeURIComponent(dsClip.name), { method: 'DELETE' })
    dsClip = null
    document.getElementById('ds-player').removeAttribute('src')
    await loadDataset(dsName)
  } catch (err) { alert(err.message) }
})
document.getElementById('ds-apply-trigger').addEventListener('click', async () => {
  if (!dsName) return
  const word = document.getElementById('ds-trigger').value.trim()
  if (!word) return alert('Enter a trigger word first')
  try {
    await api('/api/datasets/' + encodeURIComponent(dsName) + '/trigger', {
      method: 'POST',
      body: JSON.stringify({ word }),
    })
    await loadDataset(dsName)
  } catch (err) { alert(err.message) }
})
document.getElementById('ds-caption').addEventListener('input', updatePreview)
document.getElementById('ds-trigger').addEventListener('input', updatePreview)
document.getElementById('ds-genre').addEventListener('input', updatePreview)
document.getElementById('ds-bpm').addEventListener('input', updatePreview)
document.getElementById('ds-key').addEventListener('input', updatePreview)
document.getElementById('ds-instrumental').addEventListener('change', updatePreview)

let benchTimer = null
let lastBenchRecommended = null

function renderBench (snap) {
  const statusEl = document.getElementById('bench-status')
  const summaryEl = document.getElementById('bench-summary')
  const bar = document.getElementById('bench-bar')
  const applyBtn = document.getElementById('bench-apply')
  const tbody = document.querySelector('#bench-table tbody')
  const logEl = document.getElementById('bench-log')
  if (!statusEl) return

  const pct = Math.max(0, Math.min(100, Number(snap.progress) || 0))
  const budget = snap.budget_gb != null ? ` · budget ${Number(snap.budget_gb).toFixed(2)} GiB` : ''
  statusEl.textContent = `${snap.status || 'idle'}: ${snap.message || 'Idle'}${budget}`
  bar.style.width = pct + '%'
  summaryEl.textContent = (snap.recommended && snap.recommended.summary) || snap.detail || ''

  const trials = snap.trials || []
  tbody.innerHTML = trials.map((t) => {
    const peak = t.peak_gb != null ? Number(t.peak_gb).toFixed(2) + ' GiB' : '—'
    const time = t.elapsed_seconds != null
      ? fmtElapsed(t.elapsed_seconds)
      : (t.seconds_per_audio_sec != null ? `~${t.seconds_per_audio_sec}s/s` : '—')
    const result = t.ok ? 'OK' : (t.error || 'over budget')
    return `<tr>
      <td>${escapeHtml(t.label || t.kind || '—')}</td>
      <td>${escapeHtml(peak)}</td>
      <td>${escapeHtml(String(time))}</td>
      <td>${escapeHtml(result)}</td>
    </tr>`
  }).join('')

  logEl.textContent = (snap.log || []).join('\n')
  lastBenchRecommended = snap.recommended || null
  applyBtn.disabled = !(snap.status === 'done' && lastBenchRecommended && lastBenchRecommended.settings)
}

async function tickBench () {
  if (!editingName) return
  const snap = await api('/api/jobs/' + encodeURIComponent(editingName) + '/vram-bench')
  renderBench(snap)
  if (snap.status === 'running' || snap.status === 'stopping') {
    if (!benchTimer) benchTimer = setInterval(() => tickBench().catch(() => {}), 1000)
  } else if (benchTimer) {
    clearInterval(benchTimer)
    benchTimer = null
  }
}

document.getElementById('bench-run').addEventListener('click', async () => {
  if (!editingName) return alert('Save the job first, then run the benchmark.')
  try {
    await saveJob()
    const maxGb = document.getElementById('bench-max-gb').value
    const payload = {
      max_vram_fraction: Number(document.getElementById('bench-max-frac').value) || 0.75,
      max_vram_gb: maxGb === '' ? null : Number(maxGb),
      probe_text: document.getElementById('bench-probe-text').checked,
      probe_audio_seconds: 6,
    }
    const snap = await api('/api/jobs/' + encodeURIComponent(editingName) + '/vram-bench/start', {
      method: 'POST',
      body: JSON.stringify(payload),
    })
    renderBench(snap)
    if (benchTimer) clearInterval(benchTimer)
    benchTimer = setInterval(() => tickBench().catch(() => {}), 1000)
  } catch (err) {
    alert(err.message)
  }
})

document.getElementById('bench-stop').addEventListener('click', async () => {
  if (!editingName) return
  try {
    const snap = await api('/api/jobs/' + encodeURIComponent(editingName) + '/vram-bench/stop', { method: 'POST' })
    renderBench(snap)
  } catch (err) {
    alert(err.message)
  }
})

document.getElementById('bench-apply').addEventListener('click', async () => {
  if (!editingName) return
  try {
    const res = await api('/api/jobs/' + encodeURIComponent(editingName) + '/vram-bench/apply', { method: 'POST' })
    current = res.job.config
    await renderForm(current)
    const applied = res.applied || {}
    const lines = Object.entries(applied).map(([k, v]) => `${k} = ${v}`).join('\n')
    alert((res.summary || 'Applied recommended settings') + (lines ? '\n\n' + lines : ''))
    document.getElementById('bench-apply').disabled = true
  } catch (err) {
    alert(err.message)
  }
})

const drop = document.getElementById('ds-drop')
;['dragenter', 'dragover'].forEach((evName) => {
  drop.addEventListener(evName, (ev) => { ev.preventDefault(); drop.classList.add('over') })
})
;['dragleave', 'drop'].forEach((evName) => {
  drop.addEventListener(evName, (ev) => { ev.preventDefault(); drop.classList.remove('over') })
})
drop.addEventListener('drop', async (ev) => {
  const files = [...ev.dataTransfer.files]
  if (!files.length) return
  try { await uploadFiles(files) } catch (err) { alert(err.message) }
})

async function boot () {
  docs = await api('/api/docs')
  current = await api('/api/example')
  initRunFolds()
  await renderForm(current)
  await refreshJobs()
  pollTimer = setInterval(async () => {
    if (pollInFlight) return
    pollInFlight = true
    try {
      if (!document.getElementById('view-run').classList.contains('hidden')) await tickRun()
      else if (!document.getElementById('view-jobs').classList.contains('hidden')) await refreshJobs()
    } catch (err) {}
    pollInFlight = false
  }, 400)
}

boot().catch((err) => {
  document.getElementById('jobs-list').innerHTML = '<p class="muted">API error: ' + err.message + '</p>'
})
