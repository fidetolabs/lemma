/** The simulator's page.
 *
 *  Three rules, and they are the same three the rest of the toolchain keeps:
 *
 *  1. **it computes nothing.** Every number on screen came back from a real
 *     call of the shipped function; the page assembles no answer of its own;
 *  2. **it draws nothing.** Vela draws, framed in this page, so the picture is
 *     identical to the one in Vela or in Vista;
 *  3. **a knob cancels the run.** A new process variance is a different answer
 *     from the first observation onward, so finishing the old run would draw a
 *     line that no setting ever produced.
 */
const el = (tag, attrs = {}, ...kids) => {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v === null || v === undefined) continue;
    if (k.startsWith('on') && typeof v === 'function') node.addEventListener(k.slice(2), v);
    else node.setAttribute(k, v);
  }
  node.append(...kids.filter((k) => k !== null && k !== undefined));
  return node;
};

const state = {
  tools: [], tool: null, series: [], labels: [], from: null, provenance: false,
  knobs: {}, running: null, spread: null, turning: null, dates: '',
};

const say = (id, text, bad = false) => {
  const node = document.getElementById(id);
  node.textContent = text;
  node.classList.toggle('bad', bad);
};

async function ask(path, options) {
  const answer = await fetch(path, options);
  const body = await answer.json().catch(() => ({ error: `${answer.status}` }));
  if (!answer.ok) throw new Error(body.error || `${answer.status}`);
  return body;
}

/** ONE ANSWER, which is what turning a knob asks for.
 *
 *  **This is the default, and the step-by-step walk is not.** A chart that
 *  redraws itself a hundred times while you hold a slider is unreadable, and
 *  it answers a question nobody asked: the question a knob asks is *what does
 *  the whole line look like at this setting*, and that is one call and one
 *  transition. The walk still exists, deliberately, under `watch it learn`,
 *  because how a filter CONVERGES is a different question worth seeing once.
 */
async function settle() {
  if (!state.tool || state.series.length < 2) return;
  stop();
  const token = {};
  state.running = token;
  try {
    const answer = await shot(state.series.length);
    if (state.running !== token) return;
    say('said-run', `${state.series.length} observations · ${stated(answer)}`);
  } catch (err) {
    say('said-run', String(err.message || err), true);
  }
}

/** One real call over the data through step `n`, drawn across the whole
 *  series so the frame of reference never moves. */
async function shot(n) {
  const answer = await ask('/api/run', {
    method: 'POST',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify({
      tool: state.tool.name, knobs: state.knobs, upto: n,
      series: state.series, labels: state.labels,
    }),
  });
  state.spread = answer.spread;
  drawKnobs();
  showResult(answer);
  // **The frames follow the answer.** A tool's chart is made the first time it
  // is drawn, because its kind follows the shape of what the algorithm
  // returned; the page re-points rather than assuming one chart fits all.
  for (const [slot, url] of Object.entries(answer.embeds || {})) {
    const frame = document.getElementById(slot === 'main' ? 'chart' : 'beneath');
    if (frame && frame.getAttribute('src') !== url) frame.setAttribute('src', url);
  }
  const under = document.getElementById('beneath-wrap');
  const has = Boolean((answer.embeds || {}).beneath);
  if (under) under.classList.toggle('hidden', !has);
  if (has) document.getElementById('beneath-h').textContent = answer.beneath_says || 'underneath';
  return answer;
}

/** THE NUMBERS, which is what the tool actually returned.
 *
 *  A chart is a shape: nobody can read a value off it, quote it, or check it
 *  against a filing. The scalars the algorithm stated are shown as they came
 *  back -- not rounded, not renamed -- with the long arrays left to the chart,
 *  since a column of five hundred numbers is not a result anybody reads.
 */
function showResult(answer) {
  const said = answer.answer || {};
  const scalars = Object.entries(said)
    .filter(([, v]) => v === null || typeof v !== 'object');
  const arrays = [
    ...Object.entries(said).filter(([, v]) => Array.isArray(v))
      .map(([k, v]) => [k, `[${v.map((n) => (typeof n === 'number' ? n.toPrecision(5) : n))
        .join(', ')}]`]),
    ...Object.entries(answer.sizes || {}).map(([k, n]) => [k, `${n} values — drawn below`]),
  ];
  const given = Object.entries(answer.arguments || {});

  document.getElementById('result').replaceChildren(
    el('table', { class: 'result' },
      el('tbody', {},
        ...[...scalars, ...arrays].map(([k, v]) => el('tr', {},
          el('td', { class: 'rk' }, k),
          el('td', { class: 'rv' }, typeof v === 'number' ? String(v) : String(v)))))),
    el('div', { class: 'given' },
      el('b', {}, 'called with '),
      given.map(([k, v]) => `${k}=${v}`).join(' · ')));
}

const stated = (answer) => Object.entries(answer.arguments)
  .map(([k, v]) => `${k}=${typeof v === 'number' ? v.toPrecision(3) : v}`).join(' · ');

/** THE WALK. The filter learning, one chunk at a time, asked for explicitly.
 *
 *  The chunk is a twentieth of the series and never fewer than five points, so
 *  a long series takes the same twenty-odd seconds as a short one instead of
 *  crawling. Each frame is still a real call over the data through that step.
 */
async function play() {
  if (!state.tool || state.series.length < 2) return;
  stop();
  const token = {};
  state.running = token;
  const total = state.series.length;
  const step = Math.max(5, Math.round(total / 20));
  for (let n = Math.min(step, total); n <= total; n += step) {
    if (state.running !== token) return;               // a knob moved; this answer is void
    try {
      const answer = await shot(Math.min(n, total));
      say('said-run', `step ${Math.min(n, total)} of ${total} · ${stated(answer)}`);
    } catch (err) {
      say('said-run', String(err.message || err), true);
      return;
    }
    await new Promise((done) => setTimeout(done, 500));
  }
  if (state.running === token) {
    await shot(total);
    say('said-run', `finished · ${total} observations`);
  }
}

function stop() {
  state.running = null;
}

/** The knobs, built from what the tool itself stated. A `spread` knob is a
 *  multiple of the series' own variance, and the page shows BOTH the multiple
 *  the reader turned and the number the algorithm was handed -- a slider whose
 *  real value is hidden is a slider nobody can report. */
function drawKnobs() {
  const box = document.getElementById('knobs');
  if (!state.tool || !state.tool.knobs.length) {
    box.replaceChildren(el('p', { class: 'said' },
      'this algorithm takes no knob worth turning — it answers in one shot'));
    return;
  }
  box.replaceChildren(...state.tool.knobs.map((knob) => {
    const turned = state.knobs[knob.name] ?? knob.value;
    const real = knob.scale === 'spread' && state.spread !== null
      ? (turned * state.spread) : turned;
    return el('div', { class: 'knob' },
      el('div', { class: 'knob-h' },
        el('span', {}, knob.name),
        el('b', {}, knob.scale === 'spread' ? `${turned} × spread` : String(turned))),
      el('input', {
        type: 'range', min: knob.low, max: knob.high,
        step: (knob.high - knob.low) / 200, value: turned,
        oninput: (ev) => {
          state.knobs[knob.name] = Number(ev.target.value);
          stop();                                      // rule 3
          drawKnobs();
          say('said-run', 'turning…');
          // **Debounced, because a drag is one intention, not forty.** A
          // request per pixel both floods the server and shows the reader
          // forty answers they never asked to see; the answer they want is
          // the one at the setting they stopped on.
          clearTimeout(state.turning);
          state.turning = setTimeout(settle, 180);
        },
      }),
      el('div', { class: 'why' }, knob.says),
      state.spread === null ? null
        : el('div', { class: 'real' }, `handed to the algorithm: ${real.toPrecision(4)}`));
  }));
}

function loaded(answer) {
  state.series = answer.values;
  state.labels = answer.labels || [];
  state.dates = (answer.labels || []).length
    ? `${answer.labels[0]} → ${answer.labels[answer.labels.length - 1]}` : '';
  state.from = answer.from;
  state.provenance = Boolean(answer.provenance);
  state.spread = null;
  // Say it back in the words the reader chose it by. `table=metrics.pe ·
  // subject=0000320193` is the machine's receipt, and it was the machine's
  // handles that made this page hard to use in the first place.
  const picked = document.getElementById('table').selectedOptions[0];
  const who = document.getElementById('subject').selectedOptions[0];
  const where = (answer.from || {}).table && picked && who
    ? `${who.textContent} · ${picked.textContent}`
      + (picked.dataset.unit ? ` (${picked.dataset.unit})` : '')
    : Object.entries(answer.from || {}).map(([k, v]) => `${k}=${v}`).join(' · ');
  say('said-data', `${answer.values.length} numbers · ${where}`
    + (state.provenance ? '' : ' · no provenance: nothing states where these came from'));
  drawKnobs();
  fits();
  settle();
}

/** Whether this algorithm will take what is loaded -- answered BEFORE anything
 *  is pressed, in the algorithm's own numbers.
 *
 *  Every limit here was read off the constant the maths itself checks against.
 *  A page that invented its own "at least 30 points" would be handing out
 *  advice no tool ever agreed to.
 */
function fits() {
  // **A step nobody can take yet is dimmed, not hidden.** Hiding it would make
  // the page change shape under a reader; dimming says "this comes next".
  const ready = state.series.length >= 2;
  for (const id of ['step-tool', 'step-knobs', 'step-run']) {
    document.getElementById(id).classList.toggle('waiting', !ready);
  }
  const node = document.getElementById('said-fit');
  node.classList.remove('bad', 'warn');
  if (!state.tool || !state.series.length) { node.textContent = ''; return; }
  const need = state.tool.needs || {};
  const n = state.series.length;
  if (n < need.least) {
    node.classList.add('bad');
    node.textContent = `${n} points — ${state.tool.name} needs at least ${need.least}`;
    return;
  }
  if (n > need.most) {
    node.classList.add('warn');
    node.textContent = `${n} points — ${state.tool.name} takes ${need.most}, `
      + `so the most recent ${need.most} are used`;
    return;
  }
  if (state.dates) node.textContent = '';
  node.textContent = need.halves
    ? `${n} points, ${state.dates} — split in half: the first ${Math.floor(n / 2)} against the rest`
    : `${n} points, ${state.dates} — within what ${state.tool.name} takes `
      + `(${need.least}–${need.most})`;
}

async function start() {
  const tools = await ask('/api/tools');
  state.tools = tools.tools;
  const picker = document.getElementById('tool');
  picker.replaceChildren(...state.tools.map((t) => el('option', { value: t.name }, t.name)));
  // Listed, not hidden, and each with the reason it cannot be drawn here.
  document.getElementById('refused').replaceChildren(...(tools.not_simulated || [])
    .map((t) => el('div', { class: 'refused' },
      el('b', {}, t.name), ' — ', t.why)));
  // `?tool=` is how another page sends a reader straight to one algorithm --
  // Vista links to the simulator FOR a tool, not to the simulator in general.
  const asked = new URLSearchParams(location.search).get('tool');
  if (asked && state.tools.some((t) => t.name === asked)) picker.value = asked;
  const pick = () => {
    state.tool = state.tools.find((t) => t.name === picker.value) || state.tools[0];
    state.knobs = Object.fromEntries((state.tool.knobs || []).map((k) => [k.name, k.value]));
    document.getElementById('doc').textContent = state.tool.description
      || 'its server stated no description';
    drawKnobs();
    fits();
    if (state.series.length) settle();
  };
  picker.addEventListener('change', pick);
  pick();
  fits();

  const charts = await ask('/api/charts');
  if (!charts.drawing) {
    say('said-run', 'vela is not installed here, so nothing is being drawn', true);
  }

  for (const door of document.querySelectorAll('.door')) {
    door.addEventListener('click', (ev) => {
      ev.preventDefault();
      for (const other of document.querySelectorAll('.door')) {
        other.classList.toggle('on', other === door);
      }
      for (const body of document.querySelectorAll('.door-b')) {
        body.classList.toggle('hidden', body.dataset.door !== door.dataset.door);
      }
    });
  }

  // **Two lists, not two text boxes.** A CIK identifies a filer to the SEC and
  // to nobody else, and a table name is the machine's handle for a metric;
  // asking a reader to type either is handing them the machine's job. Qanat
  // knows the company's own name and what each metric means, so it is asked.
  const catalogue = await ask('/api/catalogue');
  const metrics = document.getElementById('table');
  const whose = document.getElementById('subject');
  metrics.replaceChildren(...catalogue.metrics.map((m) =>
    el('option', { value: m.table, 'data-says': m.says || '', 'data-unit': m.unit || '' },
      m.id)));
  whose.replaceChildren(...catalogue.companies.map((c) =>
    // The ticker is what a reader recognises; the company's own name settles
    // which one it is; the CIK rides along as the value nobody has to read.
    el('option', { value: c.cik }, c.ticker ? `${c.ticker} — ${c.name}` : c.name)));
  const describe = () => {
    const picked = metrics.selectedOptions[0];
    const unit = picked && picked.dataset.unit;
    document.getElementById('metric-says').textContent = picked
      ? [picked.dataset.says, unit && `measured in ${unit}`].filter(Boolean).join(' · ')
      : '';
  };
  metrics.addEventListener('change', describe);
  describe();
  if (catalogue.why) say('said-data', catalogue.why, true);

  document.getElementById('load-stored').addEventListener('click', async () => {
    try {
      loaded(await ask(`/api/series?table=${encodeURIComponent(metrics.value)}`
        + `&subject=${encodeURIComponent(whose.value)}`));
    } catch (err) { say('said-data', String(err.message || err), true); }
  });
  document.getElementById('load-pasted').addEventListener('click', () => {
    const values = (document.getElementById('pasted').value.match(/-?\d+(\.\d+)?/g) || [])
      .map(Number);
    if (values.length < 2) { say('said-data', 'at least two numbers, please', true); return; }
    loaded({ values, labels: values.map((_, i) => String(i)),
             from: { pasted: `${values.length} numbers` }, provenance: false });
  });
  document.getElementById('load-fetched').addEventListener('click', async () => {
    try {
      loaded(await ask(`/api/fetch?url=${encodeURIComponent(document.getElementById('url').value)}`));
    } catch (err) { say('said-data', String(err.message || err), true); }
  });
  document.getElementById('answer').addEventListener('click', settle);
  document.getElementById('play').addEventListener('click', play);
  document.getElementById('stop').addEventListener('click', () => {
    stop(); say('said-run', 'stopped');
  });
}

start();
