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
  knobs: {}, running: null, spread: null,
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

/** THE RUN. One request per step, each a real call over the data so far.
 *
 *  The chunk is five points, which is what Vela's animation settles inside:
 *  one point every tenth of a second leaves the line permanently
 *  mid-transition and the chart reads as empty. */
async function play() {
  if (!state.tool) return;
  stop();
  const token = {};
  state.running = token;
  const total = state.series.length;
  for (let n = Math.min(10, total); n <= total; n += 5) {
    if (state.running !== token) return;               // a knob moved; this answer is void
    try {
      const answer = await ask('/api/run', {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify({
          tool: state.tool.name, knobs: state.knobs,
          series: state.series.slice(0, n), labels: state.labels.slice(0, n),
        }),
      });
      state.spread = answer.spread;
      drawKnobs();
      say('said-run', `step ${n} of ${total} · ${Object.entries(answer.arguments)
        .map(([k, v]) => `${k}=${typeof v === 'number' ? v.toPrecision(3) : v}`)
        .join(' · ')}`);
    } catch (err) {
      say('said-run', String(err.message || err), true);
      return;
    }
    await new Promise((done) => setTimeout(done, 420));
  }
  if (state.running === token) say('said-run', `finished · ${total} observations`);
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
          say('said-run', 'a knob moved — the run restarts from the first observation');
          play();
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
  state.from = answer.from;
  state.provenance = Boolean(answer.provenance);
  state.spread = null;
  const where = Object.entries(answer.from || {}).map(([k, v]) => `${k}=${v}`).join(' · ');
  say('said-data', `${answer.values.length} numbers · ${where}`
    + (state.provenance ? '' : ' · no provenance: nothing states where these came from'));
  drawKnobs();
  play();
}

async function start() {
  const tools = await ask('/api/tools');
  state.tools = tools.tools;
  const picker = document.getElementById('tool');
  picker.replaceChildren(...state.tools.map((t) => el('option', { value: t.name }, t.name)));
  // `?tool=` is how another page sends a reader straight to one algorithm --
  // Vista links to the simulator FOR a tool, not to the simulator in general.
  const asked = new URLSearchParams(location.search).get('tool');
  if (asked && state.tools.some((t) => t.name === asked)) picker.value = asked;
  const pick = () => {
    state.tool = state.tools.find((t) => t.name === picker.value) || state.tools[0];
    state.knobs = Object.fromEntries((state.tool.knobs || []).map((k) => [k.name, k.value]));
    document.getElementById('doc').textContent = state.tool.description
      || 'its server stated no description';
    document.getElementById('beneath-h').textContent = (state.tool.draws || [])
      .slice(1).join(', ') || 'underneath';
    drawKnobs();
    if (state.series.length) play();
  };
  picker.addEventListener('change', pick);
  pick();

  const charts = await ask('/api/charts');
  for (const [name, path] of Object.entries(charts.embeds || {})) {
    const frame = document.getElementById(name === 'answer' ? 'chart' : 'beneath');
    if (frame) frame.src = path;
  }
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

  document.getElementById('load-stored').addEventListener('click', async () => {
    try {
      loaded(await ask(`/api/series?table=${encodeURIComponent(document.getElementById('table').value)}`
        + `&subject=${encodeURIComponent(document.getElementById('subject').value)}`));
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
  document.getElementById('play').addEventListener('click', play);
  document.getElementById('stop').addEventListener('click', () => {
    stop(); say('said-run', 'stopped');
  });
}

start();
