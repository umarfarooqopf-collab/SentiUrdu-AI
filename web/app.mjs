import { createModel } from './model.mjs';

const EMOTIONS_EN = { joy: 'Joy', sad: 'Sadness', disgust: 'Disgust', angry: 'Anger', fear: 'Fear', surprise: 'Surprise' };

const $ = (id) => document.getElementById(id);
const input = $('text');
const status = $('status');
const answer = $('answer');
const clearButton = $('clear');

const percent = (x) => `${(x * 100).toFixed(1)}%`;
const number = (x) => x.toLocaleString('en-US');

function reliabilityText(label, f1) {
  const name = EMOTIONS_EN[label].toLowerCase();
  if (f1 >= 0.8) return `On the test tweets this model scored ${f1.toFixed(2)} F1 for ${name}, so guesses of ${name} are usually right.`;
  if (f1 >= 0.3) return `On the test tweets this model scored ${f1.toFixed(2)} F1 for ${name}, so guesses of ${name} are right some of the time.`;
  return `On the test tweets this model scored only ${f1.toFixed(2)} F1 for ${name}. Treat this guess with caution.`;
}

function fillReliability(model) {
  const m = model.metrics;
  document.querySelectorAll('[data-metric]').forEach((el) => {
    const value = m[el.dataset.metric];
    el.textContent = el.hasAttribute('data-percent') ? percent(value) : number(value);
  });
  const rows = model.classes
    .map((c, i) => ({ c, ur: model.urduNames[i], f1: m.f1_per_class[c], n: m.test_support[c] }))
    .sort((a, b) => b.f1 - a.f1);
  $('f1-rows').innerHTML = rows
    .map((r) => `<tr><th scope="row">${EMOTIONS_EN[r.c]} <span lang="ur">${r.ur}</span></th>
      <td>${number(r.n)}</td>
      <td><span class="f1-bar" style="--w:${r.f1}"></span>${r.f1.toFixed(2)}</td></tr>`)
    .join('');
}

function render(model, text) {
  const hasText = text.trim().length > 0;
  clearButton.hidden = !hasText;
  if (!hasText) {
    answer.hidden = true;
    status.hidden = false;
    status.textContent = 'Type something above, or pick an example, to see which emotion the model finds.';
    return;
  }
  const r = model.predict(text);
  status.hidden = true;
  answer.hidden = false;

  const ur = model.urduNames[r.labelIndex];
  const en = EMOTIONS_EN[r.label];
  const verdict = $('emotion-ur');
  if (verdict.textContent !== ur) {
    verdict.textContent = ur;
    verdict.classList.remove('changed');
    void verdict.offsetWidth; // restart the short fade so the change is visible
    verdict.classList.add('changed');
  }
  $('emotion-en').textContent = en;
  $('reliability-note').textContent = reliabilityText(r.label, model.metrics.f1_per_class[r.label]);

  const fallback = $('fallback-note');
  fallback.hidden = r.knownTerms > 0;
  fallback.textContent = 'None of these words appear in the model’s vocabulary, so this is its default answer, not a reading of your text. Try a longer sentence.';

  const min = Math.min(...r.scores);
  const max = Math.max(...r.scores);
  const order = r.scores.map((s, i) => i).sort((a, b) => r.scores[b] - r.scores[a]);
  $('scores').innerHTML = order
    .map((i) => {
      const width = max > min ? 0.04 + 0.96 * ((r.scores[i] - min) / (max - min)) : 1;
      return `<li class="${i === r.labelIndex ? 'top' : ''}">
        <span class="score-name">${EMOTIONS_EN[model.classes[i]]} <span lang="ur">${model.urduNames[i]}</span></span>
        <span class="score-track"><span class="score-bar" style="--w:${width.toFixed(3)}"></span></span>
        <span class="score-value">${r.scores[i].toFixed(2)}</span></li>`;
    })
    .join('');

  $('words-emotion').textContent = en.toLowerCase();
  const words = r.contributions.slice(0, 8);
  $('words').innerHTML = words.length
    ? words
        .map((w) => `<li class="${w.weight >= 0 ? 'for' : 'against'}" lang="ur" dir="rtl"
          title="${w.weight >= 0 ? '+' : ''}${w.weight.toFixed(2)}">${w.term}</li>`)
        .join('')
    : '<li class="none">No known words</li>';
}

async function start() {
  try {
    const response = await fetch('model.json');
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    const model = createModel(await response.json());
    fillReliability(model);

    let timer;
    input.disabled = false;
    input.addEventListener('input', () => {
      clearTimeout(timer);
      timer = setTimeout(() => render(model, input.value), 120);
    });
    document.querySelectorAll('.example').forEach((button) =>
      button.addEventListener('click', () => {
        input.value = button.textContent;
        render(model, input.value);
        input.focus();
      }),
    );
    clearButton.addEventListener('click', () => {
      input.value = '';
      render(model, '');
      input.focus();
    });
    const shared = new URLSearchParams(window.location.search).get('text');
    if (shared) input.value = shared; // links like ?text=… open with that text filled in
    render(model, input.value);
  } catch (error) {
    status.textContent = `The model could not be loaded (${error.message}). Reload the page to try again.`;
    status.classList.add('note-warn');
  }
}

start();
