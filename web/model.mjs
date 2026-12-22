// Text cleaning and prediction for the SentiUrdu model, in plain JavaScript.
// Mirrors the Python pipeline in "Machine Learning.ipynb" step by step; the
// lookup tables come from model.json (made by scripts/export_web_model.py).
// Checked against Python with scripts/check_web_model.mjs.

const hex = (cp) => `\\u{${cp.toString(16)}}`;
const charClass = (ranges, negate = false) =>
  `[${negate ? '^' : ''}${ranges.map(([a, b]) => (a === b ? hex(a) : `${hex(a)}-${hex(b)}`)).join('')}]`;
const escapeForClass = (chars) => [...chars].map((c) => hex(c.codePointAt(0))).join('');

// NLTK's word_tokenize splits these English contractions (the only rule that
// still applies once punctuation has been removed).
const CONTRACTIONS = [
  [/(?<![\p{L}\p{N}_])(can)(not)(?![\p{L}\p{N}_])/giu, '$1 $2'],
  [/(?<![\p{L}\p{N}_])(gim)(me)(?![\p{L}\p{N}_])/giu, '$1 $2'],
  [/(?<![\p{L}\p{N}_])(gon)(na)(?![\p{L}\p{N}_])/giu, '$1 $2'],
  [/(?<![\p{L}\p{N}_])(got)(ta)(?![\p{L}\p{N}_])/giu, '$1 $2'],
  [/(?<![\p{L}\p{N}_])(lem)(me)(?![\p{L}\p{N}_])/giu, '$1 $2'],
  [/(?<![\p{L}\p{N}_])(wan)(na)(?=\s)/giu, '$1 $2'],
];

export function createModel(data) {
  const t = data.text;
  const word = charClass(t.word_ranges);
  const space = charClass(t.space_ranges);
  const notSpace = charClass(t.space_ranges, true);
  const urdu = `[${escapeForClass(t.urdu_all_characters)}]`;

  const re = {
    url: new RegExp(`https?://${notSpace}+|www\\.${notSpace}+`, 'gu'),
    diacritics: new RegExp(`[${escapeForClass(t.urdu_diacritics)}]`, 'gu'),
    marks: new RegExp(t.marks_pattern, 'gu'),
    digits: new RegExp(`${charClass(t.digit_ranges)}+`, 'gu'),
    nonWord: new RegExp(`(?!${word})(?!${space})[\\s\\S]|_`, 'gu'),
    urduThenLatin: new RegExp(`(?<=${urdu})(?=[a-zA-Z\\u017f\\u212a])`, 'gu'),
    latinThenUrdu: new RegExp(`(?<=[a-zA-Z\\u017f\\u212a])(?=${urdu})`, 'gu'),
    split: new RegExp(`${space}+`, 'u'),
  };
  const lowerMap = new Map(Object.entries(t.lower_map));
  const charMap = new Map(Object.entries(t.urdu_char_map));
  const stopWords = new Set(t.stop_words);
  const vocab = new Map(data.vocabulary.map((term, i) => [term, i]));

  const lower = (s) => Array.from(s, (c) => lowerMap.get(c) ?? c).join('');

  // urduhack.normalization.normalize, limited to the steps that change tokens
  function urduhackNormalize(s) {
    s = s.replace(re.diacritics, '');
    s = Array.from(s, (c) => charMap.get(c) ?? c).join('');
    for (const [from, to] of Object.entries(t.urdu_combine_map)) s = s.split(from).join(to);
    return s.replace(re.urduThenLatin, ' ').replace(re.latinThenUrdu, ' ');
  }

  function clean(text) {
    let s = lower(String(text));
    s = s.replace(re.url, ' ');
    s = urduhackNormalize(s.normalize('NFC')).replace(re.marks, '');
    s = s.replace(re.digits, ' ').replace(re.nonWord, ' ');
    for (const [pattern, replacement] of CONTRACTIONS) s = s.replace(pattern, replacement);
    return s
      .split(re.split)
      .filter((w) => w && !stopWords.has(w) && [...w].length >= 2)
      .join(' ');
  }

  // TF-IDF (unigrams + bigrams, L2-normalised) followed by the linear SVM
  function predict(text) {
    const cleaned = clean(text);
    const tokens = cleaned ? cleaned.split(' ') : [];
    const terms = [...tokens, ...tokens.slice(1).map((w, i) => `${tokens[i]} ${w}`)];
    const counts = new Map();
    for (const term of terms) {
      const idx = vocab.get(term);
      if (idx !== undefined) counts.set(idx, (counts.get(idx) || 0) + 1);
    }
    let norm = 0;
    const features = [];
    for (const [idx, count] of counts) {
      const value = count * data.idf[idx];
      features.push([idx, value]);
      norm += value * value;
    }
    norm = Math.sqrt(norm) || 1;
    const scores = data.intercept.slice();
    for (const [idx, value] of features) {
      for (let c = 0; c < scores.length; c++) scores[c] += data.coef[c][idx] * (value / norm);
    }
    let best = 0;
    scores.forEach((s, c) => { if (s > scores[best]) best = c; });

    // How much each known word or phrase moved the score of the winning emotion
    const contributions = features
      .map(([idx, value]) => ({ term: data.vocabulary[idx], weight: data.coef[best][idx] * (value / norm) }))
      .sort((a, b) => Math.abs(b.weight) - Math.abs(a.weight));

    return {
      label: data.classes[best],
      labelIndex: best,
      scores,
      cleaned,
      tokenCount: tokens.length,
      knownTerms: features.length,
      contributions,
    };
  }

  return { clean, predict, classes: data.classes, urduNames: data.urdu_names, metrics: data.metrics };
}
