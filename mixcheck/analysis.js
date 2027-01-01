// Mix comparison in the browser.
//
// This is a port of src/compare.py from the reference-based-mix-feedback
// repository. It exists so that the method can be tried without installing
// anything, and so that no audio has to be uploaded: a commercial reference
// and an unreleased mix both stay on the machine they were opened from.
//
// Three things have to match the Python version or the numbers would drift:
// the loudness measure (ITU-R BS.1770), the spectrum (Welch average of a
// Hann-windowed STFT), and the band edges.

export const FMAX = 16000;
export const TARGET_LUFS = -23.0;
export const THRESHOLD_DB = 1.5;

// Band edges follow the vocabulary mixing engineers use, not equal divisions
// of the spectrum. A suggestion is only useful if it names a region the person
// already has a word for.
export const BANDS = [
  { name: 'sub',        lo: 20,   hi: 60,    character: 'rumble and room noise' },
  { name: 'low',        lo: 60,   hi: 120,   character: 'weight and body' },
  { name: 'low-mid',    lo: 120,  hi: 250,   character: 'boxiness' },
  { name: 'mud',        lo: 250,  hi: 500,   character: 'muddiness — the most common complaint in an untreated mix' },
  { name: 'mid',        lo: 500,  hi: 1000,  character: 'the honky, nasal region' },
  { name: 'upper-mid',  lo: 1000, hi: 2000,  character: 'attack and intelligibility, and listener fatigue if overdone' },
  { name: 'presence',   lo: 2000, hi: 4000,  character: 'clarity and definition' },
  { name: 'brilliance', lo: 4000, hi: 8000,  character: 'detail and sibilance' },
  { name: 'air',        lo: 8000, hi: FMAX,  character: 'openness' },
];

// ---------------------------------------------------------------- decoding

/** Decode a file and resample to 48 kHz mono.
 *
 * 48 kHz because the BS.1770 filter coefficients below are specified at that
 * rate; resampling here is cheaper and less error-prone than redesigning the
 * filters per file. Mono because spectral balance is the question; stereo
 * width is a separate feature and is not measured yet.
 */
export async function decodeToMono48k(file) {
  const bytes = await file.arrayBuffer();
  const tmp = new AudioContext();
  let buf;
  try {
    buf = await tmp.decodeAudioData(bytes);
  } finally {
    tmp.close();
  }

  const frames = Math.ceil(buf.duration * 48000);
  const off = new OfflineAudioContext(1, frames, 48000);
  const src = off.createBufferSource();
  src.buffer = buf;

  // Downmix before resampling so the sum, not one channel, is what survives.
  if (buf.numberOfChannels > 1) {
    const merger = off.createGain();
    merger.gain.value = 1 / buf.numberOfChannels;
    src.connect(merger);
    merger.connect(off.destination);
  } else {
    src.connect(off.destination);
  }
  src.start();

  const rendered = await off.startRendering();
  return {
    samples: rendered.getChannelData(0),
    sampleRate: 48000,
    duration: buf.duration,
    channels: buf.numberOfChannels,
    originalRate: buf.sampleRate,
  };
}

// ------------------------------------------------------- loudness (BS.1770)

function biquad(x, b, a) {
  const y = new Float32Array(x.length);
  let x1 = 0, x2 = 0, y1 = 0, y2 = 0;
  for (let i = 0; i < x.length; i++) {
    const xi = x[i];
    const yi = b[0] * xi + b[1] * x1 + b[2] * x2 - a[1] * y1 - a[2] * y2;
    x2 = x1; x1 = xi; y2 = y1; y1 = yi;
    y[i] = yi;
  }
  return y;
}

/** Integrated loudness, ITU-R BS.1770-4, in LUFS.
 *
 * Two filters (a head-related high shelf, then a high-pass), 400 ms blocks at
 * 75% overlap, then two gates: an absolute one at -70 LUFS and a relative one
 * 10 LU below the ungated mean. The gating is the part that matters for music:
 * without it a quiet intro would drag the measurement down and the comparison
 * would be level-matched to silence.
 */
export function integratedLoudness(samples) {
  // Coefficients at 48 kHz, from BS.1770-4 Tables 1 and 2.
  const stage1 = biquad(samples,
    [1.53512485958697, -2.69169618940638, 1.19839281085285],
    [1.0, -1.69065929318241, 0.73248077421585]);
  const k = biquad(stage1,
    [1.0, -2.0, 1.0],
    [1.0, -1.99004745483398, 0.99007225036621]);

  const block = Math.round(0.4 * 48000);
  const hop = Math.round(block / 4);
  if (k.length < block) return NaN;

  const powers = [];
  for (let start = 0; start + block <= k.length; start += hop) {
    let acc = 0;
    for (let i = start; i < start + block; i++) acc += k[i] * k[i];
    powers.push(acc / block);
  }
  if (!powers.length) return NaN;

  const lk = (p) => -0.691 + 10 * Math.log10(p + 1e-20);

  const aboveAbs = powers.filter((p) => lk(p) > -70);
  if (!aboveAbs.length) return NaN;

  const meanAbs = aboveAbs.reduce((s, p) => s + p, 0) / aboveAbs.length;
  const relGate = lk(meanAbs) - 10;

  const kept = aboveAbs.filter((p) => lk(p) > relGate);
  if (!kept.length) return NaN;

  const meanKept = kept.reduce((s, p) => s + p, 0) / kept.length;
  return lk(meanKept);
}

export function normalizeLoudness(samples, measured, target = TARGET_LUFS) {
  const gain = Math.pow(10, (target - measured) / 20);
  const out = new Float32Array(samples.length);
  for (let i = 0; i < samples.length; i++) out[i] = samples[i] * gain;
  return out;
}

// -------------------------------------------------------------------- FFT

/** In-place iterative radix-2 FFT. re and im are modified. */
function fft(re, im) {
  const n = re.length;
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) {
      [re[i], re[j]] = [re[j], re[i]];
      [im[i], im[j]] = [im[j], im[i]];
    }
  }
  for (let len = 2; len <= n; len <<= 1) {
    const ang = -2 * Math.PI / len;
    const wr = Math.cos(ang), wi = Math.sin(ang);
    for (let i = 0; i < n; i += len) {
      let cr = 1, ci = 0;
      for (let j = 0; j < len / 2; j++) {
        const ur = re[i + j], ui = im[i + j];
        const vr = re[i + j + len / 2] * cr - im[i + j + len / 2] * ci;
        const vi = re[i + j + len / 2] * ci + im[i + j + len / 2] * cr;
        re[i + j] = ur + vr; im[i + j] = ui + vi;
        re[i + j + len / 2] = ur - vr; im[i + j + len / 2] = ui - vi;
        const ncr = cr * wr - ci * wi;
        ci = cr * wi + ci * wr;
        cr = ncr;
      }
    }
  }
}

/** Mean power per frequency bin over the whole file.
 *
 * Deliberately not normalized to each file's own peak. After loudness matching
 * the absolute levels are comparable, and normalizing per file would erase
 * exactly the difference being measured.
 */
export function averagePowerSpectrum(samples, sampleRate, nFft = 8192) {
  const hop = nFft / 4;
  const win = new Float32Array(nFft);
  for (let i = 0; i < nFft; i++) win[i] = 0.5 - 0.5 * Math.cos(2 * Math.PI * i / nFft);

  const half = nFft / 2 + 1;
  const acc = new Float64Array(half);
  let frames = 0;

  const re = new Float64Array(nFft);
  const im = new Float64Array(nFft);

  for (let start = 0; start + nFft <= samples.length; start += hop) {
    for (let i = 0; i < nFft; i++) { re[i] = samples[start + i] * win[i]; im[i] = 0; }
    fft(re, im);
    for (let i = 0; i < half; i++) acc[i] += re[i] * re[i] + im[i] * im[i];
    frames++;
  }
  if (!frames) return null;

  const power = new Float64Array(half);
  for (let i = 0; i < half; i++) power[i] = acc[i] / frames;

  const freqs = new Float64Array(half);
  for (let i = 0; i < half; i++) freqs[i] = i * sampleRate / nFft;

  return { freqs, power };
}

// ------------------------------------------------------------- comparison

/** Total energy per band, in dB.
 *
 * Summing power rather than averaging dB: a band is the energy it contains,
 * and averaging decibels would weight a narrow spike like a wide shelf.
 */
export function bandLevels(freqs, power) {
  const out = {};
  for (const { name, lo, hi } of BANDS) {
    let sum = 0;
    for (let i = 0; i < freqs.length; i++) {
      if (freqs[i] >= lo && freqs[i] < hi) sum += power[i];
    }
    out[name] = 10 * Math.log10(sum + 1e-20);
  }
  return out;
}

function median(values) {
  const s = [...values].sort((a, b) => a - b);
  const m = Math.floor(s.length / 2);
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
}

export function compare(mix, ref) {
  const lufsMix = integratedLoudness(mix.samples);
  const lufsRef = integratedLoudness(ref.samples);
  if (!isFinite(lufsMix) || !isFinite(lufsRef)) {
    throw new Error('Could not measure loudness — one of the files may be silent or very short.');
  }

  const nMix = normalizeLoudness(mix.samples, lufsMix);
  const nRef = normalizeLoudness(ref.samples, lufsRef);

  const sMix = averagePowerSpectrum(nMix, mix.sampleRate);
  const sRef = averagePowerSpectrum(nRef, ref.sampleRate);
  if (!sMix || !sRef) {
    throw new Error('A file is shorter than one analysis window (about 0.2 s).');
  }

  const lvMix = bandLevels(sMix.freqs, sMix.power);
  const lvRef = bandLevels(sRef.freqs, sRef.power);

  // Positive means the mix carries more energy there than the reference does.
  const diffs = {};
  for (const { name } of BANDS) diffs[name] = lvMix[name] - lvRef[name];

  // Loudness matching applies a single gain to the whole file, so energy added in
  // one band raises the measured loudness and the compensating gain lowers every
  // other band. A single 350 Hz boost would come out as "muddy, and also lift six
  // other bands", which is not what an engineer would say. Subtracting the median
  // isolates the shape of the imbalance, and the median is reported as the offset.
  // Verified against plain broadband RMS matching: the same spurious bands appear,
  // so K-weighting changes the size of the shift (and reverses its sign below
  // ~100 Hz) but is not what causes it. Not a "tilt":
  // in audio that word means a low-to-high slope, and this is a constant offset.
  const offset = median(Object.values(diffs));
  const shape = {};
  for (const { name } of BANDS) shape[name] = diffs[name] - offset;

  return { lufs: [lufsMix, lufsRef], diffs, shape, offset, spectra: [sMix, sRef] };
}

export function suggestions(result) {
  return BANDS
    .map((b) => ({ ...b, shape: result.shape[b.name] }))
    .filter((b) => Math.abs(b.shape) > THRESHOLD_DB)
    .sort((a, b) => Math.abs(b.shape) - Math.abs(a.shape));
}
