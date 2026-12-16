/** The your-turn chime: two soft rising notes (C5, then F5), made with the
 * Web Audio API so no sound file ships. */

// [multiple of the note's pitch, loudness, how much faster it fades]
const PARTIALS = [
  [1, 1.0, 1],
  [2, 0.06, 2],
  [4, 0.04, 5],
] as const;

// [pitch in Hz, start in seconds, length in seconds, fade rate]
const NOTES = [
  [523.25, 0, 0.7, 6],
  [698.46, 0.14, 0.9, 5],
] as const;

const VOLUME = 0.28;
const ATTACK = 0.008;
// Each note's last moments ramp to silence, so stopping it cannot click.
const RELEASE = 0.01;
// An exponential ramp cannot end at zero.
const FLOOR = 1e-5;

let context: AudioContext | null = null;

function audioContext(): AudioContext | null {
  if (typeof window === "undefined" || !window.AudioContext) return null;
  context ??= new window.AudioContext();
  return context;
}

/** Browsers keep audio silent until the page has been clicked or tapped,
 * and a phone silences it again when it locks or the browser leaves the
 * screen. Call from a click, tap or key press so a later chime can sound;
 * resolves true once it can. */
export async function unlockTurnChime(): Promise<boolean> {
  const ctx = audioContext();
  if (!ctx) return false;
  if (ctx.state !== "running") {
    try {
      await ctx.resume();
    } catch (err) {
      // The browser's refusal to start audio; anything else is a bug.
      if (!(err instanceof DOMException)) throw err;
      return false;
    }
  }
  return ctx.state === "running";
}

/** Sounds the chime now; silent while the page's audio is still locked. */
export function playTurnChime(): void {
  const ctx = audioContext();
  if (!ctx || ctx.state !== "running") return;
  const out = ctx.createGain();
  out.gain.value = VOLUME;
  out.connect(ctx.destination);
  const now = ctx.currentTime;
  for (const [pitch, start, length, fade] of NOTES) {
    for (const [multiple, loudness, fadeFactor] of PARTIALS) {
      const osc = ctx.createOscillator();
      const gain = ctx.createGain();
      const t0 = now + start;
      const end = t0 + length;
      const faded = loudness * Math.exp(-fade * fadeFactor * (length - ATTACK));
      osc.frequency.value = pitch * multiple;
      gain.gain.setValueAtTime(0, t0);
      gain.gain.linearRampToValueAtTime(loudness, t0 + ATTACK);
      gain.gain.exponentialRampToValueAtTime(Math.max(faded, FLOOR), end);
      gain.gain.linearRampToValueAtTime(0, end + RELEASE);
      osc.connect(gain);
      gain.connect(out);
      osc.start(t0);
      osc.stop(end + RELEASE);
    }
  }
}

/** Unlocks the page's audio from the click that asked for the chime, then
 * sounds it: what turning the chime on plays. */
export async function previewTurnChime(): Promise<void> {
  if (await unlockTurnChime()) playTurnChime();
}
