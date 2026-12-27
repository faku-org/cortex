const MAX_SCALE = 1.5
const MIN_SCALE = 0.6
const SLOW_FRAME = 24
const SAMPLE = 24
/** With nobody touching anything slow light does not need all the frames. */
const IDLE_AFTER = 6000
/** The least time (ms) between frames: no more than 60 a second, and 30 while the trainer may be on the same card. */
const AWAKE = 15
const SHARED = 32
const IDLE = 38

/** Keeps the orb smooth on slow graphics by drawing fewer pixels, and cheap when nobody is interacting. */
export class Pace {
  /** A run is training now. */
  shared = false
  private finest = Math.min(devicePixelRatio || 1, MAX_SCALE)
  private lastActive = performance.now()
  private lastDrawn = 0
  private elapsed = 0
  private frames = 0

  /** Canvas pixels for each pixel of the page. The cloud is soft: next to a trainer it does not need more than one. */
  get scale(): number {
    return this.shared ? Math.min(1, this.finest) : this.finest
  }

  wake(): void {
    this.lastActive = performance.now()
  }
  private idle(now: number): boolean {
    return now - this.lastActive > IDLE_AFTER
  }
  /** Whether to leave this frame out. */
  skip(now: number): boolean {
    const least = this.idle(now) ? IDLE : this.shared ? SHARED : AWAKE
    if (now - this.lastDrawn < least) return true
    this.lastDrawn = now
    return false
  }
  /** Counts a drawn frame; true when the scale has just dropped. */
  tooSlow(ms: number, now: number): boolean {
    if (this.shared || this.idle(now) || ms > 250) return false
    this.elapsed += ms
    if (++this.frames < SAMPLE) return false
    const average = this.elapsed / this.frames
    this.elapsed = this.frames = 0
    if (average < SLOW_FRAME || this.finest <= MIN_SCALE) return false
    this.finest = Math.max(MIN_SCALE, this.finest * 0.8)
    return true
  }
}
