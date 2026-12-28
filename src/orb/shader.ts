import { BRIDGE_COUNT } from './bridges'
import { DROP_COUNT } from './drops'
import { ORB_COUNT } from './frame'
import { GRID } from './glyphs'
import { PULSE_COUNT, PULSE_LIFE } from './pulses'

export const VERTEX = `#version 300 es
in vec2 corner;
void main() { gl_Position = vec4(corner, 0.0, 1.0); }`

/**
 * The orb is a solid ball of crystal with living light inside. Its outline never moves. Each pixel becomes a ray that
 * bends into the glass and walks through folded currents: green at the heart, blue around it, green again near the wall.
 * By night the currents give light; by day the same currents are ink held in the glass. Small drops travel inside;
 * where one touches the wall its colour washes over the currents. A click sends a wave of characters over the wall.
 * A cloud hangs in the same glass, tied to the wall by bridges (bridges.ts). It grows with what the model learned, and
 * while it trains signals run through it.
 */
export const FRAGMENT = `#version 300 es
precision highp float;
const int ORBS = ${ORB_COUNT};
const int DROPS = ${DROP_COUNT};
const int PULSES = ${PULSE_COUNT};
const float LIFE = ${PULSE_LIFE.toFixed(2)};
const int GRID = ${GRID};
const int BRIDGES = ${BRIDGE_COUNT};
const int STEPS = 32;
const int REACH = 44;
const int FOLDS = 4;
const float PI = 3.14159265;
const float CORE = 0.93;    // the light lives inside this radius; the rest is clear glass
const float BEND = 0.70;    // air to crystal

uniform vec2 uSize;
uniform float uScale;
uniform vec3 uOrbs[ORBS];
uniform float uLit[ORBS];
uniform mat3 uTurns[ORBS];  // from the screen to the inside of each orb
uniform float uFlows[ORBS];
uniform vec4 uDrops[ORBS * DROPS]; // x, y, z, radius
uniform vec4 uHits[ORBS * DROPS];  // x, y, z on the wall, seconds since
uniform float uHues[ORBS * DROPS * 2]; // of the drops, then of the hits
uniform vec4 uWaves[PULSES];  // x, y, z on the screen side, seconds since
uniform float uOwners[PULSES];
uniform float uSeeds[PULSES];
uniform float uDetail, uPresence, uNight, uTime, uGrain, uWarp, uPulse, uHue, uEnergy;
uniform float uCloud; // 1 with the cloud, 0 the bare orb of cortex.wefaber.net
uniform float uCut;   // 1: the orb alone on a transparent ground
uniform float uGlow;  // how much light it leaves around when it is alone
uniform vec3 uPointer; // x, y, strength
uniform vec3 uGround, uFar;
uniform sampler2D uGlyphs;
uniform float uLearned[ORBS]; // 0..1
uniform float uTraining[ORBS]; // 1 while the run trains
uniform vec4 uBridges[BRIDGES]; // where it touches the wall, and how far its signal is
uniform float uStretch[BRIDGES]; // 1 pulled to the centre, 0 at rest, less than 0 flattened by the fall
uniform vec3 uBeat; // push of the last steps, swell of the centre, flash of an improvement
out vec4 colour;

float grain(vec2 p) {
  return fract(52.9829189 * fract(dot(p, vec2(0.06711056, 0.00583715))));
}
vec3 scatter(vec3 p) {
  p = fract(p * vec3(0.1031, 0.1030, 0.0973));
  p += dot(p, p.yxz + 33.33);
  return fract((p.xxy + p.yxx) * p.zyx);
}

vec3 tint(float h) {
  vec3 green = mix(vec3(0.0, 0.70, 0.33), vec3(0.04, 1.0, 0.50), uNight);
  vec3 cyan = mix(vec3(0.0, 0.62, 0.90), vec3(0.12, 0.70, 1.0), uNight);
  vec3 violet = mix(vec3(0.42, 0.20, 0.95), vec3(0.48, 0.20, 1.0), uNight);
  vec3 rose = mix(vec3(0.96, 0.16, 0.50), vec3(1.0, 0.22, 0.52), uNight);
  h = clamp(h, 0.0, 3.0);
  vec3 c = mix(mix(mix(green, cyan, min(h, 1.0)), violet, clamp(h - 1.0, 0.0, 1.0)), rose, max(h - 2.0, 0.0));
  return mix(vec3(dot(c, vec3(0.3, 0.6, 0.1))), c, smoothstep(0.1, 0.7, uEnergy));
}

// x: how much current passes here. y: which side of the fold, for the colour. drift: how far the flow has carried p.
vec2 currents(vec3 p, float flow, out vec3 drift) {
  drift = p;
  float size = 1.0;
  for (int i = 0; i < FOLDS; i++) {
    p += uWarp * size * sin(p.yzx * (1.3 / size) + flow * vec3(0.62, -0.48, 0.55) + float(i) * 1.7);
    size *= 0.6;
  }
  drift = p - drift;
  float fold = dot(sin(p), cos(p.zxy)) * 0.7;
  float sheet = pow(1.0 - min(1.0, abs(fold)), 6.0);
  float thread = pow(1.0 - abs(sin(p.x * 1.7 + p.y * 2.3 - p.z * 1.1)), 9.0);
  return vec2(sheet * 0.75 + thread * 0.6, fold);
}

// What an orb's drops add at one point inside: density in x, and how much of their colour in y. The colour goes to wash.
vec2 stains(int orb, vec3 at, vec3 drift, inout vec3 wash) {
  vec2 sum = vec2(0.0);
  vec3 swirl = drift * 0.05 + 0.05 * sin(at.yzx * 5.0 + uFlows[orb]);
  for (int k = 0; k < DROPS; k++) {
    int i = orb * DROPS + k;
    float core = length(at - uDrops[i].xyz + swirl * 0.8) / uDrops[i].w;
    float body = 1.0 - smoothstep(0.70, 1.06, core);
    float skin = body * smoothstep(0.35, 0.85, core);
    float age = uHits[i].w;
    float front = 0.12 + 1.0 * (1.0 - exp(-age * 0.5));
    float away = length(at - uHits[i].xyz + swirl * 2.2);
    float left = exp(-age * 0.24);
    float bath = (1.0 - smoothstep(front * 0.45, front, away)) * left;
    float crest = away - front;
    float waves = pow(max(0.0, sin(crest * 21.0)), 3.0) * exp(-crest * crest * 22.0) * left * left;
    wash = mix(wash, tint(uHues[i + ORBS * DROPS]), clamp(bath * 1.1 + waves * 0.7, 0.0, 0.85));
    wash = mix(wash, tint(uHues[i]), min(1.0, body * 1.4));
    sum += vec2(body * 0.35 + skin * 2.6 + bath * 1.5 + waves * 1.6, body + bath);
  }
  return sum;
}

// The same stains, on the wall and in the glow around it.
vec3 splash(int orb, vec3 wall, vec3 c) {
  wall = uTurns[orb] * wall;
  for (int k = 0; k < DROPS; k++) {
    int i = orb * DROPS + k;
    float age = uHits[i].w;
    float away = length(wall - uHits[i].xyz) / (0.45 + 0.9 * (1.0 - exp(-age * 0.6)));
    c = mix(c, tint(uHues[i + ORBS * DROPS]), 0.95 * exp(-away * away) * exp(-age * 0.3) * smoothstep(0.0, 0.4, age));
  }
  return c;
}

struct Wave {
  vec3 letters;  // red, green and blue land apart, like light through a prism
  vec3 glow;
  float crest;   // the front of the wave
  float power;   // how strong it is here
  float seed;
};

// Eight strong colours, none so light that a white letter is lost on it.
vec3 paint(float k) {
  const vec3 set[8] = vec3[8](
    vec3(0.98, 0.13, 0.42), vec3(1.0, 0.38, 0.08), vec3(0.94, 0.58, 0.0), vec3(0.0, 0.66, 0.36),
    vec3(0.0, 0.60, 0.86), vec3(0.14, 0.30, 1.0), vec3(0.48, 0.18, 1.0), vec3(0.86, 0.12, 0.84));
  return set[int(mod(k, 8.0))];
}

// By day a wave is a mesh of those colours: spots that drift on the wall and melt into each other.
vec3 mesh(vec3 wall, float seed) {
  wall += 0.22 * sin(wall.yzx * 3.1 + seed + uTime * vec3(0.9, -0.7, 0.8));
  vec3 sum = vec3(0.0);
  float all = 0.0;
  for (int k = 0; k < 16; k++) {
    vec3 dice = scatter(vec3(seed, float(k) * 7.0 + 1.0, seed * 0.37 + 3.0)) * 2.0 - 1.0;
    vec3 spot = normalize(dice + 0.3 * sin(uTime * (0.5 + 0.05 * float(k)) + dice.yzx * 9.0));
    float weight = exp(15.0 * dot(normalize(wall), spot));
    vec3 c = paint(float(k));
    sum += weight * c * c;
    all += weight;
  }
  return sqrt(sum / all);
}

// A wave of characters on the wall.
Wave pulse(int orb, vec3 wall) {
  float power = 0.0, crest = 0.0, fresh = 0.0, seed = 0.0;
  for (int k = 0; k < PULSES; k++) {
    float age = uWaves[k].w;
    if (age >= LIFE || int(uOwners[k]) != orb) continue;
    float away = acos(clamp(dot(wall, uWaves[k].xyz), -1.0, 1.0));
    float behind = 3.7 * (1.0 - exp(-age * 1.05)) - away;
    if (behind < -0.3) continue;
    float left = 1.0 - smoothstep(LIFE * 0.55, LIFE, age);
    float here = smoothstep(0.0, 0.12, behind) * (0.28 + 0.9 * exp(-behind * 2.4)) * exp(-behind * 0.55) * left;
    if (here > power) { power = here; seed = uSeeds[k]; }
    fresh = max(fresh, exp(-behind * behind * 5.0) * left);
    crest = max(crest, exp(-behind * behind * 330.0) * left * (1.0 - 0.7 * smoothstep(0.0, 2.6, away)));
  }
  if (power < 0.004) return Wave(vec3(0.0), vec3(0.0), crest, 0.0, seed);

  // Rows of latitude, tipped toward the viewer so they read as a sphere. Fewer columns near the poles.
  vec3 at = vec3(wall.x, 0.95 * wall.y + 0.31 * wall.z, 0.95 * wall.z - 0.31 * wall.y);
  float rows = clamp(floor(uOrbs[orb].z * PI / 34.0), 11.0, 34.0);
  float lat = (asin(clamp(at.y, -1.0, 1.0)) / PI + 0.5) * rows;
  float row = min(floor(lat), rows - 1.0);
  float columns = max(floor(cos(((row + 0.5) / rows - 0.5) * PI) * rows * 3.0), 4.0);
  float way = mod(row, 2.0) * 2.0 - 1.0;
  float lon = fract(atan(at.x, at.z) / (2.0 * PI) + way * uTime * 0.012) * columns;
  float column = floor(lon);
  vec3 dice = scatter(vec3(row + 1.0, column + 1.0, float(orb) + 1.0));
  float letter = floor(scatter(vec3(row + 1.0, column + 1.0, floor(uTime * 1.6 + dice.x * 9.0))).y * float(GRID * GRID));
  vec2 cell = vec2(mod(letter, float(GRID)), floor(letter / float(GRID)));
  float pixels = uOrbs[orb].z * uScale * PI / rows;
  float level = max(0.0, log2(96.0 / pixels));
  // The colours come apart toward the edge of the glass, and most at the front of the wave.
  float apart = 0.045 + 0.06 * (1.0 - abs(wall.z)) + 0.09 * fresh;
  // The far wall is already magnified by the glass.
  if (wall.z < 0.0) apart *= 0.3;
  vec3 ink, haze;
  for (int k = 0; k < 3; k++) {
    float side = float(k) - 1.0;
    vec2 spot = clamp(vec2(lon - column + side * apart, lat - row + side * apart * 0.25), 0.01, 0.99);
    vec2 found = textureLod(uGlyphs, (cell + spot) / float(GRID), level).rg;
    ink[k] = found.x;
    haze[k] = found.y;
  }
  // They come and go one by one.
  float here = smoothstep(dice.y * 0.55, dice.y * 0.55 + 0.12, power) * step(dice.z, 0.9);
  float strength = here * power * (0.55 + 0.75 * dice.x);
  return Wave(ink * strength, haze * strength, crest, power, seed);
}

// How big the cloud at the centre is, how thin a bridge, how wide its foot, and how wide the pool it lies in on the wall.
const float CENTRE = 0.33;   // of a model that has learned it all
const float THIN = 0.066;
const float FOOT = 0.24;
const float POOL = 0.54;

// Puffs of vapour, 0..1. They drift to the centre.
float vapour(vec3 p, float depth) {
  // It breathes, in and out. A drift that only grew with the time would comb the cloud into hair.
  vec3 q = p * 7.5 + p / max(depth, 0.25) * (4.0 + 2.5 * sin(uTime * 0.22));
  q += 0.9 * sin(q.yzx * 0.9 + uTime * 0.21);
  float puff = dot(sin(q), cos(q.zxy)) * 0.5;
  q = q * 2.3 + 0.8 * sin(q.zxy * 1.4 - uTime * 0.33);
  puff += dot(sin(q), cos(q.yzx)) * 0.36;
  q = q * 2.1 + 1.7;
  puff += dot(sin(q), cos(q.zxy)) * 0.20;
  return smoothstep(0.12, 0.88, 0.5 + 0.5 * puff);
}

// The cloud that ties the wall to the centre. x: how thick it is, before the wind. y: the signals that go through it.
// z: how much of it is the centre. w: how far the nearest of it is, at least.
// lean: how much thinner it gets toward the lamp.
vec4 cloud(vec3 p, float depth, float grown, float live, vec3 beat, vec3 sun, out float lean) {
  float high = 1.0 - depth;
  float thick = 0.0, lit = 0.0, away = 1e3;
  lean = 0.0;
  for (int i = 0; i < BRIDGES; i++) {
    // Slime: what is pulled gets longer and thinner.
    float pull = uStretch[i] * live;
    float rise = high / (0.10 + 0.15 * max(pull, 0.0));
    float wide = THIN * (1.0 - 0.3 * pull) + FOOT * (1.0 - 0.25 * pull) / (1.0 + 2.0 * rise * rise);
    wide = wide * mix(0.6, 1.0, grown) + 0.015 * beat.z;
    vec3 off = p - uBridges[i].xyz * depth;
    float aside = length(off);
    away = min(away, aside - wide * 1.9);
    if (aside > wide * 2.2 + 0.07) continue;
    float gone = depth - mix(1.0, CENTRE * 0.5, uBridges[i].w);
    float signal = exp(-gone * gone * 60.0) * beat.x;
    float girth = wide + 0.04 * signal;
    float part = aside / girth;
    float here = exp(-part * part);
    // The same light goes through a thin bridge as through its wide foot.
    thick += here * (1.0 + 0.6 * signal) * (THIN / wide * 0.75 + 0.25);
    lit += here * signal;
    lean += here * dot(off, sun) / girth;
  }
  float size = CENTRE * mix(0.45, 1.0, grown) * (1.0 + 0.10 * beat.y + 0.08 * beat.z);
  float core = exp(-depth * depth / (size * size) * 1.6);
  lean = mix(lean, 1.6 * dot(p, sun) / size, core);
  return vec4(thick * (1.0 - core) + core * 1.15, lit, core, min(away, depth - size * 1.6));
}

// The colours of cortex.wefaber.net, blue around a green heart, whatever the mood: in a model that knows nothing they are
// the first colour there is. k: how light.
vec3 heartOf(float k) {
  return mix(mix(vec3(0.0, 0.74, 0.46), vec3(0.10, 0.96, 0.66), uNight), vec3(0.93, 1.0, 0.98), 0.12 + 0.62 * k);
}
vec3 bridgeOf(float k) {
  return mix(mix(vec3(0.0, 0.48, 0.88), vec3(0.08, 0.60, 1.0), uNight), vec3(0.84, 0.98, 1.0), 0.04 + 0.5 * k);
}

// What a ray sees of that cloud: its light, and how much it hides of what is behind.
vec4 connections(int orb, vec3 o, vec3 d, float far, float jitter) {
  vec3 beat = uBeat * uTraining[orb];
  vec3 sun = normalize(vec3(-0.5, -0.7, 0.5));
  vec3 light = vec3(0.0);
  float clear = 1.0, t = 0.04 * jitter;
  for (int i = 0; i < REACH; i++) {
    vec3 p = o + d * t;
    float depth = length(p);
    float lean;
    vec4 here = cloud(p, depth, uLearned[orb], uTraining[orb], beat, sun, lean);
    float stride = max(0.042, here.w * 0.9);
    if (here.x > 0.02) {
      float puff = vapour(p, depth);
      // The wind eats the cloud from its edges in.
      float dense = smoothstep(0.0, 1.0, here.x * 1.3 - puff * 0.8);
      float lamp = clamp(0.60 + clamp(lean, -1.0, 1.0) * 0.4 + (0.5 - puff) * 0.8, 0.0, 1.25);
      // Blue at the wall, greener the closer it gets.
      vec3 c = mix(bridgeOf(0.75 * lamp * lamp), heartOf(0.6 * lamp), smoothstep(0.75, 0.30, depth) * 0.6);
      c *= mix(0.85 + 0.3 * lamp, 0.55 + 0.6 * lamp, uNight);
      c = mix(c, heartOf(0.35 + 0.8 * lamp * lamp * here.z) * (0.72 + 0.42 * lamp + 0.2 * beat.y), smoothstep(0.05, 0.55, here.z));
      c = mix(c, heartOf(1.0), min(0.85, here.y * 0.8 + beat.z * 0.4));
      // A contact on the near side is a veil: it must not hide its own bridge.
      float veil = mix(0.12, 1.0, smoothstep(0.05, 0.55, t));
      float stop = 1.0 - exp(-dense * stride * 9.5 * veil);
      light += clear * stop * c;
      clear *= 1.0 - stop;
      if (clear < 0.03) break;
    }
    // Every pixel steps its own way: with the same steps for all, the glass would show rings.
    t += stride * (0.8 + 0.4 * fract(jitter + float(i) * 0.618));
    if (t > far) break;
  }
  return vec4(light, 1.0 - clear);
}

// Where the bridges lie on the wall: pools of slime, flat, thicker where the
// bridge pulls and with a soft round edge. Two that touch melt into one.
// facing: how straight the ray goes through. Its light, and how much it hides.
vec4 pools(int orb, vec3 wall, float facing) {
  float live = uTraining[orb];
  float grown = mix(0.72, 1.0, uLearned[orb]);
  vec3 at = wall + 0.035 * sin(wall.yzx * 6.0 + uTime * vec3(0.5, -0.4, 0.45));
  float field = 0.0;
  vec3 slope = vec3(0.0);
  for (int i = 0; i < BRIDGES; i++) {
    // What goes into the bridge is missing here, and comes back all at once.
    float size = POOL * grown * (1.0 - 0.34 * uStretch[i] * live);
    vec3 off = at - uBridges[i].xyz;
    float here = exp(-dot(off, off) / (size * size) * 1.6);
    field += here;
    slope += here * off / size;
  }
  float high = smoothstep(0.14, 0.55, field);
  if (high < 0.002) return vec4(0.0);
  float edge = high * (1.0 - high) * 4.0;
  vec3 sun = normalize(vec3(-0.5, -0.7, 0.5));
  float lean = dot(slope, uTurns[orb] * sun) / max(length(slope), 1e-3);
  float puff = vapour(wall * 0.4, 1.0);
  float root = smoothstep(0.45, 1.0, field);
  float lamp = clamp(0.42 + 0.45 * lean * edge + 0.28 * root + (0.5 - puff) * 0.22, 0.0, 1.2);
  vec3 c = bridgeOf(0.9 * lamp * lamp + 0.3 * (1.0 - uNight)) * mix(0.90 + 0.25 * lamp, 0.55 + 0.65 * lamp, uNight);
  c = mix(c, heartOf(1.0), 0.35 * uBeat.z * live);
  float dense = high * (0.46 + 0.20 * edge + 0.40 * root) * (1.15 - 0.45 * puff);
  return vec4(c, 1.0) * (1.0 - exp(-dense / max(facing, 0.28)));
}

vec3 glass(int index, vec2 p, vec3 ground, vec3 orb) {
  vec2 q = (p - orb.xy) / orb.z;
  float e = min(length(q), 0.9995);
  q *= e / max(length(q), 1e-5);
  float life = uLit[index] * mix(0.55, 1.0, uEnergy);
  vec3 normal = vec3(q, sqrt(1.0 - e * e));
  vec3 ray = refract(vec3(0.0, 0.0, -1.0), normal, BEND);
  float across = -2.0 * dot(normal, ray);
  vec3 far = normal + ray * across;

  // Only the core has anything to see: every step goes there.
  float chord = sqrt(max(0.0, CORE * CORE - 1.0 + 0.25 * across * across));
  float path = 2.0 * chord / float(STEPS);
  float start = 0.5 * across - chord;
  float flow = uFlows[index];
  // New grain every frame: the eye averages it, so few steps look like many.
  float jitter = fract(grain(gl_FragCoord.xy) + uGrain);
  vec3 light = vec3(0.0);
  float clear = 1.0;
  for (int i = 0; i < STEPS; i++) {
    vec3 at = normal + ray * (start + path * (float(i) + jitter));
    float depth = length(at);
    at = uTurns[index] * at;
    vec3 drift;
    vec2 current = currents(at * uDetail, flow, drift);
    float beat = fract(flow * 0.16) * 1.9 - 0.2;
    float wave = uPulse * exp(-26.0 * (depth - beat) * (depth - beat));
    float room = smoothstep(CORE, CORE - 0.22, depth);
    float ring = (depth - 0.56) / 0.21;
    float amount = (0.14 + current.x * (0.95 + 2.2 * wave) + 0.18 * wave) * room;
    vec3 hue = tint(min(2.0, uHue + 0.42 * exp(-ring * ring) + current.y * 0.38));
    vec2 stain = stains(index, at, drift, hue);
    amount += stain.x * (0.45 + 0.45 * current.x) * smoothstep(CORE, CORE - 0.1, depth);
    float stop = 1.0 - exp(-amount * path * mix(2.3, 2.1, uNight));
    light += clear * stop * hue * mix(1.0, 0.8 + 0.9 * current.x + 0.8 * wave + 0.35 * min(stain.y, 1.0), uNight);
    clear *= 1.0 - stop * mix(1.0, 0.8, uNight);
  }

  // Crystal takes a little light where it is thick to look through, and shows the floor or the sky at the edge.
  float below = smoothstep(-0.7, 0.9, q.y + 0.4 * q.x);
  vec3 clean = mix(mix(ground, vec3(1.0), 0.7), ground * 0.45, uNight);
  vec3 shade = mix(mix(vec3(0.80, 0.85, 0.89), vec3(0.50, 0.57, 0.64), below), vec3(0.0), uNight);
  clean = mix(clean, shade, mix(0.75 * smoothstep(0.62, 1.0, e) * smoothstep(0.62, 1.0, e), 0.5 * e * e, uNight));
  // By night the light saturates like film instead of clipping.
  light = mix(light, 1.0 - exp(-light * 1.15), uNight);
  vec3 body = clean * clear + light * life;
  body = mix(mix(clean, vec3(dot(body, vec3(0.333))), mix(0.16, 0.35, uNight)), body, life);

  float training = uTraining[index];
  vec4 tied = connections(index, uTurns[index] * normal, uTurns[index] * ray, across, jitter);
  // The centre gives light to the glass around it, and the currents step back behind the cloud.
  float centre = length(cross(normal, ray));
  body *= 1.0 - 0.38 * uNight * life * uCloud;
  body = mix(body, heartOf(0.5), exp(-centre * centre * 9.0) * (0.26 + 0.18 * uBeat.y * training) * life * uCloud);
  // By night the cloud is light: what is behind still shows through it.
  float shown = mix(0.45, 1.0, life) * uCloud;
  float facing = 0.5 * across;
  // The glass magnifies the far wall: its pools step back, or they would fill the orb.
  vec4 layers[3] = vec4[3](pools(index, uTurns[index] * far, facing) * 0.5, tied, pools(index, uTurns[index] * normal, facing));
  for (int i = 0; i < 3; i++)
    body = body * (1.0 - layers[i].a * shown * mix(1.0, 0.72, uNight)) + layers[i].rgb * shown * mix(1.0, 1.08, uNight);

  vec2 toward = uPointer.z * clamp((uPointer.xy - orb.xy) / (orb.z * 2.5), -1.0, 1.0);
  vec3 sun = normalize(vec3(-0.58, -0.70, 0.22) + vec3(toward * 0.30, 0.0));
  vec3 rim = splash(index, normal, tint(uHue * 0.7 + 0.35 * below));

  // The light that comes in by the lamp gathers on the other side.
  float gather = pow(max(0.0, dot(q / max(e, 1e-4), -normalize(sun.xy))), 2.5);
  float caustic = gather * smoothstep(0.50, 0.90, e) * (1.0 - smoothstep(0.90, 0.985, e));
  body += mix(vec3(1.0), rim * 0.9, mix(0.35, 1.0, uNight)) * caustic * mix(0.55, 0.65, uNight) * life;

  // The edge mirrors everything around it, in a line so thin that its colours come apart.
  float fresnel = pow(1.0 - normal.z, 3.5);
  body = mix(body, mix(rim, vec3(1.0), 0.25), fresnel * mix(0.40, 0.0, uNight) * life);
  body += rim * fresnel * 0.55 * uNight * life;
  float thin = max(0.0035, 1.2 / orb.z);
  vec3 off = (e - 1.0) / thin + vec3(2.3, 1.8, 1.3);
  vec3 line = exp(-off * off);
  body += line * mix(0.40, 0.20 + 0.50 * (1.0 - below) + 0.35 * gather, uNight) * mix(0.5, 1.0, life);

  // No lamp is mirrored: the glass only gets lighter toward the sky.
  float sky = smoothstep(0.55, 1.0, e) * pow(max(0.0, dot(q / max(e, 1e-4), normalize(sun.xy))), 1.5);
  body += sky * mix(0.16, 0.07, uNight) * mix(0.4, 1.0, life);

  Wave front = pulse(index, normal);
  Wave behind = pulse(index, far);
  // While it trains an improvement also lights the bridges: the letters step back.
  front.letters *= 1.0 - 0.6 * training;
  behind.letters *= 1.0 - 0.8 * training;
  vec3 letters = max(front.letters, behind.letters * 0.32);
  vec3 glow = max(front.glow, behind.glow * 0.32);
  float crest = front.crest + behind.crest * 0.2;
  vec3 hot = splash(index, normal, tint(uHue + 0.5));
  // Light only shows against something stronger. By night the glass is dark; by day the wave paints it as it passes.
  if (uNight < 1.0 && front.power > 0.004) {
    vec3 rainbow = mesh(normal, front.seed) * (0.80 + 0.35 * dot(body, vec3(0.333)));
    body = mix(body, rainbow, smoothstep(0.0, 0.34, front.power) * (0.94 - 0.5 * training) * (1.0 - uNight));
  }
  body = mix(body, hot, crest * 0.6 * (1.0 - uNight));
  body *= 1.0 - 0.45 * uNight * min(1.0, dot(letters + glow, vec3(0.333)));
  return body + mix(hot, vec3(1.0), 0.55) * letters * 1.7 + hot * (glow * 0.9 + crest * 0.55 * uNight);
}

void main() {
  vec2 p = vec2(gl_FragCoord.x, uSize.y * uScale - gl_FragCoord.y) / uScale;
  vec2 fromCentre = (p - 0.5 * uSize) / uSize;
  vec3 ground = mix(uGround, uFar, smoothstep(0.2, 0.85, length(fromCentre)));

  // Spheres on one plane: the one that stands out most is the one in front.
  int index = -1;
  float highest = -1e9;
  float dark = 1.0, sum = 1e-5;
  vec3 aura = vec3(0.0);
  for (int i = 0; i < ORBS; i++) {
    vec3 orb = uOrbs[i];
    if (orb.z < 0.5) continue;
    vec2 q = p - orb.xy;
    float height = orb.z * orb.z - dot(q, q);
    if (height > highest) { highest = height; index = i; }
    float outside = max(0.0, length(q) / orb.z - 1.0);
    if (outside > 4.0) continue;
    float halo = (exp(-outside * mix(6.5, 4.6, uNight)) * 0.55 + exp(-outside * 1.5) * 0.10) * uLit[i];
    dark *= 1.0 - halo;
    sum += halo;
    aura += halo * splash(i, vec3(q / max(length(q), 1e-4), 0.0), tint(uHue * 0.7));
  }
  float halo = (1.0 - dark) * uPresence * mix(0.55, 1.0, uEnergy);
  aura /= sum;
  vec3 space = mix(mix(ground, aura, halo * 0.30), ground + aura * halo * 0.26, uNight);
  vec3 c = space;
  if (uCut > 0.5) {
    if (index < 0) { colour = vec4(0.0); return; }
    vec3 orb = uOrbs[index];
    // The light around it has to end before the image does.
    float edge = 1.0 - 2.0 * length(fromCentre);
    float around = halo * mix(0.30, 0.26, uNight) * uGlow * smoothstep(0.0, 0.3, edge);
    float inside = clamp((orb.z - length(p - orb.xy)) * uScale + 0.5, 0.0, 1.0);
    c = mix(aura * around, min(glass(index, p, ground, orb), 1.0), inside);
    // Its own noise in every frame: averaged, there are levels between those of a screen.
    float noise = fract(grain(gl_FragCoord.xy + 17.0) + uGrain) - 0.5;
    colour = vec4(c, mix(around, 1.0, inside)) + noise / 255.0;
    return;
  }
  if (index >= 0) {
    vec3 orb = uOrbs[index];
    float inside = clamp((orb.z - length(p - orb.xy)) * uScale + 0.5, 0.0, 1.0) * uPresence;
    if (inside > 0.0) c = mix(c, glass(index, p, ground, orb), inside);
  }
  colour = vec4(c + (grain(gl_FragCoord.xy + 17.0) - 0.5) / 255.0, 1.0);
}`
