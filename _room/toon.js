/* One cel shader for the whole scene, with two looks:
   the painted world, and the world as a Wi-Fi wave sees it. uReach is the radius of the wave. */
import * as THREE from "three";

export const shared = {
  uLight: { value: new THREE.Vector3(-0.5, 0.9, 0.65).normalize() },
  uShade: { value: new THREE.Color("#8f86b8") },
  uTint: { value: new THREE.Color("#ffffff") },
  uSource: { value: new THREE.Vector3() },
  uReach: { value: 0 },
  uTime: { value: 0 },
  uReveal: { value: 0 },
};

const vertex = `
  uniform float uHull;
  varying vec3 vN; varying vec3 vW; varying vec2 vUv; varying vec3 vV;
  void main(){
    vUv = uv;
    vec3 n = normalize(mat3(modelMatrix) * normal);
    vec4 w = modelMatrix * vec4(position, 1.0);
    w.xyz += n * uHull;
    vN = n; vW = w.xyz; vV = normalize(cameraPosition - w.xyz);
    gl_Position = projectionMatrix * viewMatrix * w;
  }`;

const fragment = `
  uniform vec3 uColor, uLight, uShade, uTint, uSource;
  uniform float uReach, uTime, uReveal, uGloss, uFlat, uBody, uIsHull, uHasMap, uAlpha;
  uniform sampler2D uMap;
  varying vec3 vN; varying vec3 vW; varying vec2 vUv; varying vec3 vV;
  void main(){
    vec3 n = normalize(vN);
    vec4 tex = uHasMap > .5 ? texture2D(uMap, vUv) : vec4(1.0);
    float alpha = tex.a * uAlpha;
    if (alpha < .02) discard;
    vec3 base = uColor * tex.rgb;
    float l = dot(n, uLight);
    float lit = smoothstep(.02, .07, l);
    vec3 paint = mix(base * uShade, base, mix(lit, 1.0, uFlat)) * uTint;
    if (uGloss > 0.0) {
      vec3 h = normalize(uLight + vV);
      float g = smoothstep(.9, .925, dot(n, h));
      paint = mix(paint, paint + vec3(.30,.29,.40), g * uGloss);
    }
    if (uIsHull > .5) paint = uColor;

    float d = distance(vW, uSource);
    float seen = smoothstep(uReach + .02, uReach - .02, d);
    /* In the guessing game the wave uncovers the painted world, and nobody shows before it arrives. */
    if (uReveal > .5) {
      if (uBody > .5 && seen < .5) discard;
      seen = 1.0 - seen;
    }
    float rim = pow(1.0 - max(dot(n, vV), 0.0), 1.6);
    float ring = smoothstep(.86, 1.0, sin(d * 15.0 - uTime * 7.0));
    vec3 night = vec3(.010,.013,.050) + vec3(.012,.016,.045) * max(l, 0.0);
    night += vec3(.05,.10,.26) * rim * .5;
    night += mix(vec3(.04,.13,.36), vec3(.80,.20,.06), uBody) * ring * .8 / (1.0 + d * .35);
    if (uBody > .5) night += vec3(.42,.07,.025) * rim + vec3(.055,.010,.018);
    if (uIsHull > .5) night = mix(vec3(.13,.24,.62), vec3(1.0,.34,.10), uBody);
    vec3 col = mix(paint, night, seen);
    float front = 1.0 - smoothstep(.0, .11, abs(d - uReach));
    col = mix(col, vec3(1.0,.55,.17), front * step(.05, uReach) * step(uReach, 7.5));
    gl_FragColor = vec4(col, alpha);
    #include <colorspace_fragment>
  }`;

export function toon(color, o = {}) {
  const m = new THREE.ShaderMaterial({
    vertexShader: vertex,
    fragmentShader: fragment,
    transparent: !!o.transparent,
    side: o.side ?? THREE.FrontSide,
    depthWrite: o.depthWrite ?? true,
    uniforms: {
      ...shared,
      uColor: { value: new THREE.Color(color) },
      uHull: { value: 0 },
      uGloss: { value: o.gloss ?? 0 },
      uFlat: { value: o.flat ?? 0 },
      uBody: { value: o.body ? 1 : 0 },
      uIsHull: { value: 0 },
      uHasMap: { value: o.map ? 1 : 0 },
      uMap: { value: o.map ?? null },
      uAlpha: { value: o.alpha ?? 1 },
    },
  });
  return m;
}

const hulls = new Map();
export function hull(width, body, color = "#2a2024") {
  const key = width + "|" + body + color;
  if (!hulls.has(key)) {
    const m = toon(color, { side: THREE.BackSide, body });
    m.uniforms.uHull.value = width;
    m.uniforms.uIsHull.value = 1;
    hulls.set(key, m);
  }
  return hulls.get(key);
}

/* A mesh plus its ink line. */
export function ink(geometry, material, width = 0.009, body = false) {
  const g = new THREE.Group();
  const mesh = new THREE.Mesh(geometry, material);
  g.add(mesh);
  if (width) g.add(new THREE.Mesh(geometry, hull(width, body)));
  g.mesh = mesh;
  return g;
}

export function canvasTexture(w, h, paint) {
  const c = document.createElement("canvas");
  c.width = w;
  c.height = h;
  paint(c.getContext("2d"), w, h);
  const t = new THREE.CanvasTexture(c);
  t.colorSpace = THREE.SRGBColorSpace;
  t.anisotropy = 4;
  return t;
}
