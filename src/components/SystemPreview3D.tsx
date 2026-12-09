import React, {
  forwardRef,
  useEffect,
  useImperativeHandle,
  useMemo,
  useRef,
  useState,
} from 'react';
import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { RoomEnvironment } from 'three/examples/jsm/environments/RoomEnvironment.js';
import {
  Play,
  Pause,
  Maximize2,
  Minimize2,
  RotateCcw,
  SlidersHorizontal,
  ChevronDown,
  ChevronUp,
  Compass,
} from 'lucide-react';
import type { CandidateDetail, DetectedPlanetaryBody } from '../shared/types.ts';
import { deriveSpectralType, describeSpectralType } from '../shared/astro.ts';
import { fmt, formatClassLabel } from '../lib/api.ts';
import { SettingTip } from './InfoTooltip.tsx';

const MULTI_BODY_PALETTE = [
  { hex: 0x10b981, css: '#10b981' }, // b: emerald
  { hex: 0x06b6d4, css: '#06b6d4' }, // c: cyan
  { hex: 0xf59e0b, css: '#f59e0b' }, // d: amber
  { hex: 0xa78bfa, css: '#a78bfa' }, // e: violet
  { hex: 0xf43f5e, css: '#f43f5e' }, // f: rose
  { hex: 0x38bdf8, css: '#38bdf8' }, // g: sky
  { hex: 0x84cc16, css: '#84cc16' }, // h: lime
  { hex: 0xfb923c, css: '#fb923c' }, // i: orange
];

export interface SystemPreview3DHandle {
  capturePngDataUrl: (width?: number, height?: number) => string | null;
  captureGifFrames: (
    frameCount: number,
    width: number,
    height: number,
    onProgress?: (pct: number) => void
  ) => Promise<ImageData[]>;
}

interface SystemPreview3DProps {
  detail: CandidateDetail;
}

type CameraPreset = 'oblique' | 'transit' | 'polar';

// Pre-allocated scratch vectors for zero-GC render loop
const _camPos = new THREE.Vector3();
const _targetVec = new THREE.Vector3();
const _starWorldPos = new THREE.Vector3();
const _bodyPos = new THREE.Vector3();
const _linePos = new Float32Array(6);

// Physically motivated Planck blackbody RGB approximation (Tanner Helland / CIE D65 calibrated, desaturated for observatory realism)
function teffToBlackbodyColor(teffK: number | null, bpRp: number | null): THREE.Color {
  const rawT =
    teffK ??
    (bpRp !== null ? 5600 / (0.62 + 0.36 * Math.max(-0.25, bpRp)) : 5778);
  const t = Math.min(30000, Math.max(2400, rawT)) / 100;

  let r: number;
  let g: number;
  let b: number;

  if (t <= 66) {
    r = 255;
    g = 99.4708025861 * Math.log(Math.max(1, t)) - 161.1195681661;
    b = t <= 19 ? 0 : 138.5177312231 * Math.log(Math.max(1, t - 10)) - 305.0447927307;
  } else {
    r = 329.698727446 * Math.pow(t - 60, -0.1332047592);
    g = 288.1221695283 * Math.pow(t - 60, -0.0755148492);
    b = 255;
  }

  const col = new THREE.Color(
    Math.min(255, Math.max(0, r)) / 255,
    Math.min(255, Math.max(0, g)) / 255,
    Math.min(255, Math.max(0, b)) / 255
  );
  // Subtle desaturation toward photospheric white so stars look optical, never neon
  col.lerp(new THREE.Color(0xf8fafc), 0.16);
  return col;
}

// Claret (2018) Gaia G-band quadratic limb darkening coefficients approximated by Teff
function getLimbDarkeningCoeffs(teffK: number | null): [number, number] {
  const t = teffK ?? 5778;
  if (t >= 9500) return [0.22, 0.28];
  if (t >= 6800) return [0.32, 0.30];
  if (t >= 5200) return [0.44, 0.24];
  if (t >= 3900) return [0.54, 0.18];
  return [0.46, 0.26];
}

// Full MK spectral + luminosity classification from Gaia Teff, log g, and BP-RP
function spectralTypeFromStar(
  teffK: number | null,
  logg: number | null,
  bpRp: number | null
): { mk: string; desc: string } {
  const mk = deriveSpectralType(teffK, logg, bpRp);
  if (!mk) return { mk: 'G2V (est)', desc: 'Estimated Solar-Type Dwarf' };
  return { mk, desc: describeSpectralType(mk) };
}

// Solve Kepler's Equation M = E - e sin(E) via Newton-Raphson (5 iterations -> <1e-12 precision)
function solveKepler(meanAnomaly: number, e: number): number {
  const M = ((meanAnomaly % (Math.PI * 2)) + Math.PI * 2) % (Math.PI * 2);
  let E = e < 0.8 ? M : Math.PI;
  for (let i = 0; i < 6; i++) {
    const f = E - e * Math.sin(E) - M;
    const fp = 1 - e * Math.cos(E);
    E -= f / Math.max(1e-6, fp);
  }
  return E;
}

// Convert eccentric anomaly E to orbital-plane (x, z) with focus at (0, 0)
// Periastron is at +X (r = a(1-e)), Apastron is at -X (r = a(1+e))
function keplerPositionInPlane(
  a: number,
  e: number,
  E: number,
  argPeriastron: number,
  inclination: number,
  out: THREE.Vector3
): number {
  const cosE = Math.cos(E);
  const sinE = Math.sin(E);
  const b = a * Math.sqrt(Math.max(0.01, 1 - e * e));
  const xOrb = a * (cosE - e);
  const zOrb = b * sinE;

  // Rotate by argument of periastron (omega) in orbital plane
  const cosW = Math.cos(argPeriastron);
  const sinW = Math.sin(argPeriastron);
  const xRot = xOrb * cosW - zOrb * sinW;
  const zRot = xOrb * sinW + zOrb * cosW;

  // Tilt by inclination around X axis (reference sky/ecliptic plane is XZ, observer along +Z)
  const cosI = Math.cos(inclination);
  const sinI = Math.sin(inclination);
  out.set(xRot, zRot * sinI, zRot * cosI);
  return a * (1 - e * cosE);
}

// Custom GLSL Photosphere Shader: Quadratic Limb Darkening + Subtle 3D Convective Granulation
function createPhotosphereMaterial(
  baseColor: THREE.Color,
  teffK: number | null,
  seed: number
): THREE.ShaderMaterial {
  const [u1, u2] = getLimbDarkeningCoeffs(teffK);
  const coolTint = baseColor.clone().multiplyScalar(0.58);
  const hotTint = baseColor.clone().lerp(new THREE.Color(0xffffff), 0.35);

  return new THREE.ShaderMaterial({
    uniforms: {
      uBaseColor: { value: baseColor.clone() },
      uCoolColor: { value: coolTint },
      uHotColor: { value: hotTint },
      uU1: { value: u1 },
      uU2: { value: u2 },
      uTime: { value: 0 },
      uSeed: { value: (seed % 1000) * 0.013 },
    },
    vertexShader: `
      varying vec3 vNormalView;
      varying vec3 vViewDir;
      varying vec3 vObjPos;

      void main() {
        vObjPos = normalize(position);
        vec4 mvPos = modelViewMatrix * vec4(position, 1.0);
        vNormalView = normalize(normalMatrix * normal);
        vViewDir = normalize(-mvPos.xyz);
        gl_Position = projectionMatrix * mvPos;
      }
    `,
    fragmentShader: `
      uniform vec3 uBaseColor;
      uniform vec3 uCoolColor;
      uniform vec3 uHotColor;
      uniform float uU1;
      uniform float uU2;
      uniform float uTime;
      uniform float uSeed;

      varying vec3 vNormalView;
      varying vec3 vViewDir;
      varying vec3 vObjPos;

      // Compact 3D value noise for subtle photospheric convection
      float hash(vec3 p) {
        p = fract(p * 0.3183099 + 0.1);
        p *= 17.0;
        return fract(p.x * p.y * p.z * (p.x + p.y + p.z));
      }

      float noise3(vec3 x) {
        vec3 i = floor(x);
        vec3 f = fract(x);
        f = f * f * (3.0 - 2.0 * f);
        return mix(
          mix(mix(hash(i + vec3(0,0,0)), hash(i + vec3(1,0,0)), f.x),
              mix(hash(i + vec3(0,1,0)), hash(i + vec3(1,1,0)), f.x), f.y),
          mix(mix(hash(i + vec3(0,0,1)), hash(i + vec3(1,0,1)), f.x),
              mix(hash(i + vec3(0,1,1)), hash(i + vec3(1,1,1)), f.x), f.y),
          f.z
        );
      }

      float fbm(vec3 p) {
        float v = 0.0;
        float amp = 0.5;
        for (int i = 0; i < 4; i++) {
          v += amp * noise3(p);
          p = p * 2.07 + vec3(1.7, 3.1, 2.3);
          amp *= 0.5;
        }
        return v;
      }

      void main() {
        vec3 N = normalize(vNormalView);
        vec3 V = normalize(vViewDir);
        float mu = clamp(dot(N, V), 0.0, 1.0);

        // Quadratic Limb Darkening: I(mu) = 1 - u1*(1-mu) - u2*(1-mu)^2
        float oneMinusMu = 1.0 - mu;
        float limb = clamp(1.0 - uU1 * oneMinusMu - uU2 * oneMinusMu * oneMinusMu, 0.24, 1.0);

        // Subtle solar-observatory granulation & magnetic pores
        vec3 p = vObjPos * 7.5 + vec3(uSeed, uTime * 0.04, -uSeed);
        float gran = fbm(p);
        float fine = noise3(vObjPos * 22.0 + vec3(uTime * 0.07));
        float surfaceMod = mix(0.89, 1.09, gran * 0.7 + fine * 0.3);

        // Rare subtle cooler starspot pores
        float spotMask = smoothstep(0.24, 0.14, fbm(vObjPos * 3.4 + vec3(uSeed * 2.1)));
        vec3 photosphere = mix(uBaseColor, uHotColor, smoothstep(0.55, 0.85, gran) * 0.45);
        photosphere = mix(photosphere, uCoolColor, spotMask * 0.42);

        // Limb reddening/cooling shift
        vec3 limbCol = mix(uCoolColor, photosphere, pow(limb, 0.7));
        vec3 finalCol = limbCol * surfaceMod * (0.48 + 0.72 * limb);

        gl_FragColor = vec4(finalCol, 1.0);
      }
    `,
  });
}

// Restrained optical chromospheric corona halo (exponential falloff, BackSide sphere)
function createCoronaHaloMaterial(baseColor: THREE.Color): THREE.ShaderMaterial {
  return new THREE.ShaderMaterial({
    uniforms: {
      uColor: { value: baseColor.clone() },
    },
    vertexShader: `
      varying vec3 vNormalView;
      varying vec3 vViewDir;
      void main() {
        vec4 mvPos = modelViewMatrix * vec4(position, 1.0);
        vNormalView = normalize(normalMatrix * normal);
        vViewDir = normalize(-mvPos.xyz);
        gl_Position = projectionMatrix * mvPos;
      }
    `,
    fragmentShader: `
      uniform vec3 uColor;
      varying vec3 vNormalView;
      varying vec3 vViewDir;
      void main() {
        // BackSide normals point inward; align to rim
        float rim = clamp(dot(-normalize(vNormalView), normalize(vViewDir)), 0.0, 1.0);
        float glow = pow(rim, 4.2) * 0.48;
        gl_FragColor = vec4(uColor, glow);
      }
    `,
    side: THREE.BackSide,
    transparent: true,
    blending: THREE.AdditiveBlending,
    depthWrite: false,
  });
}

// Physically inspired Exoplanet Shader: dynamic star terminator, subtle zonal/albedo variation, thin sunlit Rayleigh limb, optional nightside thermal emission for ultra-hot Jupiters
function createExoplanetMaterial(
  radiusEarth: number,
  eqTempK: number | null,
  starColor: THREE.Color,
  seed: number
): THREE.ShaderMaterial {
  const temp = eqTempK ?? 600;
  let dayBase: THREE.Color;
  let bandTint: THREE.Color;
  let atmoColor: THREE.Color;
  let thermalNight = 0.0;
  let isGasGiant = radiusEarth > 4.2;

  if (radiusEarth > 7.0) {
    // Gas Giant / Hot Jupiter
    const isHot = temp > 1050;
    dayBase = new THREE.Color(isHot ? 0x6b5344 : 0x8d8274);
    bandTint = new THREE.Color(isHot ? 0x3b2c26 : 0x57524c);
    atmoColor = new THREE.Color(isHot ? 0xc28a5c : 0x9fb8c9);
    thermalNight = temp > 1350 ? Math.min(0.45, (temp - 1350) / 1400) : 0.0;
  } else if (radiusEarth > 2.2) {
    // Sub-Neptune / Ice Giant
    dayBase = new THREE.Color(0x527385);
    bandTint = new THREE.Color(0x364d5c);
    atmoColor = new THREE.Color(0x7fb4cc);
  } else {
    // Terrestrial / Super-Earth
    isGasGiant = false;
    const isLava = temp > 950;
    const isTemperate = temp >= 200 && temp <= 360;
    dayBase = new THREE.Color(isLava ? 0x453e3b : isTemperate ? 0x4a6370 : 0x646b73);
    bandTint = new THREE.Color(isLava ? 0x26211f : isTemperate ? 0x6b6859 : 0x43484f);
    atmoColor = new THREE.Color(isLava ? 0xb45309 : isTemperate ? 0x7aa8bf : 0x8694a3);
    thermalNight = isLava ? 0.28 : 0.0;
  }

  return new THREE.ShaderMaterial({
    uniforms: {
      uStarPos: { value: new THREE.Vector3(0, 0, 0) },
      uStarColor: { value: starColor.clone() },
      uDayBase: { value: dayBase },
      uBandTint: { value: bandTint },
      uAtmoColor: { value: atmoColor },
      uThermalNight: { value: thermalNight },
      uIsGas: { value: isGasGiant ? 1.0 : 0.0 },
      uSeed: { value: (seed % 1000) * 0.017 },
    },
    vertexShader: `
      varying vec3 vWorldNormal;
      varying vec3 vWorldPos;
      varying vec3 vObjPos;

      void main() {
        vObjPos = normalize(position);
        vec4 worldPos = modelMatrix * vec4(position, 1.0);
        vWorldPos = worldPos.xyz;
        vWorldNormal = normalize(mat3(modelMatrix) * normal);
        gl_Position = projectionMatrix * viewMatrix * worldPos;
      }
    `,
    fragmentShader: `
      uniform vec3 uStarPos;
      uniform vec3 uStarColor;
      uniform vec3 uDayBase;
      uniform vec3 uBandTint;
      uniform vec3 uAtmoColor;
      uniform float uThermalNight;
      uniform float uIsGas;
      uniform float uSeed;

      varying vec3 vWorldNormal;
      varying vec3 vWorldPos;
      varying vec3 vObjPos;

      float hash(vec3 p) {
        p = fract(p * 0.3183099 + 0.1);
        p *= 17.0;
        return fract(p.x * p.y * p.z * (p.x + p.y + p.z));
      }

      float noise3(vec3 x) {
        vec3 i = floor(x);
        vec3 f = fract(x);
        f = f * f * (3.0 - 2.0 * f);
        return mix(
          mix(mix(hash(i + vec3(0,0,0)), hash(i + vec3(1,0,0)), f.x),
              mix(hash(i + vec3(0,1,0)), hash(i + vec3(1,1,0)), f.x), f.y),
          mix(mix(hash(i + vec3(0,0,1)), hash(i + vec3(1,0,1)), f.x),
              mix(hash(i + vec3(0,1,1)), hash(i + vec3(1,1,1)), f.x), f.y),
          f.z
        );
      }

      void main() {
        vec3 N = normalize(vWorldNormal);
        vec3 L = normalize(uStarPos - vWorldPos);
        vec3 V = normalize(cameraPosition - vWorldPos);

        float ndl = dot(N, L);
        // Realistic smooth atmospheric twilight terminator
        float diffuse = smoothstep(-0.08, 0.85, ndl);

        // Surface albedo variation (subtle zonal flow for giants, cratered/continental roughness for rocky)
        float n1 = noise3(vObjPos * (uIsGas > 0.5 ? vec3(2.5, 11.0, 2.5) : vec3(5.0, 5.0, 5.0)) + vec3(uSeed));
        float n2 = noise3(vObjPos * 14.0 + vec3(uSeed * 1.7));
        float zonal = 0.5 + 0.5 * sin(vObjPos.y * 16.0 + n1 * 2.4);
        float pattern = mix(n1 * 0.65 + n2 * 0.35, zonal * 0.65 + n1 * 0.35, uIsGas);

        vec3 albedo = mix(uBandTint, uDayBase, pattern);

        // Sunlit diffuse + faint observatory fill so night limb remains geometrically legible
        vec3 lit = albedo * uStarColor * (diffuse * 1.15 + 0.045);

        // Subtle Rayleigh scattering crescent on the illuminated limb
        float fresnel = pow(1.0 - max(0.0, dot(N, V)), 3.2);
        float dayLimb = smoothstep(-0.15, 0.45, ndl);
        lit += uAtmoColor * fresnel * dayLimb * 0.48;

        // Subtle nightside thermal glow only for ultra-hot planets
        float nightMask = smoothstep(0.15, -0.35, ndl);
        lit += vec3(0.62, 0.19, 0.06) * uThermalNight * nightMask * (0.6 + 0.4 * n2);

        gl_FragColor = vec4(lit, 1.0);
      }
    `,
  });
}

// Relativistic Einstein/Photon Ring Shader for Compact Remnant (Black Hole) — crisp, scientific, understated
function createPhotonRingMaterial(isBlackHole: boolean): THREE.ShaderMaterial {
  return new THREE.ShaderMaterial({
    uniforms: {
      uColor: { value: new THREE.Color(isBlackHole ? 0xd9a05b : 0x7dd3fc) },
      uInner: { value: isBlackHole ? 0.36 : 0.28 },
      uOuter: { value: isBlackHole ? 0.48 : 0.42 },
    },
    vertexShader: `
      varying vec2 vUv;
      void main() {
        vUv = uv;
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
      }
    `,
    fragmentShader: `
      uniform vec3 uColor;
      uniform float uInner;
      uniform float uOuter;
      varying vec2 vUv;

      void main() {
        vec2 p = vUv - vec2(0.5);
        float r = length(p);
        float angle = atan(p.y, p.x);

        // Razor-thin gravitational lensing photon ring at r = uInner
        float photonRing = exp(-pow((r - uInner) / 0.016, 2.0));
        // Subtle asymmetric relativistic Doppler beaming
        float beaming = 0.72 + 0.38 * cos(angle - 0.6);
        // Soft lensed outer halo
        float halo = exp(-pow((r - uInner) / 0.075, 2.0)) * 0.24 * step(uInner * 0.92, r);
        float alpha = clamp((photonRing * 0.88 + halo) * beaming, 0.0, 0.92);
        if (alpha < 0.01) discard;

        vec3 col = mix(uColor, vec3(1.0, 0.96, 0.88), photonRing * 0.55);
        gl_FragColor = vec4(col, alpha);
      }
    `,
    transparent: true,
    blending: THREE.AdditiveBlending,
    depthWrite: false,
    side: THREE.DoubleSide,
  });
}

// Build Composite Photospheric Star (Limb-darkened photosphere + restrained corona halo + subtle axis pole ticks)
function buildScientificStar(
  radius: number,
  color: THREE.Color,
  teffK: number | null,
  seed: number,
  shaderMaterials: THREE.ShaderMaterial[]
): THREE.Group {
  const group = new THREE.Group();

  const photoMat = createPhotosphereMaterial(color, teffK, seed);
  shaderMaterials.push(photoMat);
  const photoMesh = new THREE.Mesh(new THREE.SphereGeometry(radius, 48, 36), photoMat);
  photoMesh.name = 'photosphere';
  group.add(photoMesh);

  const haloMat = createCoronaHaloMaterial(color);
  const haloMesh = new THREE.Mesh(new THREE.SphereGeometry(radius * 1.28, 36, 28), haloMat);
  haloMesh.name = 'chromosphere_halo';
  group.add(haloMesh);

  return group;
}

// Build Observatory Compact Remnant (Event horizon + lensed photon ring + astrometric locus reticle, zero cartoon jets)
function buildCompactRemnant(isBlackHole: boolean): {
  group: THREE.Group;
  billboard: THREE.Mesh;
} {
  const group = new THREE.Group();
  const coreRadius = isBlackHole ? 0.44 : 0.22;

  // Schwarzschild shadow or degenerate neutron star crust
  const coreMesh = new THREE.Mesh(
    new THREE.SphereGeometry(coreRadius, 36, 28),
    isBlackHole
      ? new THREE.MeshBasicMaterial({ color: 0x010204 })
      : new THREE.MeshStandardMaterial({
          color: 0xdbeafe,
          emissive: 0x60a5fa,
          emissiveIntensity: 1.6,
          roughness: 0.25,
          metalness: 0.1,
        })
  );
  group.add(coreMesh);

  // View-aligned gravitational lensing Einstein/photon ring plane
  const ringPlane = new THREE.Mesh(
    new THREE.PlaneGeometry(coreRadius * 3.1, coreRadius * 3.1),
    createPhotonRingMaterial(isBlackHole)
  );
  ringPlane.name = 'photon_ring_billboard';
  group.add(ringPlane);

  // Subtle thin translucent accretion / gravitational-potential equatorial ring (very restrained)
  if (isBlackHole) {
    const innerRingPts: THREE.Vector3[] = [];
    for (let i = 0; i <= 72; i++) {
      const a = (i / 72) * Math.PI * 2;
      innerRingPts.push(new THREE.Vector3(Math.cos(a) * coreRadius * 2.1, 0, Math.sin(a) * coreRadius * 2.1));
    }
    const iscoLine = new THREE.Line(
      new THREE.BufferGeometry().setFromPoints(innerRingPts),
      new THREE.LineDashedMaterial({
        color: 0xc2934b,
        dashSize: 0.16,
        gapSize: 0.12,
        transparent: true,
        opacity: 0.45,
      })
    );
    iscoLine.computeLineDistances();
    group.add(iscoLine);
  } else {
    // Subtle magnetic dipole field arcs for neutron star / pulsar
    for (let k = 0; k < 4; k++) {
      const phi = (k / 4) * Math.PI * 2;
      const pts: THREE.Vector3[] = [];
      for (let j = 0; j <= 32; j++) {
        const theta = (j / 32) * Math.PI;
        const r = coreRadius * 4.2 * Math.pow(Math.sin(theta), 2);
        const y = r * Math.cos(theta);
        const rho = r * Math.sin(theta);
        pts.push(new THREE.Vector3(rho * Math.cos(phi), y, rho * Math.sin(phi)));
      }
      const arc = new THREE.Line(
        new THREE.BufferGeometry().setFromPoints(pts),
        new THREE.LineBasicMaterial({ color: 0x7dd3fc, transparent: true, opacity: 0.24 })
      );
      group.add(arc);
    }
  }

  return { group, billboard: ringPlane };
}

// Build Substellar Brown Dwarf (13–80 M_Jup: deep crimson-mahogany thermal bands + subtle IR glow)
function buildBrownDwarf(radius: number, seed: number): THREE.Group {
  const group = new THREE.Group();
  const bdMat = new THREE.ShaderMaterial({
    uniforms: {
      uSeed: { value: (seed % 1000) * 0.13 },
    },
    vertexShader: `
      varying vec3 vNormal;
      varying vec3 vLocal;
      varying vec3 vViewDir;
      void main() {
        vLocal = normalize(position);
        vec4 worldPos = modelMatrix * vec4(position, 1.0);
        vNormal = normalize(mat3(modelMatrix) * normal);
        vViewDir = normalize(cameraPosition - worldPos.xyz);
        gl_Position = projectionMatrix * viewMatrix * worldPos;
      }
    `,
    fragmentShader: `
      uniform float uSeed;
      varying vec3 vNormal;
      varying vec3 vLocal;
      varying vec3 vViewDir;
      void main() {
        float lat = vLocal.y;
        float band = 0.5 + 0.5 * sin(lat * 22.0 + sin(vLocal.x * 7.0 + uSeed) * 1.4);
        float storm = 0.5 + 0.5 * sin(vLocal.x * 11.0 + vLocal.z * 9.0 + uSeed);
        vec3 darkCloud = vec3(0.24, 0.06, 0.04);
        vec3 warmGlow = vec3(0.86, 0.28, 0.09);
        vec3 col = mix(darkCloud, warmGlow, band * 0.65 + storm * 0.25);
        float mu = clamp(dot(normalize(vNormal), normalize(vViewDir)), 0.0, 1.0);
        float limb = 0.35 + 0.65 * pow(mu, 0.55);
        gl_FragColor = vec4(col * limb, 1.0);
      }
    `,
  });
  const body = new THREE.Mesh(new THREE.SphereGeometry(radius, 36, 28), bdMat);
  group.add(body);

  const haloMat = createCoronaHaloMaterial(new THREE.Color(0xc2410c));
  const halo = new THREE.Mesh(new THREE.SphereGeometry(radius * 1.18, 24, 20), haloMat);
  group.add(halo);
  return group;
}

// Subtle view-aligned reticle ring so true-scale sub-pixel planets/stars stay locatable when zoomed out
function buildLocatorReticle(colorHex: number, radius: number): THREE.Mesh {
  const mesh = new THREE.Mesh(
    new THREE.RingGeometry(radius * 0.82, radius, 40),
    new THREE.MeshBasicMaterial({
      color: colorHex,
      transparent: true,
      opacity: 0.68,
      side: THREE.DoubleSide,
      depthWrite: false,
    })
  );
  mesh.name = 'scale_locator_reticle';
  return mesh;
}

// Build Keplerian Orbit Curve (solid or dashed) + optional Periastron/Apastron ticks
function buildKeplerOrbitGeometry(
  a: number,
  e: number,
  argPeriastron: number,
  inclination: number,
  colorHex: number,
  opacity: number,
  dashed = false
): THREE.Line {
  const segments = 160;
  const pts: THREE.Vector3[] = [];
  const tmp = new THREE.Vector3();
  for (let i = 0; i <= segments; i++) {
    const E = (i / segments) * Math.PI * 2;
    keplerPositionInPlane(a, e, E, argPeriastron, inclination, tmp);
    pts.push(tmp.clone());
  }
  const geo = new THREE.BufferGeometry().setFromPoints(pts);
  const mat = dashed
    ? new THREE.LineDashedMaterial({
        color: colorHex,
        dashSize: 0.35,
        gapSize: 0.22,
        transparent: true,
        opacity,
      })
    : new THREE.LineBasicMaterial({
        color: colorHex,
        transparent: true,
        opacity,
      });
  const line = new THREE.Line(geo, mat);
  if (dashed) line.computeLineDistances();
  return line;
}

// Build Equatorial Astrometric Polar Coordinate Reticle (crisp CAD-grade concentric rings + radial azimuth axes + outer degree ticks)
function buildPolarCoordinateGrid(maxRadius: number): THREE.Group {
  const group = new THREE.Group();
  const ringCount = 5;
  const majorSegs: number[] = [];
  const minorSegs: number[] = [];

  // Concentric reference rings
  for (let rIdx = 1; rIdx <= ringCount; rIdx++) {
    const r = (rIdx / ringCount) * maxRadius;
    const isOuter = rIdx === ringCount || rIdx === 2;
    const target = isOuter ? majorSegs : minorSegs;
    const steps = 128;
    for (let i = 0; i < steps; i++) {
      const a0 = (i / steps) * Math.PI * 2;
      const a1 = ((i + 1) / steps) * Math.PI * 2;
      target.push(
        Math.cos(a0) * r,
        0,
        Math.sin(a0) * r,
        Math.cos(a1) * r,
        0,
        Math.sin(a1) * r
      );
    }
  }

  // Radial azimuth spokes every 30 deg (cardinal 90 deg in major, intermediate in minor)
  for (let deg = 0; deg < 360; deg += 30) {
    const rad = (deg * Math.PI) / 180;
    const isCardinal = deg % 90 === 0;
    const target = isCardinal ? majorSegs : minorSegs;
    const rStart = isCardinal ? 0.6 : maxRadius * 0.2;
    target.push(
      Math.cos(rad) * rStart,
      0,
      Math.sin(rad) * rStart,
      Math.cos(rad) * maxRadius,
      0,
      Math.sin(rad) * maxRadius
    );
  }

  // Fine perimeter tick marks every 5 degrees on outer astrometric ring
  for (let deg = 0; deg < 360; deg += 5) {
    const rad = (deg * Math.PI) / 180;
    const tickLen = deg % 30 === 0 ? 0.42 : deg % 15 === 0 ? 0.26 : 0.13;
    const target = deg % 30 === 0 ? majorSegs : minorSegs;
    target.push(
      Math.cos(rad) * (maxRadius - tickLen),
      0,
      Math.sin(rad) * (maxRadius - tickLen),
      Math.cos(rad) * maxRadius,
      0,
      Math.sin(rad) * maxRadius
    );
  }

  const majorGeo = new THREE.BufferGeometry();
  majorGeo.setAttribute('position', new THREE.Float32BufferAttribute(majorSegs, 3));
  group.add(
    new THREE.LineSegments(
      majorGeo,
      new THREE.LineBasicMaterial({ color: 0x28384c, transparent: true, opacity: 0.72 })
    )
  );

  const minorGeo = new THREE.BufferGeometry();
  minorGeo.setAttribute('position', new THREE.Float32BufferAttribute(minorSegs, 3));
  group.add(
    new THREE.LineSegments(
      minorGeo,
      new THREE.LineBasicMaterial({ color: 0x182330, transparent: true, opacity: 0.55 })
    )
  );

  return group;
}

// Build Barycenter 3D Crosshair + Observer Line-of-Sight Vector (+Z toward Earth)
function buildAstrometricVectors(
  maxRadius: number,
  ecc: number,
  primaryA: number,
  argPeriastron: number,
  inclination: number,
  showTransitSightline: boolean
): THREE.Group {
  const group = new THREE.Group();

  // System Barycenter 3D Crosshair at (0, 0, 0)
  const crossLen = 0.52;
  const crossGeo = new THREE.BufferGeometry();
  crossGeo.setAttribute(
    'position',
    new THREE.Float32BufferAttribute(
      [
        -crossLen, 0, 0, crossLen, 0, 0,
        0, -crossLen, 0, 0, crossLen, 0,
        0, 0, -crossLen, 0, 0, crossLen,
      ],
      3
    )
  );
  group.add(
    new THREE.LineSegments(
      crossGeo,
      new THREE.LineBasicMaterial({ color: 0x94a3b8, transparent: true, opacity: 0.78 })
    )
  );

  // Observer Line-of-Sight vector along +Z (Earth/Gaia sightline)
  if (showTransitSightline) {
    const losPts = [new THREE.Vector3(0, 0, 0), new THREE.Vector3(0, 0, maxRadius * 1.12)];
    const losLine = new THREE.Line(
      new THREE.BufferGeometry().setFromPoints(losPts),
      new THREE.LineDashedMaterial({
        color: 0x38bdf8,
        dashSize: 0.4,
        gapSize: 0.25,
        transparent: true,
        opacity: 0.45,
      })
    );
    losLine.computeLineDistances();
    group.add(losLine);

    // Small arrowhead chevron at +Z tip
    const zTip = maxRadius * 1.12;
    const arrowGeo = new THREE.BufferGeometry();
    arrowGeo.setAttribute(
      'position',
      new THREE.Float32BufferAttribute(
        [
          0, 0, zTip, -0.24, 0, zTip - 0.55,
          0, 0, zTip, 0.24, 0, zTip - 0.55,
        ],
        3
      )
    );
    group.add(
      new THREE.LineSegments(
        arrowGeo,
        new THREE.LineBasicMaterial({ color: 0x38bdf8, transparent: true, opacity: 0.65 })
      )
    );
  }

  // Line of Apsides (Periastron <-> Apastron) when eccentric
  if (ecc > 0.04 && primaryA > 0) {
    const peri = new THREE.Vector3();
    const apa = new THREE.Vector3();
    keplerPositionInPlane(primaryA, ecc, 0, argPeriastron, inclination, peri);
    keplerPositionInPlane(primaryA, ecc, Math.PI, argPeriastron, inclination, apa);

    const apsisLine = new THREE.Line(
      new THREE.BufferGeometry().setFromPoints([peri, apa]),
      new THREE.LineDashedMaterial({
        color: 0xeab308,
        dashSize: 0.28,
        gapSize: 0.22,
        transparent: true,
        opacity: 0.42,
      })
    );
    apsisLine.computeLineDistances();
    group.add(apsisLine);

    // Subtle geometric tick markers at Periastron (bright amber) & Apastron (muted slate)
    const periTick = new THREE.Mesh(
      new THREE.OctahedronGeometry(0.11, 0),
      new THREE.MeshBasicMaterial({ color: 0xeab308 })
    );
    periTick.position.copy(peri);
    const apaTick = new THREE.Mesh(
      new THREE.OctahedronGeometry(0.09, 0),
      new THREE.MeshBasicMaterial({ color: 0x64748b })
    );
    apaTick.position.copy(apa);
    group.add(periTick, apaTick);
  }

  return group;
}

export const SystemPreview3D = forwardRef<SystemPreview3DHandle, SystemPreview3DProps>(
  ({ detail }, ref) => {
    const mountRef = useRef<HTMLDivElement | null>(null);
    const phaseReadoutRef = useRef<HTMLSpanElement | null>(null);
    const sepReadoutRef = useRef<HTMLSpanElement | null>(null);
    const rvReadoutRef = useRef<HTMLSpanElement | null>(null);

    const [playing, setPlaying] = useState(true);
    const [speed, setSpeed] = useState<number>(1);
    const [showGrid, setShowGrid] = useState(true);
    const [showVectors, setShowVectors] = useState(true);
    const [showHz, setShowHz] = useState(true);
    const [scaleMode, setScaleMode] = useState<'log' | 'real'>('log');
    const [cameraPreset, setCameraPreset] = useState<CameraPreset>('oblique');
    const [expanded, setExpanded] = useState(false);
    const [dockOpen, setDockOpen] = useState(true);
    const [contextLost, setContextLost] = useState(false);
    const [selectedBodyIdx, setSelectedBodyIdx] = useState(0);

    const orbitingDetectedBodies = useMemo<DetectedPlanetaryBody[]>(() => {
      const raw = (detail.dsp.detectedBodies ?? []).filter((b) => b.bodyType !== 'dust_clump');
      return [...raw]
        .sort((a, b) => {
          const ka = a.semiMajorAxisAu ?? (a.periodDays ? a.periodDays / 365.25 : 9999);
          const kb = b.semiMajorAxisAu ?? (b.periodDays ? b.periodDays / 365.25 : 9999);
          return ka - kb;
        })
        .slice(0, 8);
    }, [detail.dsp.detectedBodies]);

    const playingRef = useRef(playing);
    const speedRef = useRef(speed);
    const showGridRef = useRef(showGrid);
    const showVectorsRef = useRef(showVectors);
    const showHzRef = useRef(showHz);
    const selectedBodyIdxRef = useRef(selectedBodyIdx);

    useEffect(() => {
      setSelectedBodyIdx(0);
      selectedBodyIdxRef.current = 0;
    }, [detail.sourceId]);

    useEffect(() => {
      selectedBodyIdxRef.current = selectedBodyIdx;
    }, [selectedBodyIdx]);

    useEffect(() => {
      playingRef.current = playing;
    }, [playing]);
    useEffect(() => {
      speedRef.current = speed;
    }, [speed]);

    // Derived physical summary for observatory header
    const physMeta = useMemo(() => {
      const e = Math.min(0.88, Math.max(0, detail.star.nssOrbit?.eccentricity ?? 0));
      const periodDays =
        detail.dsp.physicalEstimates.orbitalPeriodDays ??
        detail.star.nssOrbit?.periodDays ??
        detail.dsp.blsPeriodDays ??
        detail.nasaMatch.orbitalPeriodDays;
      const aAu = detail.dsp.physicalEstimates.semiMajorAxisAu;
      const m1 = detail.star.massSolar ?? 1.0;
      const m2 =
        detail.dsp.physicalEstimates.companionMinMassSolar ??
        (detail.dsp.physicalEstimates.massMaxEarth
          ? (detail.dsp.physicalEstimates.massMaxEarth / 332946)
          : 0.001);
      // Exact eccentric Keplerian RV semi-amplitude K (km/s) = (2*pi*a*sin(i)) / (P*sqrt(1-e^2)) * (m2 / (m1 + m2))
      const isTransitLike =
        detail.primaryClass === 'transit_planet' ||
        detail.primaryClass === 'eclipsing_binary' ||
        detail.detectedCategories.includes('transit_planet');
      const sinIModel = isTransitLike ? Math.cos(0.025) : Math.cos(0.14);
      const rvK =
        detail.star.nssOrbit?.semiAmplitudeKmS ??
        (periodDays && aAu
          ? ((2 * Math.PI * aAu * 1.4959787e8 * sinIModel) /
              (periodDays * 86400 * Math.sqrt(Math.max(0.05, 1 - e * e)))) *
            (m2 / (m1 + m2))
          : null);
      const sp = spectralTypeFromStar(detail.star.teffK, detail.star.logg, detail.star.bpRp);
      return {
        e,
        periodDays,
        aAu,
        m1,
        m2,
        rvK,
        spectralType: sp.mk,
        spectralDesc: sp.desc,
      };
    }, [detail]);

    const engineRef = useRef<{
      renderer: THREE.WebGLRenderer;
      scene: THREE.Scene;
      camera: THREE.PerspectiveCamera;
      controls: OrbitControls;
      gridGroup: THREE.Group;
      vectorGroup: THREE.Group;
      hzGroup: THREE.Group;
      stepToPhase: (phaseRad: number) => void;
      applyPreset: (preset: CameraPreset) => void;
    } | null>(null);

    useEffect(() => {
      showGridRef.current = showGrid;
      if (engineRef.current) engineRef.current.gridGroup.visible = showGrid;
    }, [showGrid]);

    useEffect(() => {
      showVectorsRef.current = showVectors;
      if (engineRef.current) engineRef.current.vectorGroup.visible = showVectors;
    }, [showVectors]);

    useEffect(() => {
      showHzRef.current = showHz;
      if (engineRef.current) engineRef.current.hzGroup.visible = showHz;
    }, [showHz]);

    useEffect(() => {
      engineRef.current?.applyPreset(cameraPreset);
    }, [cameraPreset]);

    useImperativeHandle(ref, () => ({
      capturePngDataUrl: (width = 960, height = 540) => {
        const eng = engineRef.current;
        if (!eng) return null;
        const { renderer, scene, camera } = eng;
        const prevW = renderer.domElement.clientWidth || 640;
        const prevH = renderer.domElement.clientHeight || 380;
        const prevPixelRatio = renderer.getPixelRatio();

        renderer.setPixelRatio(1);
        renderer.setSize(width, height, false);
        camera.aspect = width / height;
        camera.updateProjectionMatrix();
        renderer.render(scene, camera);
        const dataUrl = renderer.domElement.toDataURL('image/png');

        renderer.setPixelRatio(prevPixelRatio);
        renderer.setSize(prevW, prevH, false);
        camera.aspect = prevW / Math.max(1, prevH);
        camera.updateProjectionMatrix();
        renderer.render(scene, camera);
        return dataUrl;
      },
      captureGifFrames: async (frameCount, width, height, onProgress) => {
        const eng = engineRef.current;
        if (!eng) return [];
        const { renderer, scene, camera, stepToPhase } = eng;

        const prevW = renderer.domElement.clientWidth || 640;
        const prevH = renderer.domElement.clientHeight || 380;
        const prevPixelRatio = renderer.getPixelRatio();

        const scratch = document.createElement('canvas');
        scratch.width = width;
        scratch.height = height;
        const sCtx = scratch.getContext('2d', { willReadFrequently: true });
        if (!sCtx) return [];

        renderer.setPixelRatio(1);
        renderer.setSize(width, height, false);
        camera.aspect = width / height;
        camera.updateProjectionMatrix();

        const frames: ImageData[] = [];
        for (let i = 0; i < frameCount; i++) {
          const phase = (i / frameCount) * Math.PI * 2;
          stepToPhase(phase);
          renderer.render(scene, camera);
          sCtx.clearRect(0, 0, width, height);
          sCtx.drawImage(renderer.domElement, 0, 0, width, height);
          frames.push(sCtx.getImageData(0, 0, width, height));
          onProgress?.(Math.round(((i + 1) / frameCount) * 70));
          await new Promise((r) => setTimeout(r, 0));
        }

        renderer.setPixelRatio(prevPixelRatio);
        renderer.setSize(prevW, prevH, false);
        camera.aspect = prevW / Math.max(1, prevH);
        camera.updateProjectionMatrix();
        renderer.render(scene, camera);
        return frames;
      },
    }));

    useEffect(() => {
      const container = mountRef.current;
      if (!container) return;

      const initW = Math.max(container.clientWidth, 320);
      const initH = Math.max(container.clientHeight, 300);

      const renderer = new THREE.WebGLRenderer({
        antialias: true,
        powerPreference: 'high-performance',
        preserveDrawingBuffer: true,
      });

      const gl = renderer.getContext();
      const dbg = gl.getExtension('WEBGL_debug_renderer_info');
      const gpuName = dbg ? String(gl.getParameter(dbg.UNMASKED_RENDERER_WEBGL)) : '';
      const isSoftwareGl = /SwiftShader|llvmpipe|Software/i.test(gpuName);

      renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, isSoftwareGl ? 1 : 2));
      renderer.setSize(initW, initH);
      renderer.toneMapping = THREE.ACESFilmicToneMapping;
      renderer.toneMappingExposure = 1.0;
      renderer.outputColorSpace = THREE.SRGBColorSpace;
      container.innerHTML = '';
      container.appendChild(renderer.domElement);

      const onContextLost = (e: Event) => {
        e.preventDefault();
        setContextLost(true);
      };
      const onContextRestored = () => setContextLost(false);
      renderer.domElement.addEventListener('webglcontextlost', onContextLost);
      renderer.domElement.addEventListener('webglcontextrestored', onContextRestored);

      const scene = new THREE.Scene();
      scene.background = new THREE.Color(0x04070b);

      const pmrem = new THREE.PMREMGenerator(renderer);
      const envTex = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
      scene.environment = envTex;

      const camera = new THREE.PerspectiveCamera(36, initW / initH, 0.02, 2600);
      const controls = new OrbitControls(camera, renderer.domElement);
      controls.enableDamping = true;
      controls.dampingFactor = 0.06;

      const primaryColor = teffToBlackbodyColor(detail.star.teffK, detail.star.bpRp);

      // Restrained observatory lighting (primary star illumination + minimal ambient fill)
      const ambient = new THREE.AmbientLight(0x16202e, 0.34);
      const starLight = new THREE.PointLight(primaryColor, 3.0, 400, 0.35);
      scene.add(ambient, starLight);

      const shaderMaterials: THREE.ShaderMaterial[] = [];
      const planetMaterials: THREE.ShaderMaterial[] = [];
      const billboards: THREE.Mesh[] = [];

      // Deterministic PRNG seeded by Gaia source_id
      let seed = Number(detail.sourceId.slice(-7)) || 42421;
      const rand = () => {
        seed = (seed * 16807) % 2147483647;
        return (seed - 1) / 2147483646;
      };

      // Subtle deep-field astrometric background stars (far enough outside Real Scale orbits)
      const sfCount = isSoftwareGl ? 450 : 950;
      const sfPos = new Float32Array(sfCount * 3);
      const sfCol = new Float32Array(sfCount * 3);
      const tmpC = new THREE.Color();
      for (let i = 0; i < sfCount; i++) {
        const theta = rand() * Math.PI * 2;
        const phi = Math.acos(2 * rand() - 1);
        const dist = 420 + rand() * 380;
        sfPos[i * 3] = dist * Math.sin(phi) * Math.cos(theta);
        sfPos[i * 3 + 1] = dist * Math.cos(phi);
        sfPos[i * 3 + 2] = dist * Math.sin(phi) * Math.sin(theta);
        const magWeight = 0.25 + Math.pow(rand(), 2.2) * 0.65;
        const tint = rand();
        tmpC.setHex(tint > 0.72 ? 0xcbd5e1 : tint > 0.32 ? 0xe2e8f0 : 0xead8b8);
        sfCol[i * 3] = tmpC.r * magWeight;
        sfCol[i * 3 + 1] = tmpC.g * magWeight;
        sfCol[i * 3 + 2] = tmpC.b * magWeight;
      }
      const sfGeo = new THREE.BufferGeometry();
      sfGeo.setAttribute('position', new THREE.BufferAttribute(sfPos, 3));
      sfGeo.setAttribute('color', new THREE.BufferAttribute(sfCol, 3));
      const sfMat = new THREE.PointsMaterial({
        size: 0.75,
        vertexColors: true,
        transparent: true,
        opacity: 0.55,
      });
      scene.add(new THREE.Points(sfGeo, sfMat));

      // --- Unified Physical AU Scale (Log-AU vs True Linear Real Scale) ---
      const isRealScale = scaleMode === 'real';
      const SOLAR_RADIUS_AU = 0.00465047;
      const EARTH_RADIUS_AU = 0.000042635;

      const estHostRadiusSolar =
        detail.star.radiusSolar && detail.star.radiusSolar > 0
          ? detail.star.radiusSolar
          : Math.pow(Math.max(0.15, detail.star.massSolar ?? 1.0), 0.8);
      const teffForLum = detail.star.teffK ?? 5778;
      const lum = Math.max(
        0.005,
        detail.star.luminositySolar && detail.star.luminositySolar > 0
          ? detail.star.luminositySolar
          : estHostRadiusSolar * estHostRadiusSolar * Math.pow(teffForLum / 5778, 4)
      );

      // Kopparapu et al. conservative Habitable Zone bounds in AU
      const hzInnerAu = Math.max(0.02, 0.95 * Math.sqrt(lum));
      const hzOuterAu = Math.max(hzInnerAu * 1.45, 1.67 * Math.sqrt(lum));

      // Anchor Real Scale so the primary orbit (or HZ inner edge if single star) spans 8.0 scene units
      const refAu = Math.max(0.015, physMeta.aAu ?? hzInnerAu);
      const realUnitsPerAu = 8.0 / refAu;

      const hostRadius = isRealScale
        ? Math.min(2.4, Math.max(0.03, estHostRadiusSolar * SOLAR_RADIUS_AU * realUnitsPerAu))
        : Math.min(1.65, Math.max(0.85, Math.pow(estHostRadiusSolar, 0.3) * 1.12));

      // Single monotonic AU -> scene radius mapper used by ALL bodies AND the Habitable Zone!
      const auToVisualRadius = (au: number): number => {
        const clampedAu = Math.max(0.005, au);
        if (isRealScale) {
          return Math.min(260, Math.max(hostRadius * 1.35, clampedAu * realUnitsPerAu));
        }
        // Smooth monotonic Log-AU curve: 0.01 AU -> ~2.6, 0.08 AU -> ~4.4, 1.0 AU -> ~8.2, 10 AU -> ~12.4, 1000 AU -> ~20.8
        const logScaled = 8.2 + Math.log10(clampedAu) * 3.8;
        return Math.min(26, Math.max(hostRadius + 1.45, logScaled));
      };

      // --- Host Star Assembly ---
      const primaryStarGroup = buildScientificStar(
        hostRadius,
        primaryColor,
        detail.star.teffK,
        seed + 11,
        shaderMaterials
      );
      if (isRealScale && hostRadius < 0.24) {
        const reticle = buildLocatorReticle(primaryColor.getHex(), 0.26);
        billboards.push(reticle);
        primaryStarGroup.add(reticle);
      }
      scene.add(primaryStarGroup);

      // --- Classification Flags ---
      const hasMultiDetectedBodies = orbitingDetectedBodies.length >= 2;
      const isCompact =
        detail.primaryClass === 'compact_binary' ||
        detail.dsp.binaryVetting.compactObjectCandidate ||
        detail.detectedCategories.includes('compact_binary');
      const isBrownDwarf =
        !isCompact &&
        (detail.primaryClass === 'brown_dwarf' ||
          detail.detectedCategories.includes('brown_dwarf'));
      const isPlanet =
        !isBrownDwarf &&
        (detail.primaryClass === 'transit_planet' ||
          detail.primaryClass === 'rv_astrometric_planet' ||
          detail.detectedCategories.includes('transit_planet') ||
          detail.detectedCategories.includes('rv_astrometric_planet') ||
          detail.nasaMatch.matched ||
          orbitingDetectedBodies.some((b) => b.bodyType === 'planet'));
      const isTransit =
        detail.primaryClass === 'transit_planet' ||
        detail.primaryClass === 'eclipsing_binary' ||
        detail.detectedCategories.includes('transit_planet') ||
        orbitingDetectedBodies.some(
          (b) =>
            b.mechanism === 'transit_bls' ||
            b.mechanism === 'transit_bls_multipass' ||
            b.mechanism === 'multi_mechanism'
        );
      const isDust =
        detail.primaryClass === 'dust_dipper' ||
        detail.detectedCategories.includes('dust_dipper') ||
        (detail.dsp.detectedBodies ?? []).some((b) => b.bodyType === 'dust_clump') ||
        (!isBrownDwarf && !isCompact && detail.dsp.spectralAnalysis.infraredExcessIndex > 0.45);

      const ecc = Math.min(0.85, Math.max(0, detail.star.nssOrbit?.eccentricity ?? 0));
      const argPeri = (seed % 360) * (Math.PI / 180) * 0.5;

      interface KeplerOrbiter {
        group: THREE.Object3D;
        a: number;
        e: number;
        argPeri: number;
        inc: number;
        speedMult: number;
        phaseOffset: number;
        selfSpin: number;
        isPrimaryCompanion: boolean;
        bodyIndex?: number;
        realSemiMajorAu?: number;
        realRvK?: number | null;
        hostReflexA?: number;
        radiusVectorLine?: THREE.Line;
        dropLine?: THREE.Line;
      }

      const orbiters: KeplerOrbiter[] = [];
      const vectorGroup = new THREE.Group();
      vectorGroup.visible = showVectorsRef.current;
      scene.add(vectorGroup);

      let primaryOrbitA = auToVisualRadius(physMeta.aAu ?? 0.15);
      let primaryOrbitInc = isTransit ? 0.025 : 0.14;
      let occupiedOuterVisualR = hostRadius * 1.4;

      // Helper to attach dynamic radius vector + vertical inclination drop-line
      const createDynamicLines = (colorHex: number): { radiusVec: THREE.Line; drop: THREE.Line } => {
        const rGeo = new THREE.BufferGeometry();
        rGeo.setAttribute('position', new THREE.BufferAttribute(new Float32Array(6), 3));
        const radiusVec = new THREE.Line(
          rGeo,
          new THREE.LineBasicMaterial({ color: colorHex, transparent: true, opacity: 0.42 })
        );
        const dGeo = new THREE.BufferGeometry();
        dGeo.setAttribute('position', new THREE.BufferAttribute(new Float32Array(6), 3));
        const drop = new THREE.Line(
          dGeo,
          new THREE.LineBasicMaterial({ color: 0x475569, transparent: true, opacity: 0.48 })
        );
        vectorGroup.add(radiusVec, drop);
        return { radiusVec, drop };
      };

      // 1-3. Multi-Body Architecture Mode (2+ detected planetary / substellar / compact bodies)
      if (hasMultiDetectedBodies) {
        const mStar = Math.max(0.15, detail.star.massSolar ?? 1.0);
        const refPeriodDays = Math.max(
          0.25,
          orbitingDetectedBodies[0]?.periodDays ?? physMeta.periodDays ?? 4.0
        );
        let prevBodyOuterVisualR = hostRadius * 1.45;
        let assignedReflex = false;

        orbitingDetectedBodies.forEach((body, idx) => {
          const paletteEntry = MULTI_BODY_PALETTE[idx % MULTI_BODY_PALETTE.length];
          const isBodyCompact = body.bodyType === 'compact_remnant';
          const isBodyBd = body.bodyType === 'brown_dwarf';
          const isBodyTentative = body.vettingStatus === 'tentative_perturber';
          const isBodyTransit =
            body.mechanism === 'transit_bls' ||
            body.mechanism === 'transit_bls_multipass' ||
            body.mechanism === 'multi_mechanism';

          const bodyEcc = Math.min(
            0.85,
            Math.max(0, body.eccentricity ?? (isBodyCompact || isBodyBd ? ecc : idx === 0 ? Math.min(0.2, ecc) : 0.04))
          );
          const bodyAu =
            body.semiMajorAxisAu && body.semiMajorAxisAu > 0
              ? body.semiMajorAxisAu
              : body.periodDays && body.periodDays > 0
                ? Math.cbrt(Math.pow(body.periodDays / 365.25, 2) * mStar)
                : Math.max(0.03, (physMeta.aAu ?? 0.08) * Math.pow(2.15, idx));

          let orbitA = auToVisualRadius(bodyAu);
          if (!isRealScale) {
            const minPeriastron = prevBodyOuterVisualR + 0.92;
            if (orbitA * (1 - bodyEcc) < minPeriastron) {
              orbitA = minPeriastron / Math.max(0.25, 1 - bodyEcc);
            }
          }

          const bodyArgPeri = argPeri + idx * 0.92;
          const bodyInc = isBodyTransit
            ? 0.02 + idx * 0.009
            : isBodyCompact
              ? 0.16
              : 0.09 + (idx % 3) * 0.045;

          const orbitColorHex = isBodyCompact
            ? 0xd9a05b
            : isBodyBd
              ? 0xf97316
              : paletteEntry.hex;

          const bodyPeriod =
            body.periodDays && body.periodDays > 0
              ? body.periodDays
              : Math.pow(Math.max(0.01, bodyAu), 1.5) * (365.25 / Math.sqrt(mStar));
          const speedMult =
            idx === 0
              ? 1.0
              : Math.min(3.2, Math.max(0.12, Math.pow(refPeriodDays / Math.max(0.2, bodyPeriod), 0.55)));

          let hostReflexA: number | undefined;
          let renderOrbitA = orbitA;
          let bodyGroup: THREE.Object3D;

          if (isBodyCompact) {
            const m2Solar = Math.max(1.4, body.massSolar ?? (body.massJupiter ?? 2000) / 1047.57);
            const isBh = m2Solar >= 3.0;
            const { group: remnant, billboard } = buildCompactRemnant(isBh);
            if (isRealScale) {
              remnant.scale.setScalar(0.28);
              const reticle = buildLocatorReticle(0xd9a05b, 0.85);
              billboards.push(reticle);
              remnant.add(reticle);
            }
            billboards.push(billboard);
            bodyGroup = remnant;

            if (!assignedReflex) {
              assignedReflex = true;
              const hostFrac = isRealScale
                ? Math.min(0.88, Math.max(0.08, m2Solar / (mStar + m2Solar)))
                : Math.min(0.65, Math.max(0.18, m2Solar / (mStar + m2Solar)));
              hostReflexA = orbitA * hostFrac;
              renderOrbitA = orbitA * (1 - hostFrac);
              const hostOrbit = buildKeplerOrbitGeometry(
                hostReflexA,
                bodyEcc,
                bodyArgPeri + Math.PI,
                bodyInc,
                primaryColor.getHex(),
                0.48,
                false
              );
              scene.add(hostOrbit);
            }
          } else if (isBodyBd) {
            const bdVisualR = isRealScale
              ? Math.max(0.018, 0.1 * SOLAR_RADIUS_AU * realUnitsPerAu)
              : 0.42;
            const bdGroup = buildBrownDwarf(bdVisualR, seed + 53 + idx * 31);
            if (isRealScale && bdVisualR < 0.22) {
              const reticle = buildLocatorReticle(0xf97316, 0.24);
              billboards.push(reticle);
              bdGroup.add(reticle);
            }
            bodyGroup = bdGroup;
          } else {
            const bodyMassEarth = body.massMaxEarth ?? body.massMinEarth;
            const rpEarth =
              body.radiusEarth ??
              (body.massJupiter && body.massJupiter >= 0.3
                ? Math.min(14.5, 9.5 + Math.log10(1 + body.massJupiter) * 3.0)
                : bodyMassEarth && bodyMassEarth > 10
                  ? Math.min(11.0, Math.pow(bodyMassEarth, 0.32) * 1.45)
                  : isBodyTentative
                    ? 3.8
                    : 4.5);
            const eqTemp =
              body.equilibriumTempK ??
              Math.round(
                (detail.star.teffK ?? 5778) *
                  Math.sqrt(Math.max(0.002, estHostRadiusSolar * SOLAR_RADIUS_AU / (2 * Math.max(0.01, bodyAu))))
              );
            const pVisualR = isRealScale
              ? Math.max(0.012, rpEarth * EARTH_RADIUS_AU * realUnitsPerAu)
              : Math.min(0.48, Math.max(0.16, 0.13 + Math.pow(rpEarth, 0.36) * 0.1));

            const planetGroup = new THREE.Group();
            if (isBodyTentative) {
              // Translucent dynamical perturber marker with orbital reticle
              const ghostMesh = new THREE.Mesh(
                new THREE.SphereGeometry(pVisualR * 0.92, 24, 18),
                new THREE.MeshBasicMaterial({
                  color: orbitColorHex,
                  transparent: true,
                  opacity: 0.34,
                  wireframe: true,
                })
              );
              const coreMesh = new THREE.Mesh(
                new THREE.SphereGeometry(pVisualR * 0.48, 20, 16),
                new THREE.MeshBasicMaterial({
                  color: orbitColorHex,
                  transparent: true,
                  opacity: 0.72,
                })
              );
              planetGroup.add(ghostMesh, coreMesh);
              const reticle = buildLocatorReticle(orbitColorHex, Math.max(0.26, pVisualR * 1.45));
              billboards.push(reticle);
              planetGroup.add(reticle);
            } else {
              const pMat = createExoplanetMaterial(rpEarth, eqTemp, primaryColor, seed + 77 + idx * 41);
              planetMaterials.push(pMat);
              planetGroup.add(new THREE.Mesh(new THREE.SphereGeometry(pVisualR, 32, 24), pMat));

              if (isRealScale && pVisualR < 0.22) {
                const reticle = buildLocatorReticle(orbitColorHex, 0.24);
                billboards.push(reticle);
                planetGroup.add(reticle);
              }

              if (rpEarth > 5.0 && eqTemp < 520) {
                const ringGeo = new THREE.RingGeometry(pVisualR * 1.48, pVisualR * 2.25, 48);
                const ringMat = new THREE.ShaderMaterial({
                  uniforms: {
                    uColor: { value: new THREE.Color(0x94a3b8) },
                  },
                  vertexShader: `
                    varying vec2 vUv;
                    void main() {
                      vUv = uv;
                      gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
                    }
                  `,
                  fragmentShader: `
                    uniform vec3 uColor;
                    varying vec2 vUv;
                    void main() {
                      float r = length(vUv - vec2(0.5)) * 2.0;
                      float bands = 0.55 + 0.45 * sin(r * 42.0);
                      float gap = smoothstep(0.02, 0.05, abs(r - 0.76));
                      float fade = smoothstep(0.42, 0.50, r) * (1.0 - smoothstep(0.92, 1.0, r));
                      gl_FragColor = vec4(uColor, bands * gap * fade * 0.36);
                    }
                  `,
                  transparent: true,
                  side: THREE.DoubleSide,
                  depthWrite: false,
                });
                const ring = new THREE.Mesh(ringGeo, ringMat);
                ring.rotation.x = Math.PI * 0.44;
                ring.rotation.y = 0.22;
                planetGroup.add(ring);
              }
            }
            bodyGroup = planetGroup;
          }

          const orbitLine = buildKeplerOrbitGeometry(
            renderOrbitA,
            bodyEcc,
            bodyArgPeri,
            bodyInc,
            orbitColorHex,
            isBodyTentative ? 0.48 : 0.64,
            isBodyCompact || isBodyTentative
          );
          scene.add(bodyGroup, orbitLine);

          const dynLines = idx < 4 ? createDynamicLines(orbitColorHex) : null;

          // Per-body RV semi-amplitude K (km/s)
          const bodyMassEarthEst = body.massMaxEarth ?? body.massMinEarth;
          const m2SolarEst =
            body.massSolar && body.massSolar > 0
              ? body.massSolar
              : body.massJupiter && body.massJupiter > 0
                ? body.massJupiter / 1047.57
                : bodyMassEarthEst && bodyMassEarthEst > 0
                  ? bodyMassEarthEst / 332946
                  : null;
          const sinI = Math.cos(bodyInc);
          const bodyRvK =
            m2SolarEst !== null && bodyPeriod > 0 && bodyAu > 0
              ? ((2 * Math.PI * bodyAu * 1.4959787e8 * sinI) /
                  (bodyPeriod * 86400 * Math.sqrt(Math.max(0.05, 1 - bodyEcc * bodyEcc)))) *
                (m2SolarEst / (mStar + m2SolarEst))
              : idx === 0
                ? physMeta.rvK
                : null;

          if (idx === 0) {
            primaryOrbitA = Math.max(renderOrbitA, hostReflexA ?? 0);
            primaryOrbitInc = bodyInc;
          }

          orbiters.push({
            group: bodyGroup,
            a: renderOrbitA,
            e: bodyEcc,
            argPeri: bodyArgPeri,
            inc: bodyInc,
            speedMult,
            phaseOffset: isBodyTransit ? Math.PI * 0.35 + idx * 1.15 : 0.25 + idx * 1.4,
            selfSpin: isBodyCompact ? 0.4 : 0.72,
            isPrimaryCompanion: idx === 0,
            bodyIndex: idx,
            realSemiMajorAu: bodyAu,
            realRvK: bodyRvK,
            hostReflexA,
            radiusVectorLine: dynLines?.radiusVec,
            dropLine: dynLines?.drop,
          });

          const outerExtent = Math.max(renderOrbitA, hostReflexA ?? 0) * (1 + bodyEcc);
          prevBodyOuterVisualR = Math.max(prevBodyOuterVisualR, outerExtent);
          occupiedOuterVisualR = Math.max(occupiedOuterVisualR, outerExtent);
        });
      } else {
        // 1. Compact Remnant Companion (Two-Body Barycentric Keplerian System)
        if (isCompact) {
          const isBh =
            detail.dsp.binaryVetting.compactObjectClass === 'black_hole_candidate' ||
            (detail.dsp.physicalEstimates.companionMinMassSolar ?? 0) >= 3.0;
          const { group: remnant, billboard } = buildCompactRemnant(isBh);
          if (isRealScale) {
            remnant.scale.setScalar(0.28);
            const reticle = buildLocatorReticle(0xd9a05b, 0.85);
            billboards.push(reticle);
            remnant.add(reticle);
          }
          billboards.push(billboard);

          const m1 = Math.max(0.2, detail.star.massSolar ?? 1.0);
          const m2 = Math.max(1.4, detail.dsp.physicalEstimates.companionMinMassSolar ?? (isBh ? 8.0 : 1.6));
          const totalSepVisual = auToVisualRadius(physMeta.aAu ?? 1.2);
          const hostFrac = isRealScale
            ? Math.min(0.92, Math.max(0.08, m2 / (m1 + m2)))
            : Math.min(0.74, Math.max(0.22, m2 / (m1 + m2)));
          const hostReflexA = totalSepVisual * hostFrac;
          const remnantA = totalSepVisual * (1 - hostFrac);

          primaryOrbitA = Math.max(hostReflexA, remnantA);
          primaryOrbitInc = 0.18;
          occupiedOuterVisualR = Math.max(occupiedOuterVisualR, totalSepVisual * (1 + ecc));

          const remOrbit = buildKeplerOrbitGeometry(
            remnantA,
            ecc,
            argPeri,
            primaryOrbitInc,
            0xd9a05b,
            0.68,
            true
          );
          const hostOrbit = buildKeplerOrbitGeometry(
            hostReflexA,
            ecc,
            argPeri + Math.PI,
            primaryOrbitInc,
            primaryColor.getHex(),
            0.52,
            false
          );
          scene.add(remnant, remOrbit, hostOrbit);

          const { radiusVec, drop } = createDynamicLines(0xd9a05b);

          orbiters.push({
            group: remnant,
            a: remnantA,
            e: ecc,
            argPeri,
            inc: primaryOrbitInc,
            speedMult: 1.0,
            phaseOffset: 0.35,
            selfSpin: 0.4,
            isPrimaryCompanion: true,
            hostReflexA,
            radiusVectorLine: radiusVec,
            dropLine: drop,
          });
        }

        // 2. Substellar Brown Dwarf Companion (13–80 M_Jup)
        if (isBrownDwarf) {
          const bdAu = physMeta.aAu ?? 0.35;
          const bdOrbitA = auToVisualRadius(bdAu);
          const bdVisualR = isRealScale
            ? Math.max(0.018, 0.1 * SOLAR_RADIUS_AU * realUnitsPerAu)
            : 0.44;
          const bdInc = 0.12;

          primaryOrbitA = bdOrbitA;
          primaryOrbitInc = bdInc;
          occupiedOuterVisualR = Math.max(occupiedOuterVisualR, bdOrbitA * (1 + ecc));

          const bdGroup = buildBrownDwarf(bdVisualR, seed + 53);
          if (isRealScale && bdVisualR < 0.22) {
            const reticle = buildLocatorReticle(0xf97316, 0.24);
            billboards.push(reticle);
            bdGroup.add(reticle);
          }
          const bdOrbitLine = buildKeplerOrbitGeometry(bdOrbitA, ecc, argPeri, bdInc, 0xf97316, 0.68, false);
          scene.add(bdGroup, bdOrbitLine);

          const { radiusVec, drop } = createDynamicLines(0xf97316);
          orbiters.push({
            group: bdGroup,
            a: bdOrbitA,
            e: ecc,
            argPeri,
            inc: bdInc,
            speedMult: 1.0,
            phaseOffset: 0.3,
            selfSpin: 0.85,
            isPrimaryCompanion: true,
            radiusVectorLine: radiusVec,
            dropLine: drop,
          });
        }

        // 3. Exoplanet Candidate (Transiting or RV/Astrometric, < 13 M_Jup)
        if (isPlanet) {
          const rpEarth =
            detail.dsp.physicalEstimates.planetRadiusEarth ??
            detail.nasaMatch.planetRadiusEarth ??
            (detail.primaryClass === 'rv_astrometric_planet' ? 10.5 : 5.5);
          const eqTemp =
            detail.dsp.physicalEstimates.equilibriumTempK ??
            detail.nasaMatch.equilibriumTempK ??
            780;
          const pVisualR = isRealScale
            ? Math.max(0.012, rpEarth * EARTH_RADIUS_AU * realUnitsPerAu)
            : Math.min(0.54, Math.max(0.18, 0.14 + Math.pow(rpEarth, 0.38) * 0.11));
          const aAu = physMeta.aAu ?? 0.08;
          const orbitA = auToVisualRadius(aAu);

          if (!isCompact) {
            primaryOrbitA = orbitA;
            primaryOrbitInc = isTransit ? 0.02 : 0.14;
          }
          occupiedOuterVisualR = Math.max(occupiedOuterVisualR, orbitA * (1 + ecc));

          const planetGroup = new THREE.Group();
          const pMat = createExoplanetMaterial(rpEarth, eqTemp, primaryColor, seed + 77);
          planetMaterials.push(pMat);
          planetGroup.add(new THREE.Mesh(new THREE.SphereGeometry(pVisualR, 36, 28), pMat));

          if (isRealScale && pVisualR < 0.22) {
            const reticle = buildLocatorReticle(0x10b981, 0.24);
            billboards.push(reticle);
            planetGroup.add(reticle);
          }

          // Subtle optical-depth rings only for cool giant planets
          if (rpEarth > 5.0 && eqTemp < 520) {
            const ringGeo = new THREE.RingGeometry(pVisualR * 1.48, pVisualR * 2.25, 64);
            const ringMat = new THREE.ShaderMaterial({
              uniforms: {
                uColor: { value: new THREE.Color(0x94a3b8) },
              },
              vertexShader: `
                varying vec2 vUv;
                void main() {
                  vUv = uv;
                  gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
                }
              `,
              fragmentShader: `
                uniform vec3 uColor;
                varying vec2 vUv;
                void main() {
                  float r = length(vUv - vec2(0.5)) * 2.0;
                  float bands = 0.55 + 0.45 * sin(r * 42.0);
                  float gap = smoothstep(0.02, 0.05, abs(r - 0.76));
                  float fade = smoothstep(0.42, 0.50, r) * (1.0 - smoothstep(0.92, 1.0, r));
                  gl_FragColor = vec4(uColor, bands * gap * fade * 0.36);
                }
              `,
              transparent: true,
              side: THREE.DoubleSide,
              depthWrite: false,
            });
            const ring = new THREE.Mesh(ringGeo, ringMat);
            ring.rotation.x = Math.PI * 0.44;
            ring.rotation.y = 0.22;
            planetGroup.add(ring);
          }

          const pOrbitLine = buildKeplerOrbitGeometry(
            orbitA,
            ecc,
            argPeri,
            isTransit ? 0.02 : 0.14,
            0x10b981,
            0.62,
            false
          );
          scene.add(planetGroup, pOrbitLine);

          const { radiusVec, drop } = createDynamicLines(0x10b981);

          orbiters.push({
            group: planetGroup,
            a: orbitA,
            e: ecc,
            argPeri,
            inc: isTransit ? 0.02 : 0.14,
            speedMult: 1.0,
            phaseOffset: isTransit ? Math.PI * 0.35 : 0.2,
            selfSpin: 0.75,
            isPrimaryCompanion: !isCompact,
            radiusVectorLine: radiusVec,
            dropLine: drop,
          });
        }
      }

      // 4. Circumstellar Dust / Debris Extinction Disk (physically scaled AU annulus + prograde Keplerian shear)
      let dustGroup: THREE.Group | null = null;
      let dustInnerPoints: THREE.Points | null = null;
      let dustOuterPoints: THREE.Points | null = null;
      let dustOuterSpanR = 0;
      if (isDust) {
        const dustSublimationAu = Math.max(0.025, 0.07 * Math.sqrt(lum));
        const dustAnchorAu =
          detail.primaryClass === 'dust_dipper' && physMeta.aAu && physMeta.aAu >= 0.15
            ? physMeta.aAu
            : Math.max(dustSublimationAu * 1.8, hzInnerAu * 0.45, 0.28);
        const dustInnerAu = Math.max(dustSublimationAu, dustAnchorAu * 0.72);
        const dustOuterAu = Math.max(dustInnerAu * 2.35, dustAnchorAu * 2.15);

        const dustInnerR = Math.max(hostRadius * 1.75, auToVisualRadius(dustInnerAu));
        const dustOuterR = Math.max(
          dustInnerR + (isRealScale ? Math.max(hostRadius * 1.35, dustInnerR * 0.58) : 2.1),
          auToVisualRadius(dustOuterAu)
        );
        const dustMidR = dustInnerR + (dustOuterR - dustInnerR) * 0.44;
        const dustWidth = Math.max(0.4, dustOuterR - dustInnerR);
        dustOuterSpanR = dustOuterR;
        occupiedOuterVisualR = Math.max(occupiedOuterVisualR, dustOuterR * 1.04);

        const warmDust = new THREE.Color(0xd98b43);
        const midDust = new THREE.Color(0xa67349);
        const coolDust = new THREE.Color(0x695f58);

        const buildDustLayer = (
          count: number,
          rMin: number,
          rMax: number,
          clumpFrac: number,
          clumpCenterAngle: number,
          opacity: number,
          sizeFactor: number
        ): THREE.Points => {
          const dPos = new Float32Array(count * 3);
          const dCol = new Float32Array(count * 3);
          const layerSpan = Math.max(0.25, rMax - rMin);

          for (let i = 0; i < count; i++) {
            const u = rand();
            const angle =
              u < clumpFrac
                ? clumpCenterAngle + (rand() + rand() - 1) * 0.82
                : rand() * Math.PI * 2;
            const radialFrac = Math.pow(rand(), 0.88);
            const dist = rMin + radialFrac * layerSpan;
            // Physical flared disk scale height H(r) ~ 0.068 * r
            const scaleHeight = dist * 0.068;
            const yGauss = (rand() + rand() + rand() - 1.5) * scaleHeight;

            dPos[i * 3] = Math.cos(angle) * dist;
            dPos[i * 3 + 1] = yGauss;
            dPos[i * 3 + 2] = Math.sin(angle) * dist;

            const normR = Math.max(0, Math.min(1, (dist - dustInnerR) / dustWidth));
            if (normR < 0.45) {
              tmpC.copy(warmDust).lerp(midDust, normR / 0.45);
            } else {
              tmpC.copy(midDust).lerp(coolDust, (normR - 0.45) / 0.55);
            }
            const brightness = 0.78 + rand() * 0.28;
            dCol[i * 3] = Math.min(1, tmpC.r * brightness);
            dCol[i * 3 + 1] = Math.min(1, tmpC.g * brightness);
            dCol[i * 3 + 2] = Math.min(1, tmpC.b * brightness);
          }

          const dGeo = new THREE.BufferGeometry();
          dGeo.setAttribute('position', new THREE.BufferAttribute(dPos, 3));
          dGeo.setAttribute('color', new THREE.BufferAttribute(dCol, 3));
          const ptSize = Math.max(0.055, Math.min(0.24, dustOuterR * sizeFactor));
          const dMat = new THREE.PointsMaterial({
            size: ptSize,
            vertexColors: true,
            transparent: true,
            opacity,
            depthWrite: false,
          });
          return new THREE.Points(dGeo, dMat);
        };

        dustGroup = new THREE.Group();
        // Match orbital plane inclination convention from keplerPositionInPlane: y = +z*sin(i) => rotation.x = -inc
        dustGroup.rotation.x = -primaryOrbitInc;

        const innerCount = isSoftwareGl ? 520 : 1250;
        const outerCount = isSoftwareGl ? 480 : 1150;
        dustInnerPoints = buildDustLayer(innerCount, dustInnerR, dustMidR, 0.44, 0.65, 0.64, 0.0145);
        dustOuterPoints = buildDustLayer(outerCount, dustMidR * 0.96, dustOuterR, 0.24, 2.1, 0.46, 0.0165);
        dustGroup.add(dustInnerPoints, dustOuterPoints);
        scene.add(dustGroup);
      }

      // 5. Hierarchical Multiple-Star System Companions (strictly non-crossing & ordered by semi-major axis)
      const companions = detail.dsp.multipleSystem?.resolvedCompanions ?? [];
      const nonCompactCompanions = companions
        .filter((c) => c.componentType !== 'compact_remnant')
        .sort((a, b) => (a.projectedSepAu || 999) - (b.projectedSepAu || 999));

      let prevCompApastronR = occupiedOuterVisualR;
      let prevCompAu = physMeta.aAu ?? 0;

      nonCompactCompanions.slice(0, 10).forEach((comp, idx) => {
        const compColor = teffToBlackbodyColor(comp.teffK, comp.bpRp);
        const compMass = Math.max(0.08, comp.massSolar ?? 0.65);
        const estCompRadiusSolar = Math.pow(compMass, 0.8);
        const compR = isRealScale
          ? Math.min(2.0, Math.max(0.025, estCompRadiusSolar * SOLAR_RADIUS_AU * realUnitsPerAu))
          : Math.min(1.05, Math.max(0.42, Math.pow(compMass, 0.34) * 0.76));

        const compStar = buildScientificStar(
          compR,
          compColor,
          comp.teffK,
          seed + 100 + idx * 37,
          shaderMaterials
        );
        if (isRealScale && compR < 0.22) {
          const reticle = buildLocatorReticle(compColor.getHex(), 0.25);
          billboards.push(reticle);
          compStar.add(reticle);
        }

        const isInner = comp.componentType !== 'resolved_comoving';
        const isFirstAndNoPrimary = !isCompact && !isBrownDwarf && !isPlanet && idx === 0;

        // Use true measured separation AU for primary inner binary, and enforce dynamically stable hierarchical ratio (>= 3.5x) for outer stars
        let compAu =
          isFirstAndNoPrimary && physMeta.aAu && physMeta.aAu > 0
            ? physMeta.aAu
            : comp.projectedSepAu && comp.projectedSepAu > 0
              ? comp.projectedSepAu
              : isInner
                ? Math.max(0.08, prevCompAu > 0 ? prevCompAu * 4.2 : 0.12)
                : Math.max(5.0, prevCompAu > 0 ? prevCompAu * 4.5 : 8.0 * Math.pow(3, idx));

        if (!isFirstAndNoPrimary && prevCompAu > 0 && compAu < prevCompAu * 3.2) {
          compAu = prevCompAu * 3.8;
        }

        // True eccentricity for primary inner companion; realistic moderate eccentricity for outer hierarchical stars
        const compEcc = isFirstAndNoPrimary
          ? ecc
          : isInner
            ? Math.min(0.45, 0.14 + (idx % 3) * 0.08)
            : 0.18 + (idx % 3) * 0.09;

        let compA = auToVisualRadius(compAu);
        // Guarantee non-crossing visual orbits: periastron a*(1-e) must strictly clear previous orbit's apastron!
        const minClearPeriastron = prevCompApastronR + (isRealScale ? Math.max(0.6, compR * 3.0) : 2.15);
        if (!isFirstAndNoPrimary && compA * (1 - compEcc) < minClearPeriastron) {
          compA = minClearPeriastron / Math.max(0.25, 1 - compEcc);
        }

        const compInc = isFirstAndNoPrimary
          ? isTransit
            ? 0.025
            : 0.09
          : (idx % 2 === 0 ? 1 : -1) * (0.08 + (idx % 4) * 0.07);
        const compArgP = isFirstAndNoPrimary ? argPeri : argPeri + idx * 1.25;

        // Apply true two-body barycentric reflex motion for inner stellar binaries (M2 >= 0.08 M_sun)
        let hostReflexA: number | undefined;
        let renderCompA = compA;
        if (isFirstAndNoPrimary && compMass >= 0.08) {
          const m1 = Math.max(0.15, detail.star.massSolar ?? 1.0);
          const hostFrac = isRealScale
            ? Math.min(0.85, Math.max(0.06, compMass / (m1 + compMass)))
            : Math.min(0.55, Math.max(0.15, compMass / (m1 + compMass)));
          hostReflexA = compA * hostFrac;
          renderCompA = compA * (1 - hostFrac);
          const hostOrbitLine = buildKeplerOrbitGeometry(
            hostReflexA,
            compEcc,
            compArgP + Math.PI,
            compInc,
            primaryColor.getHex(),
            0.48,
            false
          );
          scene.add(hostOrbitLine);
        }

        const compOrbitLine = buildKeplerOrbitGeometry(
          renderCompA,
          compEcc,
          compArgP,
          compInc,
          isInner ? 0xd9a05b : 0x64748b,
          isInner ? 0.58 : 0.38,
          !isInner
        );
        scene.add(compStar, compOrbitLine);

        if (isFirstAndNoPrimary) {
          primaryOrbitA = Math.max(renderCompA, hostReflexA ?? 0);
          primaryOrbitInc = compInc;
        }

        // Keplerian speed ordering: outer stars ALWAYS orbit slower than inner stars (~ a^-1.5 compressed smoothly)
        const baseRefAu = Math.max(0.02, physMeta.aAu ?? compAu);
        const speedMult = isFirstAndNoPrimary
          ? 1.0
          : Math.max(0.12, Math.min(0.85, Math.pow(baseRefAu / Math.max(baseRefAu, compAu), 0.45)));

        const dynLines = idx < 3 ? createDynamicLines(isInner ? 0xd9a05b : 0x64748b) : null;

        orbiters.push({
          group: compStar,
          a: renderCompA,
          e: compEcc,
          argPeri: compArgP,
          inc: compInc,
          speedMult,
          phaseOffset: (idx * Math.PI * 2) / Math.max(3, nonCompactCompanions.length) + 0.55,
          selfSpin: 0.45,
          isPrimaryCompanion: isFirstAndNoPrimary,
          hostReflexA,
          radiusVectorLine: dynLines?.radiusVec,
          dropLine: dynLines?.drop,
        });

        prevCompApastronR = Math.max(prevCompApastronR, Math.max(renderCompA, hostReflexA ?? 0) * (1 + compEcc));
        prevCompAu = Math.max(prevCompAu, compAu);
      });

      // --- Conservative Kopparapu Habitable Zone mapped through the EXACT SAME AU scale ---
      const hzInner = isRealScale
        ? Math.min(280, Math.max(hostRadius * 1.5, hzInnerAu * realUnitsPerAu))
        : auToVisualRadius(hzInnerAu);
      const hzOuter = isRealScale
        ? Math.min(340, Math.max(hzInner * 1.35, hzOuterAu * realUnitsPerAu))
        : Math.max(hzInner + 0.9, auToVisualRadius(hzOuterAu));

      const hzGroup = new THREE.Group();
      hzGroup.visible = showHzRef.current;

      const hzBand = new THREE.Mesh(
        new THREE.RingGeometry(hzInner, hzOuter, 96),
        new THREE.MeshBasicMaterial({
          color: 0x10b981,
          transparent: true,
          opacity: 0.045,
          side: THREE.DoubleSide,
          depthWrite: false,
        })
      );
      hzBand.rotation.x = -Math.PI / 2;
      hzGroup.add(hzBand);

      const hzInnerEdge = buildKeplerOrbitGeometry(hzInner, 0, 0, 0, 0x10b981, 0.34, true);
      const hzOuterEdge = buildKeplerOrbitGeometry(hzOuter, 0, 0, 0, 0x10b981, 0.24, true);
      hzGroup.add(hzInnerEdge, hzOuterEdge);
      scene.add(hzGroup);

      // --- Equatorial Astrometric Coordinate Grid & Vectors ---
      const maxOrbiterSpan = Math.max(
        8.5,
        dustOuterSpanR > 0 ? dustOuterSpanR + 1.5 : 0,
        ...orbiters.map((o) => o.a * (1 + o.e) + 1.5)
      );
      const maxSystemSpan = isRealScale
        ? Math.max(maxOrbiterSpan, Math.min(hzOuter + 1.5, Math.max(primaryOrbitA, dustOuterSpanR) * 3.8 + 4))
        : Math.max(10.5, maxOrbiterSpan, hzOuter + 1.4);
      const cameraMaxExtent = Math.max(
        maxSystemSpan,
        hzOuter + 4,
        dustOuterSpanR > 0 ? dustOuterSpanR + 4 : 0,
        ...orbiters.map((o) => o.a * (1 + o.e) + 4)
      );

      controls.minDistance = isRealScale ? Math.max(0.08, hostRadius * 2.2) : 3.5;
      controls.maxDistance = Math.max(95, cameraMaxExtent * 4.2);

      const gridGroup = buildPolarCoordinateGrid(maxSystemSpan);
      gridGroup.visible = showGridRef.current;
      scene.add(gridGroup);

      const staticVectors = buildAstrometricVectors(
        maxSystemSpan,
        ecc,
        primaryOrbitA,
        argPeri,
        primaryOrbitInc,
        isTransit || isPlanet || isDust || isBrownDwarf
      );
      vectorGroup.add(staticVectors);

      // --- Camera Projection Presets ---
      const applyPreset = (preset: CameraPreset) => {
        const frameSpan = isRealScale ? Math.max(9.5, Math.min(maxSystemSpan, primaryOrbitA * 2.2 + 3.5)) : maxSystemSpan;
        if (preset === 'transit') {
          _camPos.set(0, frameSpan * 0.08, frameSpan * 1.88);
        } else if (preset === 'polar') {
          _camPos.set(0, frameSpan * 2.35, 0.02);
        } else {
          _camPos.set(frameSpan * 1.18, frameSpan * 0.88, frameSpan * 1.48);
        }
        camera.position.copy(_camPos);
        _targetVec.set(0, 0, 0);
        controls.target.copy(_targetVec);
        controls.update();
      };

      applyPreset(cameraPreset);

      // --- Ephemeris Stepper (Keplerian True Anomaly Solver) ---
      let simPhase = 0;
      let frameCounter = 0;
      const realSemiMajorAu = physMeta.aAu ?? 0.1;
      const realRvK = physMeta.rvK;

      const stepToPhase = (phaseRad: number) => {
        primaryStarGroup.rotation.y = phaseRad * 0.18;

        for (const sMat of shaderMaterials) {
          sMat.uniforms.uTime.value = phaseRad;
        }

        let hostX = 0;
        let hostY = 0;
        let hostZ = 0;
        let activePhaseFrac = ((phaseRad / (Math.PI * 2)) % 1 + 1) % 1;
        let activeSepAu = realSemiMajorAu;
        let activeRvKmS: number | null = null;

        for (const o of orbiters) {
          const meanAnomaly = phaseRad * o.speedMult + o.phaseOffset;
          const E = solveKepler(meanAnomaly, o.e);
          const rVisual = keplerPositionInPlane(o.a, o.e, E, o.argPeri, o.inc, _bodyPos);
          o.group.position.copy(_bodyPos);
          o.group.rotation.y = phaseRad * o.selfSpin;

          if (o.hostReflexA) {
            keplerPositionInPlane(o.hostReflexA, o.e, E, o.argPeri + Math.PI, o.inc, _starWorldPos);
            hostX = _starWorldPos.x;
            hostY = _starWorldPos.y;
            hostZ = _starWorldPos.z;
          }

          // Update instantaneous radius vector (barycenter -> body) & inclination drop-line
          if (o.radiusVectorLine) {
            const attr = o.radiusVectorLine.geometry.getAttribute('position') as THREE.BufferAttribute;
            _linePos[0] = 0;
            _linePos[1] = 0;
            _linePos[2] = 0;
            _linePos[3] = _bodyPos.x;
            _linePos[4] = _bodyPos.y;
            _linePos[5] = _bodyPos.z;
            attr.set(_linePos);
            attr.needsUpdate = true;
          }
          if (o.dropLine) {
            const attr = o.dropLine.geometry.getAttribute('position') as THREE.BufferAttribute;
            _linePos[0] = _bodyPos.x;
            _linePos[1] = _bodyPos.y;
            _linePos[2] = _bodyPos.z;
            _linePos[3] = _bodyPos.x;
            _linePos[4] = 0;
            _linePos[5] = _bodyPos.z;
            attr.set(_linePos);
            attr.needsUpdate = true;
          }

          const isSelectedForReadout = hasMultiDetectedBodies
            ? o.bodyIndex === selectedBodyIdxRef.current ||
              (selectedBodyIdxRef.current >= orbitingDetectedBodies.length && o.bodyIndex === 0)
            : o.isPrimaryCompanion;

          if (isSelectedForReadout) {
            const targetSemiMajorAu = o.realSemiMajorAu ?? realSemiMajorAu;
            const targetRvK = o.realRvK !== undefined ? o.realRvK : realRvK;
            activePhaseFrac = ((meanAnomaly / (Math.PI * 2)) % 1 + 1) % 1;
            activeSepAu = targetSemiMajorAu * (rVisual / Math.max(0.01, o.a));
            if (targetRvK !== null) {
              // True anomaly nu for RV curve: v_r = K * [cos(nu + omega) + e cos(omega)]
              const nu =
                2 *
                Math.atan2(
                  Math.sqrt(1 + o.e) * Math.sin(E / 2),
                  Math.sqrt(1 - o.e) * Math.cos(E / 2)
                );
              activeRvKmS = targetRvK * (Math.cos(nu + o.argPeri) + o.e * Math.cos(o.argPeri));
            }
          }
        }

        primaryStarGroup.position.set(hostX, hostY, hostZ);
        starLight.position.set(hostX, hostY, hostZ);

        // Keep exoplanet terminator shader synced with instantaneous host star position
        for (const pMat of planetMaterials) {
          pMat.uniforms.uStarPos.value.set(hostX, hostY, hostZ);
        }

        if (dustGroup) {
          dustGroup.position.set(hostX, hostY, hostZ);
          // Negative Y rotation in Three.js moves +X -> +Z -> -X -> -Z (prograde, matching keplerPositionInPlane)
          if (dustInnerPoints) dustInnerPoints.rotation.y = -phaseRad * 0.52;
          if (dustOuterPoints) dustOuterPoints.rotation.y = -phaseRad * 0.24;
        }

        // Direct DOM ephemeris update (every 4th frame, zero React re-renders)
        frameCounter++;
        if (frameCounter % 4 === 0) {
          if (phaseReadoutRef.current) {
            phaseReadoutRef.current.textContent = activePhaseFrac.toFixed(3);
          }
          if (sepReadoutRef.current) {
            sepReadoutRef.current.textContent =
              hasMultiDetectedBodies || physMeta.aAu !== null ? `${activeSepAu.toFixed(4)} AU` : '—';
          }
          if (rvReadoutRef.current) {
            rvReadoutRef.current.textContent =
              activeRvKmS !== null
                ? `${activeRvKmS >= 0 ? '+' : ''}${activeRvKmS.toFixed(2)} km/s`
                : '—';
          }
        }
      };

      stepToPhase(0);

      engineRef.current = {
        renderer,
        scene,
        camera,
        controls,
        gridGroup,
        vectorGroup,
        hzGroup,
        stepToPhase,
        applyPreset,
      };

      const ro = new ResizeObserver((entries) => {
        for (const entry of entries) {
          const w = Math.max(240, Math.floor(entry.contentRect.width));
          const h = Math.max(240, Math.floor(entry.contentRect.height));
          renderer.setSize(w, h);
          camera.aspect = w / h;
          camera.updateProjectionMatrix();
        }
      });
      ro.observe(container);

      // Software-WebGL-safe frame pacing
      let disposed = false;
      let rafId = 0;
      let timerId: ReturnType<typeof setTimeout> | null = null;
      let lastTs = performance.now();

      const afterDraw = (fn: () => void) => {
        if (isSoftwareGl) {
          timerId = setTimeout(() => {
            if (!disposed) rafId = requestAnimationFrame(fn);
          }, 40);
        } else {
          rafId = requestAnimationFrame(fn);
        }
      };

      const tick = (now: number) => {
        if (disposed) return;
        const dt = Math.min(0.05, (now - lastTs) / 1000);
        lastTs = now;

        if (playingRef.current) {
          simPhase += dt * 0.55 * speedRef.current;
          stepToPhase(simPhase);
        }
        controls.update();

        // Keep photon-ring lensing billboards facing camera
        for (const bb of billboards) {
          bb.quaternion.copy(camera.quaternion);
        }

        renderer.render(scene, camera);
        afterDraw(() => tick(performance.now()));
      };

      rafId = requestAnimationFrame(tick);

      return () => {
        disposed = true;
        cancelAnimationFrame(rafId);
        if (timerId !== null) clearTimeout(timerId);
        ro.disconnect();
        controls.dispose();
        renderer.domElement.removeEventListener('webglcontextlost', onContextLost);
        renderer.domElement.removeEventListener('webglcontextrestored', onContextRestored);

        scene.traverse((obj) => {
          if (obj instanceof THREE.Mesh || obj instanceof THREE.Line || obj instanceof THREE.Points) {
            obj.geometry?.dispose();
            const mats = Array.isArray(obj.material) ? obj.material : [obj.material];
            for (const m of mats) m?.dispose();
          }
        });
        envTex.dispose();
        pmrem.dispose();
        renderer.dispose();
        engineRef.current = null;
      };
    }, [detail, physMeta, scaleMode, orbitingDetectedBodies]);

    const mult = detail.dsp.multipleSystem;
    const activeFocusedBody =
      orbitingDetectedBodies.length >= 2
        ? orbitingDetectedBodies[selectedBodyIdx] ?? orbitingDetectedBodies[0]
        : null;

    return (
      <section className="relative border border-[#1C2633] bg-[#04070B]">
        {/* Observatory Viewport Header Strip */}
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[#1C2633] bg-[#0B1016] px-4 py-2.5">
          <div className="min-w-0">
            <div className="flex flex-wrap items-center gap-2">
              <Compass className="h-4 w-4 text-emerald-400" />
              <h3 className="font-display text-sm font-semibold text-slate-100">
                Keplerian Orbital &amp; Astrometric Model
              </h3>
              <span className="font-mono text-[11px] text-slate-600">·</span>
              <span className="font-mono text-xs text-emerald-400">
                {formatClassLabel(detail.primaryClass)}
              </span>
              <span className="font-mono text-[11px] text-slate-600">·</span>
              <span className="font-mono text-xs text-slate-200" title={physMeta.spectralDesc}>
                {physMeta.spectralType} ({physMeta.spectralDesc})
              </span>
              {orbitingDetectedBodies.length >= 2 && (
                <>
                  <span className="font-mono text-[11px] text-slate-600">·</span>
                  <span className="font-mono text-xs text-cyan-400">
                    {orbitingDetectedBodies.length} orbiting bodies
                  </span>
                </>
              )}
              {mult && mult.multiplicityOrder >= 2 && (
                <>
                  <span className="font-mono text-[11px] text-slate-600">·</span>
                  <span className="font-mono text-xs text-amber-400">
                    {mult.multiplicityLabel} ({mult.multiplicityOrder}★)
                  </span>
                </>
              )}
            </div>
            <p className="mt-0.5 font-mono text-[11px] tabular-nums text-slate-400">
              Teff {fmt(detail.star.teffK, 0, ' K')} · R★ {fmt(detail.star.radiusSolar, 2, ' R☉')} · M★{' '}
              {fmt(detail.star.massSolar, 2, ' M☉')} · P = {fmt(physMeta.periodDays, 4, ' d')} · e ={' '}
              {physMeta.e.toFixed(3)} · a = {fmt(physMeta.aAu, 4, ' AU')}
            </p>
            {orbitingDetectedBodies.length >= 2 && (
              <div className="mt-2 flex flex-wrap items-center gap-1.5">
                <span className="font-mono text-[10px] uppercase tracking-wider text-slate-500">
                  Ephemeris Focus:
                </span>
                {orbitingDetectedBodies.map((body, idx) => {
                  const palette = MULTI_BODY_PALETTE[idx % MULTI_BODY_PALETTE.length];
                  const colorHex =
                    body.bodyType === 'compact_remnant'
                      ? '#d9a05b'
                      : body.bodyType === 'brown_dwarf'
                        ? '#f97316'
                        : palette.css;
                  const active = idx === selectedBodyIdx;
                  return (
                    <button
                      key={`${body.designation}-${idx}`}
                      onClick={() => setSelectedBodyIdx(idx)}
                      className={`inline-flex items-center gap-1.5 border px-2 py-0.5 font-mono text-[10px] tabular-nums transition-colors ${
                        active
                          ? 'border-emerald-500/70 bg-emerald-950/50 text-slate-100'
                          : 'border-[#1C2633] bg-[#0D131B] text-slate-400 hover:border-slate-600 hover:text-slate-200'
                      }`}
                    >
                      <span
                        className="inline-block h-2 w-2"
                        style={{ backgroundColor: colorHex }}
                      />
                      <span className="font-semibold">{body.designation}</span>
                      <span className="text-slate-500">
                        {body.periodDays
                          ? `${body.periodDays < 10 ? body.periodDays.toFixed(2) : body.periodDays.toFixed(1)}d`
                          : body.semiMajorAxisAu
                            ? `${body.semiMajorAxisAu.toFixed(2)} AU`
                            : body.vettingStatus === 'tentative_perturber'
                              ? 'perturber'
                              : 'orbit'}
                      </span>
                    </button>
                  );
                })}
              </div>
            )}
          </div>

          <button
            onClick={() => setExpanded((v) => !v)}
            className="inline-flex items-center gap-1.5 border border-[#1C2633] bg-[#111822] px-2.5 py-1.5 font-mono text-[11px] text-slate-300 transition-colors hover:border-emerald-500/60"
            title={expanded ? 'Compact Height' : 'Expand 3D Viewport'}
          >
            {expanded ? <Minimize2 className="h-3.5 w-3.5" /> : <Maximize2 className="h-3.5 w-3.5" />}
            <span>{expanded ? 'Compact' : 'Expand'}</span>
          </button>
        </div>

        {/* Isolated WebGL Mount Container */}
        <div
          className={`relative w-full transition-all duration-200 ${
            expanded ? 'h-[560px]' : 'h-[390px]'
          }`}
        >
          <div ref={mountRef} className="h-full w-full cursor-crosshair" />

          {contextLost && (
            <div className="absolute inset-0 flex items-center justify-center bg-[#05070A] font-mono text-xs text-amber-400">
              WebGL context paused — restoring astrometric renderer...
            </div>
          )}

          {/* Top-Left Minimal Live Ephemeris Telemetry Block (solid dark instrument plate, zero blur) */}
          <div className="pointer-events-none absolute left-3 top-3 border border-[#1C2633] bg-[#0B1016]/95 px-2.5 py-1.5 font-mono text-[10px] tabular-nums text-slate-400">
            <div className="flex items-center gap-3">
              {activeFocusedBody && (
                <>
                  <span className="font-semibold text-cyan-400">
                    Body {activeFocusedBody.designation}
                  </span>
                  <span className="text-slate-700">|</span>
                </>
              )}
              <span>
                φ <strong ref={phaseReadoutRef} className="text-slate-100">0.000</strong>
              </span>
              <span className="text-slate-700">|</span>
              <span>
                r(t) <strong ref={sepReadoutRef} className="text-emerald-400">—</strong>
              </span>
              <span className="text-slate-700">|</span>
              <span>
                v_r <strong ref={rvReadoutRef} className="text-amber-400">—</strong>
              </span>
            </div>
          </div>

          {/* Top-Right Frame Orientation Legend */}
          <div className="pointer-events-none absolute right-3 top-3 hidden border border-[#1C2633] bg-[#0B1016]/95 px-2.5 py-1.5 font-mono text-[10px] text-slate-400 sm:block">
            <span className="text-slate-300">+</span> Barycenter ·{' '}
            <span className="text-sky-400">---▶</span> Observer LOS ·{' '}
            <span className="text-emerald-400">---</span> HZ Bounds
          </div>

          {/* Collapsible Bottom Instrument Dock (solid #0B1016, zero backdrop-blur) */}
          <div className="pointer-events-auto absolute bottom-3 left-3 right-3 flex items-end justify-between gap-2">
            <div className="border border-[#1C2633] bg-[#0B1016] px-2.5 py-1.5">
              <div className="flex flex-wrap items-center gap-2">
                <button
                  onClick={() => setDockOpen((o) => !o)}
                  className="inline-flex items-center gap-1 font-mono text-[11px] text-slate-300 hover:text-emerald-400"
                >
                  <SlidersHorizontal className="h-3 w-3 text-emerald-400" />
                  <span>Controls</span>
                  {dockOpen ? <ChevronDown className="h-3 w-3" /> : <ChevronUp className="h-3 w-3" />}
                </button>

                {dockOpen && (
                  <>
                    <span className="text-slate-700">|</span>
                    <SettingTip
                      title={playing ? 'Pause Orbital Animation' : 'Resume Orbital Animation'}
                      tip="Pauses or resumes the live Keplerian orbital solver."
                    >
                      <button
                        onClick={() => setPlaying((p) => !p)}
                        className="inline-flex items-center gap-1 bg-[#111822] px-2 py-0.5 font-mono text-[11px] text-slate-200 hover:text-emerald-400"
                      >
                        {playing ? <Pause className="h-3 w-3" /> : <Play className="h-3 w-3" />}
                        <span>{playing ? 'Pause' : 'Step'}</span>
                      </button>
                    </SettingTip>

                    <SettingTip
                      title="Orbital Playback Speed"
                      tip="Scales how fast orbital phase advances in the 3D simulator (0.25× slow inspection, 1× standard, 3× fast sweep)."
                    >
                      <div className="flex items-center gap-1">
                        {[0.25, 1, 3].map((s) => (
                          <button
                            key={s}
                            onClick={() => setSpeed(s)}
                            className={`px-1.5 py-0.5 font-mono text-[11px] tabular-nums ${
                              speed === s
                                ? 'bg-emerald-600 font-semibold text-slate-950'
                                : 'bg-[#111822] text-slate-400 hover:text-slate-200'
                            }`}
                          >
                            {s}×
                          </button>
                        ))}
                      </div>
                    </SettingTip>

                    <span className="text-slate-700">|</span>
                    <div className="flex items-center gap-1">
                      {(
                        [
                          [
                            'oblique',
                            'Oblique 3/4',
                            'Angled 3D Observatory View',
                            'Default 3/4 perspective showing orbital inclination, vertical drop-lines, and dust-disk flare.',
                          ],
                          [
                            'transit',
                            'Transit LOS',
                            'Edge-On Line-of-Sight View',
                            'Positions the camera along Earth/Gaia’s line of sight so you can watch transiting bodies cross in front of the host star.',
                          ],
                          [
                            'polar',
                            'Polar XY',
                            'Top-Down Orbital Plane View',
                            'Looks straight down from above the orbital north pole to inspect orbit eccentricity, apastron/periastron, and Habitable Zone alignment.',
                          ],
                        ] as const
                      ).map(([id, label, tipTitle, tipText]) => (
                        <SettingTip key={id} title={tipTitle} tip={tipText}>
                          <button
                            onClick={() => setCameraPreset(id)}
                            className={`px-2 py-0.5 font-mono text-[11px] ${
                              cameraPreset === id
                                ? 'bg-emerald-600 font-semibold text-slate-950'
                                : 'bg-[#111822] text-slate-400 hover:text-slate-200'
                            }`}
                          >
                            {label}
                          </button>
                        </SettingTip>
                      ))}
                    </div>

                    <span className="text-slate-700">|</span>
                    <div className="flex items-center gap-1">
                      <SettingTip
                        title="Logarithmic AU Spacing"
                        tip="Compresses huge orbital distances logarithmically and enlarges bodies slightly so inner planets, dust clouds, and wide outer stars are all visible together."
                      >
                        <button
                          onClick={() => setScaleMode('log')}
                          className={`px-2 py-0.5 font-mono text-[11px] ${
                            scaleMode === 'log'
                              ? 'bg-emerald-600 font-semibold text-slate-950'
                              : 'bg-[#111822] text-slate-400 hover:text-slate-200'
                          }`}
                        >
                          Log-AU
                        </button>
                      </SettingTip>
                      <SettingTip
                        title="True Linear Physical Scale"
                        tip="Renders exact linear AU distances and proportional star/planet radii. Planets look tiny at true scale—scroll to zoom in or follow the locator reticles."
                      >
                        <button
                          onClick={() => setScaleMode('real')}
                          className={`px-2 py-0.5 font-mono text-[11px] ${
                            scaleMode === 'real'
                              ? 'bg-amber-500 font-semibold text-slate-950'
                              : 'bg-[#111822] text-slate-400 hover:text-slate-200'
                          }`}
                        >
                          Real Scale
                        </button>
                      </SettingTip>
                    </div>

                    <span className="text-slate-700">|</span>
                    <SettingTip
                      title="Equatorial Polar Coordinate Grid"
                      tip="Toggles the reference ecliptic plane circles and cardinal axes centered on the system barycenter."
                    >
                      <button
                        onClick={() => setShowGrid((v) => !v)}
                        className={`px-1.5 py-0.5 font-mono text-[11px] ${
                          showGrid ? 'text-emerald-400' : 'text-slate-500'
                        }`}
                      >
                        Grid: {showGrid ? 'ON' : 'OFF'}
                      </button>
                    </SettingTip>
                    <SettingTip
                      title="Astrometric Vectors & Drop-Lines"
                      tip="Toggles live barycenter radius vectors, vertical orbital inclination drop-lines, and the sky Observer Line-of-Sight arrow."
                    >
                      <button
                        onClick={() => setShowVectors((v) => !v)}
                        className={`px-1.5 py-0.5 font-mono text-[11px] ${
                          showVectors ? 'text-emerald-400' : 'text-slate-500'
                        }`}
                      >
                        Vectors: {showVectors ? 'ON' : 'OFF'}
                      </button>
                    </SettingTip>
                    <SettingTip
                      title="Kopparapu Conservative Habitable Zone"
                      tip="Toggles the green ring showing where a rocky planet around this host star could sustain liquid surface water based on the star's luminosity."
                    >
                      <button
                        onClick={() => setShowHz((v) => !v)}
                        className={`px-1.5 py-0.5 font-mono text-[11px] ${
                          showHz ? 'text-emerald-400' : 'text-slate-500'
                        }`}
                      >
                        HZ: {showHz ? 'ON' : 'OFF'}
                      </button>
                    </SettingTip>

                    <SettingTip
                      title="Reset Camera Framing"
                      tip="Snaps the 3D camera back to the default framing for the currently selected view preset."
                    >
                      <button
                        onClick={() => engineRef.current?.applyPreset(cameraPreset)}
                        className="inline-flex items-center gap-1 bg-[#111822] px-1.5 py-0.5 font-mono text-[11px] text-slate-400 hover:text-slate-100"
                      >
                        <RotateCcw className="h-3 w-3" />
                      </button>
                    </SettingTip>
                  </>
                )}
              </div>
            </div>

            <div className="hidden border border-[#1C2633] bg-[#0B1016] px-2.5 py-1.5 font-mono text-[10px] text-slate-500 lg:block">
              {scaleMode === 'real'
                ? 'True Linear Scale (exact AU & body radii proportions · scroll to zoom)'
                : 'Unified Log-AU spacing · Kopparapu HZ · Claret limb-darkening'}
            </div>
          </div>
        </div>
      </section>
    );
  }
);

SystemPreview3D.displayName = 'SystemPreview3D';
