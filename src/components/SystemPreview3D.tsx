import React, {
  forwardRef,
  useEffect,
  useImperativeHandle,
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
  Orbit,
  SlidersHorizontal,
  ChevronDown,
  ChevronUp,
} from 'lucide-react';
import type { CandidateDetail } from '../shared/types.ts';
import { fmt, formatClassLabel } from '../lib/api.ts';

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

type CameraPreset = 'overview' | 'transit' | 'top';

// Module-level scratch vectors to keep render loop allocation-free
const _camPos = new THREE.Vector3();
const _targetVec = new THREE.Vector3();

function teffToColorHex(teffK: number | null, bpRp: number | null): number {
  const t = teffK ?? (bpRp !== null ? 5600 / (0.62 + 0.36 * Math.max(-0.2, bpRp)) : 5750);
  if (t >= 11000) return 0x9bb8ff; // B-type blue-white
  if (t >= 7600) return 0xcad8ff; // A-type white-blue
  if (t >= 6100) return 0xf4f6ff; // F-type crisp white
  if (t >= 5200) return 0xffe6a3; // G-type solar gold
  if (t >= 3900) return 0xffb36b; // K-type warm amber
  return 0xff7043; // M-type crimson-orange dwarf
}

function createStarSurfaceTexture(baseHex: number, seed: number): THREE.CanvasTexture {
  const canvas = document.createElement('canvas');
  canvas.width = 512;
  canvas.height = 256;
  const ctx = canvas.getContext('2d');
  if (!ctx) return new THREE.CanvasTexture(canvas);

  const base = new THREE.Color(baseHex);
  const dark = base.clone().multiplyScalar(0.55);
  const bright = base.clone().lerp(new THREE.Color(0xffffff), 0.45);

  ctx.fillStyle = `#${base.getHexString()}`;
  ctx.fillRect(0, 0, canvas.width, canvas.height);

  // Deterministic pseudo-random convective cells + active sunspots
  let s = Math.abs(Math.floor(seed)) % 99991 || 1337;
  const rand = () => {
    s = (s * 16807) % 2147483647;
    return (s - 1) / 2147483646;
  };

  for (let i = 0; i < 420; i++) {
    const x = rand() * canvas.width;
    const y = rand() * canvas.height;
    const r = 4 + rand() * 18;
    const isBright = rand() > 0.38;
    const g = ctx.createRadialGradient(x, y, 0, x, y, r);
    const col = isBright ? bright : dark;
    g.addColorStop(0, `rgba(${Math.round(col.r * 255)},${Math.round(col.g * 255)},${Math.round(col.b * 255)},0.34)`);
    g.addColorStop(1, 'rgba(0,0,0,0)');
    ctx.fillStyle = g;
    ctx.beginPath();
    ctx.arc(x, y, r, 0, Math.PI * 2);
    ctx.fill();
  }

  // Subtle limb-darkening polar gradient
  const grad = ctx.createLinearGradient(0, 0, 0, canvas.height);
  grad.addColorStop(0, 'rgba(0,0,0,0.32)');
  grad.addColorStop(0.25, 'rgba(0,0,0,0)');
  grad.addColorStop(0.75, 'rgba(0,0,0,0)');
  grad.addColorStop(1, 'rgba(0,0,0,0.32)');
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, canvas.width, canvas.height);

  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.ClampToEdgeWrapping;
  return tex;
}

function createCoronaSpriteTexture(colorHex: number): THREE.CanvasTexture {
  const canvas = document.createElement('canvas');
  canvas.width = 256;
  canvas.height = 256;
  const ctx = canvas.getContext('2d');
  if (ctx) {
    const col = new THREE.Color(colorHex);
    const r = Math.round(col.r * 255);
    const g = Math.round(col.g * 255);
    const b = Math.round(col.b * 255);
    const grad = ctx.createRadialGradient(128, 128, 10, 128, 128, 126);
    grad.addColorStop(0, `rgba(255,255,255,0.95)`);
    grad.addColorStop(0.22, `rgba(${r},${g},${b},0.65)`);
    grad.addColorStop(0.55, `rgba(${r},${g},${b},0.16)`);
    grad.addColorStop(1, 'rgba(0,0,0,0)');
    ctx.fillStyle = grad;
    ctx.fillRect(0, 0, 256, 256);
  }
  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

function createPlanetSurfaceTexture(
  radiusEarth: number,
  eqTempK: number | null,
  seed: number
): { map: THREE.CanvasTexture; atmosphereHex: number; hasRings: boolean } {
  const canvas = document.createElement('canvas');
  canvas.width = 512;
  canvas.height = 256;
  const ctx = canvas.getContext('2d');
  let s = Math.abs(Math.floor(seed)) % 99991 || 7919;
  const rand = () => {
    s = (s * 16807) % 2147483647;
    return (s - 1) / 2147483646;
  };

  const temp = eqTempK ?? 600;
  let atmosphereHex = 0x38bdf8;
  let hasRings = false;

  if (ctx) {
    if (radiusEarth > 7.5) {
      // Gas Giant or Hot Jupiter
      const isHot = temp > 1050;
      atmosphereHex = isHot ? 0xf97316 : 0xfbbf24;
      hasRings = !isHot && temp < 720;
      const palette = isHot
        ? ['#2b1410', '#7c2d12', '#c2410c', '#ea580c', '#fbbf24', '#451a03']
        : ['#1e293b', '#92400e', '#d97706', '#fde68a', '#78350f', '#cbd5e1'];

      const bandCount = 22;
      for (let i = 0; i < bandCount; i++) {
        const y0 = (i / bandCount) * canvas.height;
        const h = canvas.height / bandCount + 2;
        ctx.fillStyle = palette[i % palette.length];
        ctx.fillRect(0, y0, canvas.width, h);
      }
      // Turbulent zonal eddies & storm ovals
      for (let i = 0; i < 65; i++) {
        const x = rand() * canvas.width;
        const y = rand() * canvas.height;
        const rx = 12 + rand() * 38;
        const ry = 3 + rand() * 8;
        ctx.fillStyle = isHot ? 'rgba(255,214,130,0.22)' : 'rgba(255,248,230,0.25)';
        ctx.beginPath();
        ctx.ellipse(x, y, rx, ry, 0, 0, Math.PI * 2);
        ctx.fill();
      }
    } else if (radiusEarth > 2.4) {
      // Ice Giant / Sub-Neptune
      atmosphereHex = 0x10b981;
      hasRings = temp < 450;
      const palette = ['#082f49', '#0e7490', '#14b8a6', '#2dd4bf', '#164e63', '#38bdf8'];
      for (let i = 0; i < 18; i++) {
        const y0 = (i / 18) * canvas.height;
        ctx.fillStyle = palette[i % palette.length];
        ctx.fillRect(0, y0, canvas.width, canvas.height / 18 + 2);
      }
      for (let i = 0; i < 40; i++) {
        ctx.fillStyle = 'rgba(209,250,229,0.18)';
        ctx.beginPath();
        ctx.ellipse(rand() * canvas.width, rand() * canvas.height, 20 + rand() * 35, 3 + rand() * 5, 0, 0, Math.PI * 2);
        ctx.fill();
      }
    } else {
      // Rocky Super-Earth / Terrestrial
      const isLava = temp > 850;
      const isTemperate = temp >= 210 && temp <= 350;
      atmosphereHex = isLava ? 0xef4444 : isTemperate ? 0x10b981 : 0x94a3b8;
      ctx.fillStyle = isLava ? '#1c1917' : isTemperate ? '#0c4a6e' : '#334155';
      ctx.fillRect(0, 0, canvas.width, canvas.height);

      for (let i = 0; i < 140; i++) {
        const x = rand() * canvas.width;
        const y = rand() * canvas.height;
        const r = 6 + rand() * 24;
        ctx.fillStyle = isLava
          ? rand() > 0.65
            ? 'rgba(249,115,22,0.72)'
            : 'rgba(68,64,60,0.6)'
          : isTemperate
            ? rand() > 0.35
              ? 'rgba(16,185,129,0.55)'
              : 'rgba(217,119,6,0.45)'
            : 'rgba(148,163,184,0.45)';
        ctx.beginPath();
        ctx.arc(x, y, r, 0, Math.PI * 2);
        ctx.fill();
      }
    }
  }

  const map = new THREE.CanvasTexture(canvas);
  map.colorSpace = THREE.SRGBColorSpace;
  map.wrapS = THREE.RepeatWrapping;
  return { map, atmosphereHex, hasRings };
}

function createOrbitLine(radius: number, colorHex: number, opacity: number, inclinationRad = 0): THREE.LineLoop {
  const segments = 128;
  const pts: THREE.Vector3[] = [];
  for (let i = 0; i < segments; i++) {
    const a = (i / segments) * Math.PI * 2;
    pts.push(new THREE.Vector3(Math.cos(a) * radius, 0, Math.sin(a) * radius));
  }
  const geo = new THREE.BufferGeometry().setFromPoints(pts);
  const mat = new THREE.LineBasicMaterial({
    color: colorHex,
    transparent: true,
    opacity,
  });
  const loop = new THREE.LineLoop(geo, mat);
  loop.rotation.x = inclinationRad;
  return loop;
}

function buildStarGroup(
  radius: number,
  colorHex: number,
  seed: number,
  texturesToDispose: THREE.Texture[]
): THREE.Group {
  const group = new THREE.Group();
  const surfaceTex = createStarSurfaceTexture(colorHex, seed);
  const coronaTex = createCoronaSpriteTexture(colorHex);
  texturesToDispose.push(surfaceTex, coronaTex);

  // Part 1: Photosphere core with convective granulation
  const coreGeo = new THREE.SphereGeometry(radius, 40, 32);
  const coreMat = new THREE.MeshStandardMaterial({
    map: surfaceTex,
    emissive: new THREE.Color(colorHex),
    emissiveMap: surfaceTex,
    emissiveIntensity: 1.55,
    roughness: 0.45,
    metalness: 0.0,
  });
  const coreMesh = new THREE.Mesh(coreGeo, coreMat);
  coreMesh.name = 'star_core';
  group.add(coreMesh);

  // Part 2: Limb-darkened chromosphere shell
  const chromoGeo = new THREE.SphereGeometry(radius * 1.045, 32, 24);
  const chromoMat = new THREE.MeshBasicMaterial({
    color: colorHex,
    transparent: true,
    opacity: 0.24,
    blending: THREE.AdditiveBlending,
    depthWrite: false,
  });
  group.add(new THREE.Mesh(chromoGeo, chromoMat));

  // Part 3: Additive radial corona glow sprite
  const spriteMat = new THREE.SpriteMaterial({
    map: coronaTex,
    color: colorHex,
    transparent: true,
    opacity: 0.85,
    blending: THREE.AdditiveBlending,
    depthWrite: false,
  });
  const sprite = new THREE.Sprite(spriteMat);
  sprite.scale.set(radius * 4.4, radius * 4.4, 1);
  group.add(sprite);

  return group;
}

function buildCompactRemnantGroup(
  isBlackHole: boolean,
  texturesToDispose: THREE.Texture[]
): THREE.Group {
  const group = new THREE.Group();

  // Part 1: Event Horizon or Neutron Star crust
  const coreRadius = isBlackHole ? 0.58 : 0.34;
  const coreGeo = new THREE.SphereGeometry(coreRadius, 36, 28);
  const coreMat = isBlackHole
    ? new THREE.MeshBasicMaterial({ color: 0x020305 })
    : new THREE.MeshStandardMaterial({
        color: 0xe0f2fe,
        emissive: 0x38bdf8,
        emissiveIntensity: 2.4,
        roughness: 0.2,
      });
  group.add(new THREE.Mesh(coreGeo, coreMat));

  // Part 2: Photon ring
  const photonGeo = new THREE.TorusGeometry(coreRadius * 1.18, 0.045, 16, 64);
  const photonMat = new THREE.MeshBasicMaterial({
    color: isBlackHole ? 0xfef08a : 0x7dd3fc,
    transparent: true,
    opacity: 0.92,
    blending: THREE.AdditiveBlending,
  });
  const photonRing = new THREE.Mesh(photonGeo, photonMat);
  photonRing.rotation.x = Math.PI * 0.48;
  group.add(photonRing);

  // Part 3: Glowing accretion disk (outer + inner hot torus)
  const diskGeo = new THREE.RingGeometry(coreRadius * 1.45, coreRadius * 4.2, 64);
  const diskCanvas = document.createElement('canvas');
  diskCanvas.width = 256;
  diskCanvas.height = 32;
  const ctx = diskCanvas.getContext('2d');
  if (ctx) {
    const grad = ctx.createLinearGradient(0, 0, 256, 0);
    grad.addColorStop(0, isBlackHole ? 'rgba(255,250,220,0.95)' : 'rgba(186,230,253,0.95)');
    grad.addColorStop(0.3, isBlackHole ? 'rgba(245,158,11,0.85)' : 'rgba(56,189,248,0.8)');
    grad.addColorStop(0.75, isBlackHole ? 'rgba(180,83,9,0.42)' : 'rgba(14,116,144,0.35)');
    grad.addColorStop(1, 'rgba(0,0,0,0)');
    ctx.fillStyle = grad;
    ctx.fillRect(0, 0, 256, 32);
  }
  const diskTex = new THREE.CanvasTexture(diskCanvas);
  diskTex.colorSpace = THREE.SRGBColorSpace;
  texturesToDispose.push(diskTex);

  const diskMat = new THREE.MeshBasicMaterial({
    color: isBlackHole ? 0xf59e0b : 0x38bdf8,
    transparent: true,
    opacity: 0.72,
    side: THREE.DoubleSide,
    blending: THREE.AdditiveBlending,
    depthWrite: false,
  });
  const disk = new THREE.Mesh(diskGeo, diskMat);
  disk.rotation.x = Math.PI * 0.46;
  disk.name = 'accretion_disk';
  group.add(disk);

  // Part 4: Gravitational lensing vertical halo ring
  const lensGeo = new THREE.TorusGeometry(coreRadius * 1.65, 0.06, 12, 64);
  const lensMat = new THREE.MeshBasicMaterial({
    color: isBlackHole ? 0xf59e0b : 0x38bdf8,
    transparent: true,
    opacity: 0.45,
    blending: THREE.AdditiveBlending,
    depthWrite: false,
  });
  const lensRing = new THREE.Mesh(lensGeo, lensMat);
  lensRing.rotation.y = Math.PI * 0.15;
  group.add(lensRing);

  // Part 5 & 6: Relativistic polar jets
  const jetGeo = new THREE.ConeGeometry(0.18, 3.6, 18, 1, true);
  const jetMat = new THREE.MeshBasicMaterial({
    color: isBlackHole ? 0xfde047 : 0x38bdf8,
    transparent: true,
    opacity: 0.28,
    side: THREE.DoubleSide,
    blending: THREE.AdditiveBlending,
    depthWrite: false,
  });
  const topJet = new THREE.Mesh(jetGeo, jetMat);
  topJet.position.y = 2.0;
  topJet.rotation.x = Math.PI;
  const botJet = new THREE.Mesh(jetGeo, jetMat);
  botJet.position.y = -2.0;
  group.add(topJet, botJet);

  return group;
}

export const SystemPreview3D = forwardRef<SystemPreview3DHandle, SystemPreview3DProps>(
  ({ detail }, ref) => {
    const mountRef = useRef<HTMLDivElement | null>(null);
    const [playing, setPlaying] = useState(true);
    const [speed, setSpeed] = useState<number>(1);
    const [showOrbits, setShowOrbits] = useState(true);
    const [showHz, setShowHz] = useState(true);
    const [cameraPreset, setCameraPreset] = useState<CameraPreset>('overview');
    const [expanded, setExpanded] = useState(false);
    const [dockOpen, setDockOpen] = useState(true);
    const [contextLost, setContextLost] = useState(false);

    const playingRef = useRef(playing);
    const speedRef = useRef(speed);
    const showOrbitsRef = useRef(showOrbits);
    const showHzRef = useRef(showHz);

    useEffect(() => {
      playingRef.current = playing;
    }, [playing]);
    useEffect(() => {
      speedRef.current = speed;
    }, [speed]);

    const engineRef = useRef<{
      renderer: THREE.WebGLRenderer;
      scene: THREE.Scene;
      camera: THREE.PerspectiveCamera;
      controls: OrbitControls;
      orbitLines: THREE.Object3D[];
      hzMesh: THREE.Mesh | null;
      stepToPhase: (phaseRad: number) => void;
      applyPreset: (preset: CameraPreset) => void;
    } | null>(null);

    useEffect(() => {
      showOrbitsRef.current = showOrbits;
      if (engineRef.current) {
        engineRef.current.orbitLines.forEach((l) => {
          l.visible = showOrbits;
        });
      }
    }, [showOrbits]);

    useEffect(() => {
      showHzRef.current = showHz;
      if (engineRef.current?.hzMesh) {
        engineRef.current.hzMesh.visible = showHz;
      }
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
          // Yield to browser paint loop between frames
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
      renderer.toneMappingExposure = 1.05;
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

      const camera = new THREE.PerspectiveCamera(42, initW / initH, 0.1, 260);
      const controls = new OrbitControls(camera, renderer.domElement);
      controls.enableDamping = true;
      controls.dampingFactor = 0.06;
      controls.minDistance = 4.5;
      controls.maxDistance = 68;

      // Balanced studio + astrophysical lighting
      const ambient = new THREE.AmbientLight(0x1e293b, 0.55);
      const starLight = new THREE.PointLight(
        teffToColorHex(detail.star.teffK, detail.star.bpRp),
        3.2,
        110,
        0.4
      );
      const rimLight = new THREE.DirectionalLight(0x38bdf8, 0.45);
      rimLight.position.set(-14, 10, -16);
      scene.add(ambient, starLight, rimLight);

      const texturesToDispose: THREE.Texture[] = [];
      const orbitLines: THREE.Object3D[] = [];

      // Deep background starfield
      const starFieldCount = isSoftwareGl ? 700 : 1600;
      const sfPositions = new Float32Array(starFieldCount * 3);
      const sfColors = new Float32Array(starFieldCount * 3);
      let seed = Number(detail.sourceId.slice(-6)) || 4242;
      const rand = () => {
        seed = (seed * 16807) % 2147483647;
        return (seed - 1) / 2147483646;
      };
      const tmpCol = new THREE.Color();
      for (let i = 0; i < starFieldCount; i++) {
        const theta = rand() * Math.PI * 2;
        const phi = Math.acos(2 * rand() - 1);
        const dist = 85 + rand() * 80;
        sfPositions[i * 3] = dist * Math.sin(phi) * Math.cos(theta);
        sfPositions[i * 3 + 1] = dist * Math.cos(phi);
        sfPositions[i * 3 + 2] = dist * Math.sin(phi) * Math.sin(theta);
        const tint = rand();
        tmpCol.setHex(tint > 0.7 ? 0xbfdbfe : tint > 0.35 ? 0xf8fafc : 0xfde68a);
        sfColors[i * 3] = tmpCol.r;
        sfColors[i * 3 + 1] = tmpCol.g;
        sfColors[i * 3 + 2] = tmpCol.b;
      }
      const sfGeo = new THREE.BufferGeometry();
      sfGeo.setAttribute('position', new THREE.BufferAttribute(sfPositions, 3));
      sfGeo.setAttribute('color', new THREE.BufferAttribute(sfColors, 3));
      const sfMat = new THREE.PointsMaterial({
        size: 0.42,
        vertexColors: true,
        transparent: true,
        opacity: 0.72,
      });
      scene.add(new THREE.Points(sfGeo, sfMat));

      // --- Assemble Astrophysical System from Real Gaia Data ---
      const primaryColor = teffToColorHex(detail.star.teffK, detail.star.bpRp);
      const hostRadius = Math.min(2.15, Math.max(0.95, Math.pow(detail.star.radiusSolar ?? 1.0, 0.32) * 1.35));
      const primaryStarGroup = buildStarGroup(primaryColor ? hostRadius : 1.35, primaryColor, seed + 11, texturesToDispose);
      scene.add(primaryStarGroup);

      // Habitable Zone translucent emerald annulus
      const lum = Math.max(0.05, detail.star.luminositySolar ?? Math.pow((detail.star.teffK ?? 5750) / 5778, 4));
      const hzInner = Math.min(14, Math.max(3.4, 4.4 * Math.pow(lum, 0.2)));
      const hzOuter = hzInner * 1.48;
      const hzGeo = new THREE.RingGeometry(hzInner, hzOuter, 72);
      const hzMat = new THREE.MeshBasicMaterial({
        color: 0x10b981,
        transparent: true,
        opacity: 0.085,
        side: THREE.DoubleSide,
        depthWrite: false,
      });
      const hzMesh = new THREE.Mesh(hzGeo, hzMat);
      hzMesh.rotation.x = -Math.PI / 2;
      hzMesh.visible = showHzRef.current;
      scene.add(hzMesh);

      const isCompact =
        detail.primaryClass === 'compact_binary' ||
        detail.dsp.binaryVetting.compactObjectCandidate ||
        detail.detectedCategories.includes('compact_binary');
      const isPlanet =
        detail.primaryClass === 'transit_planet' ||
        detail.primaryClass === 'rv_astrometric_planet' ||
        detail.detectedCategories.includes('transit_planet') ||
        detail.detectedCategories.includes('rv_astrometric_planet') ||
        detail.nasaMatch.matched;
      const isDust =
        detail.primaryClass === 'dust_dipper' ||
        detail.detectedCategories.includes('dust_dipper') ||
        detail.dsp.spectralAnalysis.infraredExcessIndex > 0.28;

      // Dynamic Orbiters Registry
      interface OrbiterEntry {
        group: THREE.Object3D;
        radius: number;
        speedMult: number;
        phaseOffset: number;
        inclination: number;
        selfSpin: number;
        barycentricHostShift?: number;
      }
      const orbiters: OrbiterEntry[] = [];

      // 1. Compact Remnant Companion (Black Hole / Neutron Star)
      if (isCompact) {
        const isBh = detail.dsp.binaryVetting.compactObjectClass === 'black_hole_candidate' ||
          (detail.dsp.physicalEstimates.companionMinMassSolar ?? 0) >= 3.0;
        const remnant = buildCompactRemnantGroup(isBh, texturesToDispose);
        const orbitR = 5.8;
        const line = createOrbitLine(orbitR, 0xeab308, 0.55);
        line.visible = showOrbitsRef.current;
        scene.add(remnant, line);
        orbitLines.push(line);

        // Host star orbit ring around shared barycenter
        const hostLine = createOrbitLine(1.5, primaryColor, 0.35);
        hostLine.visible = showOrbitsRef.current;
        scene.add(hostLine);
        orbitLines.push(hostLine);

        orbiters.push({
          group: remnant,
          radius: orbitR,
          speedMult: 1,
          phaseOffset: 0.4,
          inclination: 0.08,
          selfSpin: 1.8,
          barycentricHostShift: 1.5,
        });
      }

      // 2. Exoplanet Candidate (Transiting or RV/Astrometric)
      if (isPlanet) {
        const rpEarth =
          detail.dsp.physicalEstimates.planetRadiusEarth ??
          detail.nasaMatch.planetRadiusEarth ??
          (detail.primaryClass === 'rv_astrometric_planet' ? 11.2 : 6.0);
        const eqTemp = detail.dsp.physicalEstimates.equilibriumTempK ?? detail.nasaMatch.equilibriumTempK ?? 780;
        const pVisualR = Math.min(0.72, Math.max(0.22, 0.16 + Math.pow(rpEarth, 0.42) * 0.14));
        const aAu = detail.dsp.physicalEstimates.semiMajorAxisAu ?? 0.08;
        const orbitR = Math.min(10.5, Math.max(3.2, 3.2 + Math.log10(Math.max(0.02, aAu) * 50) * 3.4));

        const planetGroup = new THREE.Group();
        const { map, atmosphereHex, hasRings } = createPlanetSurfaceTexture(rpEarth, eqTemp, seed + 77);
        texturesToDispose.push(map);

        const pBody = new THREE.Mesh(
          new THREE.SphereGeometry(pVisualR, 32, 24),
          new THREE.MeshStandardMaterial({
            map,
            roughness: 0.72,
            metalness: 0.08,
          })
        );
        planetGroup.add(pBody);

        // Atmospheric rim shell
        const atmo = new THREE.Mesh(
          new THREE.SphereGeometry(pVisualR * 1.09, 28, 20),
          new THREE.MeshBasicMaterial({
            color: atmosphereHex,
            transparent: true,
            opacity: 0.22,
            blending: THREE.AdditiveBlending,
            depthWrite: false,
          })
        );
        planetGroup.add(atmo);

        // Planetary rings for cool giants
        if (hasRings) {
          const rGeo = new THREE.RingGeometry(pVisualR * 1.45, pVisualR * 2.35, 48);
          const rMat = new THREE.MeshStandardMaterial({
            color: 0xe2e8f0,
            transparent: true,
            opacity: 0.55,
            side: THREE.DoubleSide,
            roughness: 0.85,
          });
          const ring = new THREE.Mesh(rGeo, rMat);
          ring.rotation.x = Math.PI * 0.42;
          ring.rotation.y = 0.25;
          planetGroup.add(ring);
        }

        const line = createOrbitLine(orbitR, 0x10b981, 0.62, 0.03);
        line.visible = showOrbitsRef.current;
        scene.add(planetGroup, line);
        orbitLines.push(line);

        orbiters.push({
          group: planetGroup,
          radius: orbitR,
          speedMult: 1,
          phaseOffset: 0,
          inclination: 0.03,
          selfSpin: 1.4,
        });
      }

      // 3. Circumstellar Dust / Exocometary Debris Clumps (InstancedMesh)
      let dustMesh: THREE.InstancedMesh | null = null;
      if (isDust) {
        const dustCount = isSoftwareGl ? 150 : 280;
        const clumpGeo = new THREE.DodecahedronGeometry(0.11, 0);
        const clumpMat = new THREE.MeshStandardMaterial({
          color: 0xd97706,
          roughness: 0.9,
          metalness: 0.1,
        });
        dustMesh = new THREE.InstancedMesh(clumpGeo, clumpMat, dustCount);
        dustMesh.frustumCulled = false;

        const dummy = new THREE.Object3D();
        const col = new THREE.Color();
        for (let i = 0; i < dustCount; i++) {
          // Asymmetric clumping density (denser arc on one side to illustrate dipper asymmetry)
          const baseAngle = rand() * Math.PI * 2;
          const angle = i < dustCount * 0.45 ? baseAngle * 0.35 + 0.4 : baseAngle;
          const dist = 4.6 + rand() * 3.4;
          const yOff = (rand() - 0.5) * 0.65;
          dummy.position.set(Math.cos(angle) * dist, yOff, Math.sin(angle) * dist);
          dummy.rotation.set(rand() * 3, rand() * 3, rand() * 3);
          const sc = 0.45 + rand() * 1.4;
          dummy.scale.set(sc * 1.3, sc * 0.8, sc);
          dummy.updateMatrix();
          dustMesh.setMatrixAt(i, dummy.matrix);
          col.setHex(rand() > 0.4 ? 0xb45309 : 0x78716c);
          dustMesh.setColorAt(i, col);
        }
        dustMesh.instanceMatrix.needsUpdate = true;
        if (dustMesh.instanceColor) dustMesh.instanceColor.needsUpdate = true;
        scene.add(dustMesh);
      }

      // 4. Hierarchical Multiple-Star System Companions (Binary -> Triple -> Quadruple -> Octuple+!)
      const companions = detail.dsp.multipleSystem?.resolvedCompanions ?? [];
      const nonCompactCompanions = companions.filter((c) => c.componentType !== 'compact_remnant');
      nonCompactCompanions.slice(0, 10).forEach((comp, idx) => {
        const compColor = teffToColorHex(comp.teffK, comp.bpRp);
        const compR = Math.min(1.35, Math.max(0.45, Math.pow(comp.massSolar ?? 0.6, 0.35) * 0.92));
        const compStar = buildStarGroup(compR, compColor, seed + 100 + idx * 37, texturesToDispose);

        // Logarithmic hierarchical spacing so close inner pairs & wide 50,000 AU stars all fit cleanly in viewport
        const isInner = comp.componentType !== 'resolved_comoving';
        const orbitR = isInner ? 4.4 : Math.min(26, 7.6 + idx * 2.55);
        const inc = (idx % 2 === 0 ? 1 : -1) * (0.04 + (idx % 4) * 0.055);
        const line = createOrbitLine(orbitR, idx >= 6 ? 0xfacc15 : 0x64748b, 0.42, inc);
        line.visible = showOrbitsRef.current;
        scene.add(compStar, line);
        orbitLines.push(line);

        orbiters.push({
          group: compStar,
          radius: orbitR,
          speedMult: isInner ? 1.5 : Math.max(0.22, 0.82 - idx * 0.08),
          phaseOffset: (idx * Math.PI * 2) / Math.max(3, nonCompactCompanions.length) + 0.8,
          inclination: inc,
          selfSpin: 0.7,
        });
      });

      const maxSystemSpan = Math.max(
        11,
        ...orbiters.map((o) => o.radius + 2.5),
        hzOuter + 1.5
      );

      const applyPreset = (preset: CameraPreset) => {
        if (preset === 'transit') {
          _camPos.set(0, maxSystemSpan * 0.1, maxSystemSpan * 1.55);
        } else if (preset === 'top') {
          _camPos.set(0, maxSystemSpan * 1.95, 0.01);
        } else {
          _camPos.set(maxSystemSpan * 1.05, maxSystemSpan * 0.78, maxSystemSpan * 1.25);
        }
        camera.position.copy(_camPos);
        _targetVec.set(0, 0, 0);
        controls.target.copy(_targetVec);
        controls.update();
      };

      applyPreset(cameraPreset);

      let simPhase = 0;
      const stepToPhase = (phaseRad: number) => {
        primaryStarGroup.rotation.y = phaseRad * 0.35;
        let hostShiftX = 0;
        let hostShiftZ = 0;

        for (const o of orbiters) {
          const theta = phaseRad * o.speedMult + o.phaseOffset;
          const x = Math.cos(theta) * o.radius;
          const z = Math.sin(theta) * o.radius;
          const y = Math.sin(theta) * Math.sin(o.inclination) * o.radius;
          o.group.position.set(x, y, z);
          o.group.rotation.y = phaseRad * o.selfSpin;

          if (o.barycentricHostShift) {
            hostShiftX = -Math.cos(theta) * o.barycentricHostShift;
            hostShiftZ = -Math.sin(theta) * o.barycentricHostShift;
          }
        }

        primaryStarGroup.position.set(hostShiftX, 0, hostShiftZ);
        starLight.position.set(hostShiftX, 0, hostShiftZ);

        if (dustMesh) {
          dustMesh.rotation.y = phaseRad * 0.45;
        }
      };

      stepToPhase(0);

      engineRef.current = {
        renderer,
        scene,
        camera,
        controls,
        orbitLines,
        hzMesh,
        stepToPhase,
        applyPreset,
      };

      // Responsive ResizeObserver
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

      // Paced animation loop (software WebGL safe)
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
          simPhase += dt * 0.72 * speedRef.current;
          stepToPhase(simPhase);
        }
        controls.update();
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
          } else if (obj instanceof THREE.Sprite) {
            obj.material.dispose();
          }
        });
        texturesToDispose.forEach((t) => t.dispose());
        envTex.dispose();
        pmrem.dispose();
        renderer.dispose();
        engineRef.current = null;
      };
    }, [detail]);

    const mult = detail.dsp.multipleSystem;

    return (
      <section className="relative border border-[#1C2633] bg-[#04070B]">
        {/* Top Overlay Telemetry Strip (solid crisp background, zero backdrop-blur over WebGL) */}
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[#1C2633] bg-[#0B1016] px-4 py-2.5">
          <div className="min-w-0">
            <div className="flex flex-wrap items-center gap-2">
              <Orbit className="h-4 w-4 text-emerald-400" />
              <h3 className="font-display text-sm font-semibold text-slate-100">
                3D Procedural System Simulation
              </h3>
              <span className="font-mono text-[11px] text-slate-500">·</span>
              <span className="font-mono text-xs text-emerald-400">
                {formatClassLabel(detail.primaryClass)}
              </span>
              {mult && mult.multiplicityOrder >= 2 && (
                <>
                  <span className="font-mono text-[11px] text-slate-500">·</span>
                  <span className="font-mono text-xs text-amber-400">
                    {mult.multiplicityLabel} ({mult.multiplicityOrder}★)
                  </span>
                </>
              )}
            </div>
            <p className="mt-0.5 font-mono text-[11px] tabular-nums text-slate-400">
              Host Teff {fmt(detail.star.teffK, 0, ' K')} · R★ {fmt(detail.star.radiusSolar, 2, ' R☉')} · P ={' '}
              {fmt(detail.dsp.physicalEstimates.orbitalPeriodDays, 3, ' d')} · Drag to orbit, scroll to zoom
            </p>
          </div>

          <button
            onClick={() => setExpanded((v) => !v)}
            className="inline-flex items-center gap-1.5 border border-[#1C2633] bg-[#111822] px-2.5 py-1.5 text-xs text-slate-300 transition-colors hover:border-emerald-500/60"
            title={expanded ? 'Compact Height' : 'Expand 3D Viewport'}
          >
            {expanded ? <Minimize2 className="h-3.5 w-3.5" /> : <Maximize2 className="h-3.5 w-3.5" />}
            <span>{expanded ? 'Compact' : 'Expand'}</span>
          </button>
        </div>

        {/* Isolated WebGL Mount Container — No React children inside */}
        <div className={`relative w-full transition-all duration-200 ${expanded ? 'h-[540px]' : 'h-[360px]'}`}>
          <div ref={mountRef} className="h-full w-full" />

          {contextLost && (
            <div className="absolute inset-0 flex items-center justify-center bg-[#05070A] text-xs font-mono text-amber-400">
              WebGL context paused — restoring 3D renderer...
            </div>
          )}

          {/* Collapsible Bottom Control Dock (solid dark instrument panel, zero blur) */}
          <div className="pointer-events-auto absolute bottom-3 left-3 right-3 flex items-end justify-between gap-2">
            <div className="border border-[#1C2633] bg-[#0B1016] px-2.5 py-1.5">
              <div className="flex flex-wrap items-center gap-2">
                <button
                  onClick={() => setDockOpen((o) => !o)}
                  className="inline-flex items-center gap-1 font-mono text-[11px] text-slate-300 hover:text-emerald-400"
                >
                  <SlidersHorizontal className="h-3 w-3 text-emerald-400" />
                  <span>Sim Controls</span>
                  {dockOpen ? <ChevronDown className="h-3 w-3" /> : <ChevronUp className="h-3 w-3" />}
                </button>

                {dockOpen && (
                  <>
                    <span className="text-slate-700">|</span>
                    <button
                      onClick={() => setPlaying((p) => !p)}
                      className="inline-flex items-center gap-1 bg-[#111822] px-2 py-1 font-mono text-[11px] text-slate-200 hover:text-emerald-400"
                    >
                      {playing ? <Pause className="h-3 w-3" /> : <Play className="h-3 w-3" />}
                      <span>{playing ? 'Pause' : 'Play'}</span>
                    </button>

                    <div className="flex items-center gap-1">
                      {[0.5, 1, 3].map((s) => (
                        <button
                          key={s}
                          onClick={() => setSpeed(s)}
                          className={`px-1.5 py-0.5 font-mono text-[11px] ${
                            speed === s ? 'bg-emerald-600 text-slate-950 font-semibold' : 'bg-[#111822] text-slate-400 hover:text-slate-200'
                          }`}
                        >
                          {s}×
                        </button>
                      ))}
                    </div>

                    <span className="text-slate-700">|</span>
                    <div className="flex items-center gap-1">
                      {(
                        [
                          ['overview', 'Overview'],
                          ['transit', 'Transit Edge'],
                          ['top', 'Top-Down'],
                        ] as const
                      ).map(([id, label]) => (
                        <button
                          key={id}
                          onClick={() => setCameraPreset(id)}
                          className={`px-2 py-0.5 font-mono text-[11px] ${
                            cameraPreset === id
                              ? 'bg-emerald-600 text-slate-950 font-semibold'
                              : 'bg-[#111822] text-slate-400 hover:text-slate-200'
                          }`}
                        >
                          {label}
                        </button>
                      ))}
                    </div>

                    <span className="text-slate-700">|</span>
                    <button
                      onClick={() => setShowOrbits((v) => !v)}
                      className={`px-2 py-0.5 font-mono text-[11px] ${
                        showOrbits ? 'text-emerald-400' : 'text-slate-500'
                      }`}
                    >
                      Orbits: {showOrbits ? 'ON' : 'OFF'}
                    </button>
                    <button
                      onClick={() => setShowHz((v) => !v)}
                      className={`px-2 py-0.5 font-mono text-[11px] ${
                        showHz ? 'text-emerald-400' : 'text-slate-500'
                      }`}
                    >
                      HZ Band: {showHz ? 'ON' : 'OFF'}
                    </button>
                  </>
                )}
              </div>
            </div>

            <div className="hidden border border-[#1C2633] bg-[#0B1016] px-2.5 py-1.5 font-mono text-[10px] text-slate-400 sm:block">
              Log-scaled distances · Color from Gaia Teff
            </div>
          </div>
        </div>
      </section>
    );
  }
);

SystemPreview3D.displayName = 'SystemPreview3D';
