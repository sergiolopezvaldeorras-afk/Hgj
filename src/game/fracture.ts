import * as THREE from 'three';
import type { BlockMaterialType, Vec3 } from './types';

export interface PolyFace {
  normal: Vec3;
  vertices: Vec3[];
  isInner: boolean;
}

export interface FracturePieceData {
  positions: Float32Array;
  normals: Float32Array;
  uvs: Float32Array;
  innerMask: Float32Array;
  localOffset: Vec3;
  halfExtents: Vec3;
  volumeRatio: number;
  distanceFromImpact: number;
  pieceClass: 'major' | 'minor';
  contactPoints: Vec3[];
}

export interface FracturePieceSpec extends FracturePieceData {
  geometry: THREE.BufferGeometry;
}

export interface PartialCleavageSurvivorData {
  polyFaces: PolyFace[];
  halfExtents: Vec3;
  centroidOffset: Vec3;
  volumeRatio: number;
  pieceData: FracturePieceData;
}

export interface PartialCleavageData {
  kind: 'chip' | 'split';
  survivorA: PartialCleavageSurvivorData;
  survivorB?: PartialCleavageSurvivorData;
  detachedPieces: FracturePieceData[];
}

function seededRand(seed: number): () => number {
  let s = (Math.floor(seed * 2147483647) ^ 0x9e3779b9) >>> 0;
  if (s === 0) s = 0x6d2b79f5;
  return () => {
    s = (s + 0x6d2b79f5) >>> 0;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function spatialHash3(x: number, y: number, z: number, seed: number): number {
  const qx = Math.round(x * 1000) * 0.001;
  const qy = Math.round(y * 1000) * 0.001;
  const qz = Math.round(z * 1000) * 0.001;
  const n = Math.sin(qx * 127.1 + qy * 311.7 + qz * 74.7 + seed * 19.3) * 43758.5453123;
  return (n - Math.floor(n)) * 2 - 1;
}

function dot(a: Vec3, b: Vec3): number {
  return a.x * b.x + a.y * b.y + a.z * b.z;
}

function sub(a: Vec3, b: Vec3): Vec3 {
  return { x: a.x - b.x, y: a.y - b.y, z: a.z - b.z };
}

function cross(a: Vec3, b: Vec3): Vec3 {
  return {
    x: a.y * b.z - a.z * b.y,
    y: a.z * b.x - a.x * b.z,
    z: a.x * b.y - a.y * b.x,
  };
}

function normalize(v: Vec3): Vec3 {
  const len = Math.hypot(v.x, v.y, v.z);
  if (len < 1e-8) return { x: 0, y: 1, z: 0 };
  return { x: v.x / len, y: v.y / len, z: v.z / len };
}

export function createBoxPolyhedron(hx: number, hy: number, hz: number): PolyFace[] {
  return [
    {
      normal: { x: 1, y: 0, z: 0 },
      isInner: false,
      vertices: [
        { x: hx, y: -hy, z: hz },
        { x: hx, y: -hy, z: -hz },
        { x: hx, y: hy, z: -hz },
        { x: hx, y: hy, z: hz },
      ],
    },
    {
      normal: { x: -1, y: 0, z: 0 },
      isInner: false,
      vertices: [
        { x: -hx, y: -hy, z: -hz },
        { x: -hx, y: -hy, z: hz },
        { x: -hx, y: hy, z: hz },
        { x: -hx, y: hy, z: -hz },
      ],
    },
    {
      normal: { x: 0, y: 1, z: 0 },
      isInner: false,
      vertices: [
        { x: -hx, y: hy, z: hz },
        { x: hx, y: hy, z: hz },
        { x: hx, y: hy, z: -hz },
        { x: -hx, y: hy, z: -hz },
      ],
    },
    {
      normal: { x: 0, y: -1, z: 0 },
      isInner: false,
      vertices: [
        { x: -hx, y: -hy, z: -hz },
        { x: hx, y: -hy, z: -hz },
        { x: hx, y: -hy, z: hz },
        { x: -hx, y: -hy, z: hz },
      ],
    },
    {
      normal: { x: 0, y: 0, z: 1 },
      isInner: false,
      vertices: [
        { x: -hx, y: -hy, z: hz },
        { x: hx, y: -hy, z: hz },
        { x: hx, y: hy, z: hz },
        { x: -hx, y: hy, z: hz },
      ],
    },
    {
      normal: { x: 0, y: 0, z: -1 },
      isInner: false,
      vertices: [
        { x: hx, y: -hy, z: -hz },
        { x: -hx, y: -hy, z: -hz },
        { x: -hx, y: hy, z: -hz },
        { x: hx, y: hy, z: -hz },
      ],
    },
  ];
}

function dedupePoints3D(pts: Vec3[], eps = 1e-4): Vec3[] {
  const out: Vec3[] = [];
  const eps2 = eps * eps;
  for (const p of pts) {
    let dup = false;
    for (const q of out) {
      const dx = p.x - q.x;
      const dy = p.y - q.y;
      const dz = p.z - q.z;
      if (dx * dx + dy * dy + dz * dz < eps2) {
        dup = true;
        break;
      }
    }
    if (!dup) out.push(p);
  }
  return out;
}

/**
 * Clips a convex polyhedron against the half-space dot(p, planeNormal) <= planeDist.
 * Returns null if the polyhedron is completely clipped away.
 */
export function clipConvexPolyhedron(
  faces: PolyFace[],
  planeNormal: Vec3,
  planeDist: number,
  markCapInner = true,
): PolyFace[] | null {
  const n = normalize(planeNormal);
  const eps = 1e-5;
  const outFaces: PolyFace[] = [];
  const capPoints: Vec3[] = [];
  let anyInside = false;
  let anyClipped = false;

  for (const face of faces) {
    const verts = face.vertices;
    if (verts.length < 3) continue;

    const dists = verts.map((v) => dot(v, n) - planeDist);
    const newVerts: Vec3[] = [];

    for (let i = 0; i < verts.length; i++) {
      const cur = verts[i];
      const next = verts[(i + 1) % verts.length];
      const dCur = dists[i];
      const dNext = dists[(i + 1) % verts.length];

      const curIn = dCur <= eps;
      const nextIn = dNext <= eps;

      if (curIn) {
        anyInside = true;
        newVerts.push(cur);
      } else {
        anyClipped = true;
      }

      if (curIn !== nextIn) {
        const denom = dCur - dNext;
        const t = Math.abs(denom) > 1e-8 ? dCur / denom : 0.5;
        const inter: Vec3 = {
          x: cur.x + (next.x - cur.x) * t,
          y: cur.y + (next.y - cur.y) * t,
          z: cur.z + (next.z - cur.z) * t,
        };
        newVerts.push(inter);
        capPoints.push(inter);
      } else if (Math.abs(dCur) <= eps) {
        capPoints.push(cur);
      }
    }

    const cleaned = dedupePoints3D(newVerts, 1e-4);
    if (cleaned.length >= 3) {
      outFaces.push({
        normal: face.normal,
        vertices: cleaned,
        isInner: face.isInner,
      });
    }
  }

  if (!anyInside || outFaces.length === 0) return null;

  if (anyClipped) {
    const uniqueCap = dedupePoints3D(capPoints, 1e-4);
    if (uniqueCap.length >= 3) {
      // Build orthonormal 2D frame on cap plane to sort CCW around n
      const ref: Vec3 = Math.abs(n.y) < 0.9 ? { x: 0, y: 1, z: 0 } : { x: 1, y: 0, z: 0 };
      const uAxis = normalize(cross(ref, n));
      const vAxis = cross(n, uAxis);

      const cx = uniqueCap.reduce((s, p) => s + p.x, 0) / uniqueCap.length;
      const cy = uniqueCap.reduce((s, p) => s + p.y, 0) / uniqueCap.length;
      const cz = uniqueCap.reduce((s, p) => s + p.z, 0) / uniqueCap.length;

      uniqueCap.sort((a, b) => {
        const da = { x: a.x - cx, y: a.y - cy, z: a.z - cz };
        const db = { x: b.x - cx, y: b.y - cy, z: b.z - cz };
        const angA = Math.atan2(dot(da, vAxis), dot(da, uAxis));
        const angB = Math.atan2(dot(db, vAxis), dot(db, uAxis));
        return angA - angB;
      });

      outFaces.push({
        normal: n,
        vertices: uniqueCap,
        isInner: markCapInner,
      });
    }
  }

  return outFaces.length >= 4 ? outFaces : null;
}

export interface Point2D {
  u: number;
  v: number;
}

/**
 * Clips a 2D convex polygon against half-plane dot(p, n) <= dist.
 */
export function clipPolygon2D(poly: Point2D[], nu: number, nv: number, dist: number): Point2D[] {
  if (poly.length < 3) return [];
  const eps = 1e-5;
  const out: Point2D[] = [];

  for (let i = 0; i < poly.length; i++) {
    const cur = poly[i];
    const next = poly[(i + 1) % poly.length];
    const dCur = cur.u * nu + cur.v * nv - dist;
    const dNext = next.u * nu + next.v * nv - dist;
    const curIn = dCur <= eps;
    const nextIn = dNext <= eps;

    if (curIn) out.push(cur);
    if (curIn !== nextIn) {
      const denom = dCur - dNext;
      const t = Math.abs(denom) > 1e-8 ? dCur / denom : 0.5;
      out.push({
        u: cur.u + (next.u - cur.u) * t,
        v: cur.v + (next.v - cur.v) * t,
      });
    }
  }

  // Dedupe nearby points
  const cleaned: Point2D[] = [];
  for (const p of out) {
    const last = cleaned[cleaned.length - 1];
    if (!last || Math.hypot(p.u - last.u, p.v - last.v) > 1e-4) {
      cleaned.push(p);
    }
  }
  if (
    cleaned.length > 2 &&
    Math.hypot(cleaned[0].u - cleaned[cleaned.length - 1].u, cleaned[0].v - cleaned[cleaned.length - 1].v) < 1e-4
  ) {
    cleaned.pop();
  }
  return cleaned.length >= 3 ? cleaned : [];
}

function extrude2DPolygonToPolyFaces(
  poly: Point2D[],
  thinAxis: 0 | 1 | 2,
  uAxis: 0 | 1 | 2,
  vAxis: 0 | 1 | 2,
  halfThick: number,
): PolyFace[] {
  const toVec3 = (u: number, v: number, t: number): Vec3 => {
    const arr = [0, 0, 0];
    arr[uAxis] = u;
    arr[vAxis] = v;
    arr[thinAxis] = t;
    return { x: arr[0], y: arr[1], z: arr[2] };
  };

  // Ensure CCW winding in (u, v)
  let area = 0;
  for (let i = 0; i < poly.length; i++) {
    const a = poly[i];
    const b = poly[(i + 1) % poly.length];
    area += a.u * b.v - b.u * a.v;
  }
  const ordered = area >= 0 ? poly : [...poly].reverse();

  const frontVerts = ordered.map((p) => toVec3(p.u, p.v, halfThick));
  const backVerts = [...ordered].reverse().map((p) => toVec3(p.u, p.v, -halfThick));

  const fNormal = normalize(
    cross(sub(frontVerts[1], frontVerts[0]), sub(frontVerts[2], frontVerts[0])),
  );
  const bNormal = { x: -fNormal.x, y: -fNormal.y, z: -fNormal.z };

  const faces: PolyFace[] = [
    { normal: fNormal, vertices: frontVerts, isInner: false },
    { normal: bNormal, vertices: backVerts, isInner: false },
  ];

  // Side fractured edge faces -> marked isInner = true for bright crystal edge glint!
  for (let i = 0; i < ordered.length; i++) {
    const a = ordered[i];
    const b = ordered[(i + 1) % ordered.length];
    const p0 = toVec3(a.u, a.v, -halfThick);
    const p1 = toVec3(b.u, b.v, -halfThick);
    const p2 = toVec3(b.u, b.v, halfThick);
    const p3 = toVec3(a.u, a.v, halfThick);
    const sideNormal = normalize(cross(sub(p1, p0), sub(p2, p0)));
    faces.push({
      normal: sideNormal,
      vertices: [p0, p1, p2, p3],
      isInner: true,
    });
  }

  return faces;
}

function finalizeFacesToPieceData(
  faces: PolyFace[],
  parentHalfExtents: Vec3,
  localImpact: Vec3,
  material: BlockMaterialType,
  grainAxis: 0 | 1 | 2,
  seed: number,
): FracturePieceData | null {
  // Compute centroid and bounding box
  let minX = Infinity,
    minY = Infinity,
    minZ = Infinity;
  let maxX = -Infinity,
    maxY = -Infinity,
    maxZ = -Infinity;
  let sumX = 0,
    sumY = 0,
    sumZ = 0;
  let vertCount = 0;

  for (const f of faces) {
    for (const v of f.vertices) {
      sumX += v.x;
      sumY += v.y;
      sumZ += v.z;
      vertCount++;
      if (v.x < minX) minX = v.x;
      if (v.y < minY) minY = v.y;
      if (v.z < minZ) minZ = v.z;
      if (v.x > maxX) maxX = v.x;
      if (v.y > maxY) maxY = v.y;
      if (v.z > maxZ) maxZ = v.z;
    }
  }
  if (vertCount < 4) return null;

  const sx = (maxX - minX) * 0.5;
  const sy = (maxY - minY) * 0.5;
  const sz = (maxZ - minZ) * 0.5;
  const minDim = material === 'glass' ? 0.008 : 0.022;
  if (sx < minDim || sy < minDim || sz < minDim) return null;

  const cx = sumX / vertCount;
  const cy = sumY / vertCount;
  const cz = sumZ / vertCount;

  if (faces.length === 0) return null;

  const perturbVertex = (v: Vec3, isInnerFace: boolean): Vec3 => {
    if (material === 'glass') {
      return { x: v.x - cx, y: v.y - cy, z: v.z - cz };
    }
    // Check if vertex lies strictly on original exterior boundary
    const nearExtX = Math.abs(Math.abs(v.x) - parentHalfExtents.x) < 0.008;
    const nearExtY = Math.abs(Math.abs(v.y) - parentHalfExtents.y) < 0.008;
    const nearExtZ = Math.abs(Math.abs(v.z) - parentHalfExtents.z) < 0.008;
    const isCorner = (nearExtX ? 1 : 0) + (nearExtY ? 1 : 0) + (nearExtZ ? 1 : 0) >= 2;
    if (isCorner && !isInnerFace) {
      return { x: v.x - cx, y: v.y - cy, z: v.z - cz };
    }

    const h1 = spatialHash3(v.x, v.y, v.z, seed);
    const h2 = spatialHash3(v.y, v.z, v.x, seed + 13);
    const h3 = spatialHash3(v.z, v.x, v.y, seed + 29);

    if (material === 'wood') {
      // Jagged longitudinal splinter tips along the grain axis!
      const grainJitter = Math.min(0.18, Math.max(sx, sy, sz) * 0.22);
      const perpJitter = Math.min(0.03, Math.min(sx, sy, sz) * 0.12);
      return {
        x: v.x - cx + (grainAxis === 0 ? h1 * grainJitter : nearExtX ? 0 : h1 * perpJitter),
        y: v.y - cy + (grainAxis === 1 ? h2 * grainJitter : nearExtY ? 0 : h2 * perpJitter),
        z: v.z - cz + (grainAxis === 2 ? h3 * grainJitter : nearExtZ ? 0 : h3 * perpJitter),
      };
    }

    // Stone: craggy cleaved rock faces
    const rockAmp = Math.min(0.075, Math.min(sx, sy, sz) * 0.26);
    return {
      x: v.x - cx + (nearExtX ? 0 : h1 * rockAmp),
      y: v.y - cy + (nearExtY ? 0 : h2 * rockAmp),
      z: v.z - cz + (nearExtZ ? 0 : h3 * rockAmp),
    };
  };

  const computeUV = (vx: number, vy: number, vz: number, nx: number, ny: number, nz: number): [number, number] => {
    const wx = vx + cx;
    const wy = vy + cy;
    const wz = vz + cz;
    const absNx = Math.abs(nx);
    const absNy = Math.abs(ny);
    const absNz = Math.abs(nz);
    if (absNy >= absNx && absNy >= absNz) {
      return [wx * 0.55 + 0.5, wz * 0.55 + 0.5];
    } else if (absNx >= absNz) {
      return [wz * 0.55 + 0.5, wy * 0.55 + 0.5];
    }
    return [wx * 0.55 + 0.5, wy * 0.55 + 0.5];
  };

  const posOut: number[] = [];
  const nrmOut: number[] = [];
  const uvOut: number[] = [];
  const maskOut: number[] = [];

  const pushTri = (a: Vec3, b: Vec3, c: Vec3, fallbackN: Vec3, ma: number, mb: number, mc: number) => {
    const e1 = sub(b, a);
    const e2 = sub(c, a);
    let fn = cross(e1, e2);
    const fnLen = Math.hypot(fn.x, fn.y, fn.z);
    if (fnLen < 1e-7) {
      fn = fallbackN;
    } else {
      fn = { x: fn.x / fnLen, y: fn.y / fnLen, z: fn.z / fnLen };
      if (dot(fn, fallbackN) < 0) {
        fn = { x: -fn.x, y: -fn.y, z: -fn.z };
      }
    }
    const verts = [a, b, c];
    const masks = [ma, mb, mc];
    for (let k = 0; k < 3; k++) {
      const tv = verts[k];
      posOut.push(tv.x, tv.y, tv.z);
      nrmOut.push(fn.x, fn.y, fn.z);
      const [u, v] = computeUV(tv.x, tv.y, tv.z, fn.x, fn.y, fn.z);
      uvOut.push(u, v);
      maskOut.push(masks[k]);
    }
  };

  for (const f of faces) {
    if (f.vertices.length < 3) continue;
    const rawVerts = f.vertices;
    const perturbed = rawVerts.map((v) => perturbVertex(v, f.isInner));

    // Subdivide inner fracture faces (except glass) into 2-ring stepped craggy cleavage / staggered wood-fiber tufts
    if (f.isInner && material !== 'glass' && rawVerts.length >= 3) {
      let rcx = 0,
        rcy = 0,
        rcz = 0;
      for (const rv of rawVerts) {
        rcx += rv.x;
        rcy += rv.y;
        rcz += rv.z;
      }
      rcx /= rawVerts.length;
      rcy /= rawVerts.length;
      rcz /= rawVerts.length;

      let fcx = 0,
        fcy = 0,
        fcz = 0;
      for (const pv of perturbed) {
        fcx += pv.x;
        fcy += pv.y;
        fcz += pv.z;
      }
      fcx /= perturbed.length;
      fcy /= perturbed.length;
      fcz /= perturbed.length;

      const ch = spatialHash3(fcx + cx, fcy + cy, fcz + cz, seed + 41);
      const ch2 = spatialHash3(fcy + cy, fcz + cz, fcx + cx, seed + 79);
      const minPieceDim = Math.min(sx, sy, sz);
      const maxPieceDim = Math.max(sx, sy, sz);

      let apexOffsetN = ch * Math.min(0.062, minPieceDim * 0.36);
      let apexGrain = 0;
      if (material === 'wood') {
        apexOffsetN = ch * Math.min(0.036, minPieceDim * 0.26);
        apexGrain = ch2 * Math.min(0.16, maxPieceDim * 0.21);
      } else if (material === 'metal') {
        apexOffsetN = ch * Math.min(0.028, minPieceDim * 0.22);
      }

      const apex: Vec3 = {
        x: fcx + f.normal.x * apexOffsetN + (grainAxis === 0 ? apexGrain : 0),
        y: fcy + f.normal.y * apexOffsetN + (grainAxis === 1 ? apexGrain : 0),
        z: fcz + f.normal.z * apexOffsetN + (grainAxis === 2 ? apexGrain : 0),
      };

      // Build inner bevel ring at ~56% toward face centroid for crisp stepped geological/fibrous facets
      const innerRing: Vec3[] = [];
      const innerMasks: number[] = [];
      for (let i = 0; i < rawVerts.length; i++) {
        const rv = rawVerts[i];
        const rx = rcx + (rv.x - rcx) * 0.56;
        const ry = rcy + (rv.y - rcy) * 0.56;
        const rz = rcz + (rv.z - rcz) * 0.56;
        const irH = spatialHash3(rx, ry, rz, seed + 113 + i * 7);
        const irStep =
          material === 'wood'
            ? irH * Math.min(0.024, minPieceDim * 0.18)
            : irH * Math.min(0.044, minPieceDim * 0.24);
        const irGrain = material === 'wood' ? irH * Math.min(0.10, maxPieceDim * 0.14) : 0;
        const baseI = perturbVertex({ x: rx, y: ry, z: rz }, true);
        innerRing.push({
          x: baseI.x + f.normal.x * irStep + (grainAxis === 0 ? irGrain : 0),
          y: baseI.y + f.normal.y * irStep + (grainAxis === 1 ? irGrain : 0),
          z: baseI.z + f.normal.z * irStep + (grainAxis === 2 ? irGrain : 0),
        });
        innerMasks.push(0.84 + Math.abs(irH) * 0.16);
      }

      const ridgeMask = 0.74 + Math.abs(ch) * 0.26;
      for (let i = 0; i < rawVerts.length; i++) {
        const nextIdx = (i + 1) % rawVerts.length;
        const rA = rawVerts[i];
        const rB = rawVerts[nextIdx];
        // Shared midpoint computed in parent-local space ensures adjacent triangles stay 100% watertight
        const rawMid: Vec3 = {
          x: (rA.x + rB.x) * 0.5,
          y: (rA.y + rB.y) * 0.5,
          z: (rA.z + rB.z) * 0.5,
        };
        const pMid = perturbVertex(rawMid, true);
        const irA = innerRing[i];
        const irB = innerRing[nextIdx];
        const imA = innerMasks[i];
        const imB = innerMasks[nextIdx];

        // Outer ring quads -> inner bevel ring
        pushTri(irA, perturbed[i], pMid, f.normal, imA, 0.72, 0.88);
        pushTri(irA, pMid, irB, f.normal, imA, 0.88, imB);
        pushTri(irB, pMid, perturbed[nextIdx], f.normal, imB, 0.88, 0.72);
        // Inner ring -> core cleavage apex
        pushTri(apex, irA, irB, f.normal, ridgeMask, imA, imB);
      }
      continue;
    }

    const v0 = perturbed[0];
    const baseMask = f.isInner ? 1.0 : 0.0;
    for (let i = 1; i < perturbed.length - 1; i++) {
      pushTri(v0, perturbed[i], perturbed[i + 1], f.normal, baseMask, baseMask, baseMask);
    }
  }

  const mIdx = maskOut.length;
  if (mIdx === 0) return null;

  const positions = new Float32Array(posOut);
  const normals = new Float32Array(nrmOut);
  const uvs = new Float32Array(uvOut);
  const innerMask = new Float32Array(maskOut);

  const parentVol = Math.max(0.01, parentHalfExtents.x * parentHalfExtents.y * parentHalfExtents.z * 8);
  const pieceVol = Math.min(parentVol, sx * sy * sz * 5.2);
  const volumeRatio = Math.max(0.03, Math.min(0.88, pieceVol / parentVol));
  const distImpact = Math.hypot(cx - localImpact.x, cy - localImpact.y, cz - localImpact.z);

  // Extract 6..12 compact convex hull extreme contact vertices in piece-local centroid space
  const contactPoints: Vec3[] = [];
  for (let i = 0; i < posOut.length; i += 3) {
    const px = posOut[i];
    const py = posOut[i + 1];
    const pz = posOut[i + 2];
    let dup = false;
    for (let k = 0; k < contactPoints.length; k++) {
      const c = contactPoints[k];
      const dx = c.x - px;
      const dy = c.y - py;
      const dz = c.z - pz;
      if (dx * dx + dy * dy + dz * dz < 1e-4) {
        dup = true;
        break;
      }
    }
    if (!dup) {
      contactPoints.push({ x: px, y: py, z: pz });
    }
  }
  if (contactPoints.length > 10) {
    // Select extreme vertices along 14 well-distributed hull directions for compact O(1) XPBD contacts
    const dirs: Vec3[] = [
      { x: 1, y: 0, z: 0 },
      { x: -1, y: 0, z: 0 },
      { x: 0, y: 1, z: 0 },
      { x: 0, y: -1, z: 0 },
      { x: 0, y: 0, z: 1 },
      { x: 0, y: 0, z: -1 },
      { x: 1, y: 1, z: 1 },
      { x: -1, y: 1, z: 1 },
      { x: 1, y: -1, z: 1 },
      { x: -1, y: -1, z: 1 },
      { x: 1, y: 1, z: -1 },
      { x: -1, y: 1, z: -1 },
      { x: 1, y: -1, z: -1 },
      { x: -1, y: -1, z: -1 },
    ];
    const picked: Vec3[] = [];
    for (const d of dirs) {
      let best = contactPoints[0];
      let bestDot = -Infinity;
      for (const c of contactPoints) {
        const val = c.x * d.x + c.y * d.y + c.z * d.z;
        if (val > bestDot) {
          bestDot = val;
          best = c;
        }
      }
      if (!picked.includes(best)) {
        picked.push(best);
        if (picked.length >= 10) break;
      }
    }
    contactPoints.length = 0;
    for (const p of picked) contactPoints.push(p);
  }

  return {
    positions,
    normals,
    uvs,
    innerMask,
    localOffset: { x: cx, y: cy, z: cz },
    halfExtents: { x: sx, y: sy, z: sz },
    volumeRatio,
    distanceFromImpact: distImpact,
    pieceClass: volumeRatio >= 0.085 ? 'major' : 'minor',
    contactPoints,
  };
}

function generateGlassFractureData(
  halfExtents: Vec3,
  localImpact: Vec3,
  seed: number,
): FracturePieceData[] {
  const rand = seededRand(seed);
  // Pick thinnest dimension as the pane thickness axis
  const dims = [halfExtents.x, halfExtents.y, halfExtents.z];
  let thinAxis: 0 | 1 | 2 = 0;
  if (dims[1] < dims[thinAxis]) thinAxis = 1;
  if (dims[2] < dims[thinAxis]) thinAxis = 2;

  const uAxis = ((thinAxis + 1) % 3) as 0 | 1 | 2;
  const vAxis = ((thinAxis + 2) % 3) as 0 | 1 | 2;
  const hu = dims[uAxis];
  const hv = dims[vAxis];
  const hThick = dims[thinAxis];

  const impArr = [localImpact.x, localImpact.y, localImpact.z];
  const impU = Math.max(-hu * 0.9, Math.min(hu * 0.9, impArr[uAxis]));
  const impV = Math.max(-hv * 0.9, Math.min(hv * 0.9, impArr[vAxis]));

  // 3 concentric spiderweb shatter rings radiating from the exact impact point
  const seeds: Point2D[] = [];
  const coreRays = 5;
  const midRays = 7;
  const outerRays = 8;
  const maxSpan = Math.hypot(hu, hv);

  for (let i = 0; i < coreRays; i++) {
    const ang = (i / coreRays) * Math.PI * 2 + (rand() - 0.5) * 0.35;
    const r = maxSpan * (0.09 + rand() * 0.11);
    seeds.push({
      u: Math.max(-hu * 0.95, Math.min(hu * 0.95, impU + Math.cos(ang) * r)),
      v: Math.max(-hv * 0.95, Math.min(hv * 0.95, impV + Math.sin(ang) * r)),
    });
  }
  for (let i = 0; i < midRays; i++) {
    const ang = (i / midRays) * Math.PI * 2 + 0.24 + (rand() - 0.5) * 0.42;
    const r = maxSpan * (0.26 + rand() * 0.20);
    seeds.push({
      u: Math.max(-hu * 0.95, Math.min(hu * 0.95, impU + Math.cos(ang) * r)),
      v: Math.max(-hv * 0.95, Math.min(hv * 0.95, impV + Math.sin(ang) * r)),
    });
  }
  for (let i = 0; i < outerRays; i++) {
    const ang = (i / outerRays) * Math.PI * 2 + 0.52 + (rand() - 0.5) * 0.48;
    const r = maxSpan * (0.52 + rand() * 0.42);
    seeds.push({
      u: Math.max(-hu * 0.96, Math.min(hu * 0.96, impU + Math.cos(ang) * r)),
      v: Math.max(-hv * 0.96, Math.min(hv * 0.96, impV + Math.sin(ang) * r)),
    });
  }

  const baseRect: Point2D[] = [
    { u: -hu, v: -hv },
    { u: hu, v: -hv },
    { u: hu, v: hv },
    { u: -hu, v: hv },
  ];

  const pieces: FracturePieceData[] = [];
  for (let i = 0; i < seeds.length; i++) {
    const s = seeds[i];
    let poly = baseRect;
    for (let j = 0; j < seeds.length; j++) {
      if (i === j) continue;
      const o = seeds[j];
      const du = o.u - s.u;
      const dv = o.v - s.v;
      const len = Math.hypot(du, dv);
      if (len < 1e-4) continue;
      const nu = du / len;
      const nv = dv / len;
      const midU = (s.u + o.u) * 0.5;
      const midV = (s.v + o.v) * 0.5;
      const dist = midU * nu + midV * nv;
      poly = clipPolygon2D(poly, nu, nv, dist);
      if (poly.length < 3) break;
    }
    if (poly.length < 3) continue;

    const faces = extrude2DPolygonToPolyFaces(poly, thinAxis, uAxis, vAxis, hThick * 0.96);
    const data = finalizeFacesToPieceData(
      faces,
      halfExtents,
      localImpact,
      'glass',
      thinAxis,
      seed + i * 31,
    );
    if (data) pieces.push(data);
  }

  return pieces;
}

function generate3DVoronoiFractureData(
  halfExtents: Vec3,
  material: 'wood' | 'stone' | 'metal',
  localImpact: Vec3,
  seed: number,
): FracturePieceData[] {
  const rand = seededRand(seed);
  const dims = [halfExtents.x, halfExtents.y, halfExtents.z];
  let grainAxis: 0 | 1 | 2 = 0;
  if (dims[1] > dims[grainAxis]) grainAxis = 1;
  if (dims[2] > dims[grainAxis]) grainAxis = 2;

  const vol = dims[0] * dims[1] * dims[2] * 8;
  const siteCount =
    material === 'wood'
      ? Math.min(12, Math.max(8, Math.round(7 + vol * 0.42)))
      : Math.min(13, Math.max(8, Math.round(8 + vol * 0.38)));

  const imp: Vec3 = {
    x: Math.max(-halfExtents.x * 0.9, Math.min(halfExtents.x * 0.9, localImpact.x)),
    y: Math.max(-halfExtents.y * 0.9, Math.min(halfExtents.y * 0.9, localImpact.y)),
    z: Math.max(-halfExtents.z * 0.9, Math.min(halfExtents.z * 0.9, localImpact.z)),
  };

  const sites: Vec3[] = [];
  for (let i = 0; i < siteCount; i++) {
    const nearImpact = i < Math.ceil(siteCount * 0.55);
    if (material === 'wood') {
      // Anisotropic Voronoi metric: tight splits perpendicular to grain, elongated along grain!
      const spreadAlong = nearImpact ? 0.45 : 0.92;
      const spreadCross = nearImpact ? 0.42 : 0.88;
      const sx =
        grainAxis === 0
          ? imp.x * (nearImpact ? 0.7 : 0.15) + (rand() * 2 - 1) * halfExtents.x * spreadAlong
          : imp.x * (nearImpact ? 0.6 : 0.1) + (rand() * 2 - 1) * halfExtents.x * spreadCross;
      const sy =
        grainAxis === 1
          ? imp.y * (nearImpact ? 0.7 : 0.15) + (rand() * 2 - 1) * halfExtents.y * spreadAlong
          : imp.y * (nearImpact ? 0.6 : 0.1) + (rand() * 2 - 1) * halfExtents.y * spreadCross;
      const sz =
        grainAxis === 2
          ? imp.z * (nearImpact ? 0.7 : 0.15) + (rand() * 2 - 1) * halfExtents.z * spreadAlong
          : imp.z * (nearImpact ? 0.6 : 0.1) + (rand() * 2 - 1) * halfExtents.z * spreadCross;
      sites.push({
        x: Math.max(-halfExtents.x * 0.94, Math.min(halfExtents.x * 0.94, sx)),
        y: Math.max(-halfExtents.y * 0.94, Math.min(halfExtents.y * 0.94, sy)),
        z: Math.max(-halfExtents.z * 0.94, Math.min(halfExtents.z * 0.94, sz)),
      });
    } else {
      // Stone: dense angular rubble clustered near impact, larger boulders farther out
      const rScale = nearImpact ? 0.48 : 0.94;
      const centerMix = nearImpact ? 0.72 : 0.12;
      sites.push({
        x: Math.max(
          -halfExtents.x * 0.94,
          Math.min(halfExtents.x * 0.94, imp.x * centerMix + (rand() * 2 - 1) * halfExtents.x * rScale),
        ),
        y: Math.max(
          -halfExtents.y * 0.94,
          Math.min(halfExtents.y * 0.94, imp.y * centerMix + (rand() * 2 - 1) * halfExtents.y * rScale),
        ),
        z: Math.max(
          -halfExtents.z * 0.94,
          Math.min(halfExtents.z * 0.94, imp.z * centerMix + (rand() * 2 - 1) * halfExtents.z * rScale),
        ),
      });
    }
  }

  // Metric scaling for anisotropic wood fracture planes
  const metricScale: Vec3 =
    material === 'wood'
      ? {
          x: grainAxis === 0 ? 0.28 : 1.0,
          y: grainAxis === 1 ? 0.28 : 1.0,
          z: grainAxis === 2 ? 0.28 : 1.0,
        }
      : { x: 1, y: 1, z: 1 };

  const baseBox = createBoxPolyhedron(halfExtents.x, halfExtents.y, halfExtents.z);
  const pieces: FracturePieceData[] = [];

  for (let i = 0; i < sites.length; i++) {
    const s = sites[i];
    let cell: PolyFace[] | null = baseBox;

    for (let j = 0; j < sites.length; j++) {
      if (i === j || !cell) continue;
      const o = sites[j];
      const rawDiff = {
        x: (o.x - s.x) * metricScale.x,
        y: (o.y - s.y) * metricScale.y,
        z: (o.z - s.z) * metricScale.z,
      };
      const len = Math.hypot(rawDiff.x, rawDiff.y, rawDiff.z);
      if (len < 1e-4) continue;
      const planeNormal = { x: rawDiff.x / len, y: rawDiff.y / len, z: rawDiff.z / len };
      const mid = {
        x: (s.x + o.x) * 0.5,
        y: (s.y + o.y) * 0.5,
        z: (s.z + o.z) * 0.5,
      };
      const planeDist = dot(mid, planeNormal);
      cell = clipConvexPolyhedron(cell, planeNormal, planeDist, true);
    }

    if (!cell) continue;
    const data = finalizeFacesToPieceData(
      cell,
      halfExtents,
      imp,
      material,
      grainAxis,
      seed + i * 53,
    );
    if (data) pieces.push(data);
  }

  return pieces;
}

export function generateMetalTearFractureData(
  halfExtents: Vec3,
  localImpact: Vec3,
  seed = 1,
): FracturePieceData[] {
  const rand = seededRand(seed * 41 + 19);
  const hx = Math.max(0.08, halfExtents.x);
  const hy = Math.max(0.08, halfExtents.y);
  const hz = Math.max(0.08, halfExtents.z);
  const totalVol = 8 * hx * hy * hz;
  const imp: Vec3 = {
    x: Math.max(-hx, Math.min(hx, localImpact.x)),
    y: Math.max(-hy, Math.min(hy, localImpact.y)),
    z: Math.max(-hz, Math.min(hz, localImpact.z)),
  };

  // Determine primary & secondary span axes so strips tear cleanly along beam/plate length
  const spans = [
    { axis: 0 as const, len: hx },
    { axis: 1 as const, len: hy },
    { axis: 2 as const, len: hz },
  ].sort((a, b) => b.len - a.len);
  const longAxis = spans[0].axis;
  const midAxis = spans[1].axis;
  const thinAxis = spans[2].axis;

  const makeFromAxes = (lVal: number, mVal: number, tVal: number): Vec3 => {
    const out = { x: 0, y: 0, z: 0 };
    if (longAxis === 0) out.x = lVal;
    else if (longAxis === 1) out.y = lVal;
    else out.z = lVal;
    if (midAxis === 0) out.x = mVal;
    else if (midAxis === 1) out.y = mVal;
    else out.z = mVal;
    if (thinAxis === 0) out.x = tVal;
    else if (thinAxis === 1) out.y = tVal;
    else out.z = tVal;
    return out;
  };

  const L = spans[0].len;
  const M = spans[1].len;
  const T = Math.max(0.035, spans[2].len);

  const longSplits = L / Math.max(0.1, M) > 1.8 ? 3 : 2;
  const midSplits = 2;
  const pieces: FracturePieceData[] = [];

  for (let li = 0; li < longSplits; li++) {
    for (let mi = 0; mi < midSplits; mi++) {
      const l0 = -L + (li / longSplits) * (2 * L);
      const l1 = -L + ((li + 1) / longSplits) * (2 * L);
      const m0 = -M + (mi / midSplits) * (2 * M);
      const m1 = -M + ((mi + 1) / midSplits) * (2 * M);
      const stripL = (l1 - l0) * 0.48;
      const stripM = (m1 - m0) * 0.48;
      const cxL = (l0 + l1) * 0.5;
      const cxM = (m0 + m1) * 0.5;

      // Ragged notched steel tear perimeter in (L, M) plane
      const notch = (s: number) => (rand() - 0.5) * s * 0.44;
      const shape = new THREE.Shape();
      shape.moveTo(-stripL * 0.92, -stripM * 0.85 + notch(stripM));
      shape.lineTo(-stripL * 0.25, -stripM * (0.98 + rand() * 0.22));
      shape.lineTo(stripL * 0.32, -stripM * 0.72 + notch(stripM));
      shape.lineTo(stripL * (0.98 + rand() * 0.16), -stripM * 0.45);
      shape.lineTo(stripL * (0.78 + rand() * 0.24), stripM * 0.12);
      shape.lineTo(stripL * (1.02 + rand() * 0.14), stripM * 0.74);
      shape.lineTo(stripL * 0.18, stripM * (0.96 + rand() * 0.18));
      shape.lineTo(-stripL * 0.54, stripM * 0.78 + notch(stripM));
      shape.lineTo(-stripL * 0.98, stripM * 0.25);
      shape.closePath();

      const depth = Math.max(0.036, Math.min(T * 1.85, 0.22));
      const raw = new THREE.ExtrudeGeometry(shape, {
        depth,
        bevelEnabled: true,
        bevelThickness: Math.min(0.014, depth * 0.2),
        bevelSize: Math.min(0.016, stripM * 0.12),
        bevelSegments: 2,
        curveSegments: 1,
      });
      const nonIdx = raw.index ? raw.toNonIndexed() : raw;
      if (raw.index) raw.dispose();

      const posAttr = nonIdx.attributes.position as THREE.BufferAttribute;
      const bendDir = rand() < 0.5 ? 1 : -1;
      const curlAmp = (0.14 + rand() * 0.26) * Math.min(1.3, stripL * 0.9);
      const twistAmp = (rand() - 0.5) * 0.85;
      const centroid = makeFromAxes(cxL, cxM, 0);
      const impDist = Math.hypot(centroid.x - imp.x, centroid.y - imp.y, centroid.z - imp.z);
      const proxCurl = 1 + 0.65 / (1 + impDist * 0.85);

      const positions = new Float32Array(posAttr.count * 3);
      const uvs = new Float32Array(posAttr.count * 2);
      const innerMask = new Float32Array(posAttr.count);

      let minX = Infinity, minY = Infinity, minZ = Infinity;
      let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
      let sumX = 0, sumY = 0, sumZ = 0;

      for (let i = 0; i < posAttr.count; i++) {
        const u = posAttr.getX(i); // along stripL
        const v = posAttr.getY(i); // along stripM
        const w0 = posAttr.getZ(i) - depth * 0.5; // along T
        const uNorm = u / Math.max(0.05, stripL);
        const vNorm = v / Math.max(0.05, stripM);
        const bend = uNorm * uNorm * curlAmp * bendDir * proxCurl + uNorm * vNorm * twistAmp * 0.14;
        const ripple = spatialHash3(u * 14, v * 14, w0 * 14, seed + li * 7 + mi * 13) * 0.012;
        const pt = makeFromAxes(u, v, w0 + bend + ripple);
        positions[i * 3] = pt.x;
        positions[i * 3 + 1] = pt.y;
        positions[i * 3 + 2] = pt.z;
        uvs[i * 2] = u * 1.1 + 0.5;
        uvs[i * 2 + 1] = v * 1.1 + 0.5;
        // Mark sheared perimeter bevel/edge walls as inner torn steel (1.0) vs rolled plate surface (0.0)
        const edgeDist = Math.max(Math.abs(uNorm), Math.abs(vNorm));
        const isEdgeWall = Math.abs(w0) < depth * 0.42 || edgeDist > 0.88;
        innerMask[i] = isEdgeWall ? 1.0 : 0.08;
        sumX += pt.x; sumY += pt.y; sumZ += pt.z;
        if (pt.x < minX) minX = pt.x; if (pt.x > maxX) maxX = pt.x;
        if (pt.y < minY) minY = pt.y; if (pt.y > maxY) maxY = pt.y;
        if (pt.z < minZ) minZ = pt.z; if (pt.z > maxZ) maxZ = pt.z;
      }
      nonIdx.dispose();

      if (posAttr.count < 12) continue;
      const avgX = sumX / posAttr.count;
      const avgY = sumY / posAttr.count;
      const avgZ = sumZ / posAttr.count;
      for (let i = 0; i < posAttr.count; i++) {
        positions[i * 3] -= avgX;
        positions[i * 3 + 1] -= avgY;
        positions[i * 3 + 2] -= avgZ;
      }

      const normals = new Float32Array(posAttr.count * 3);
      for (let i = 0; i < posAttr.count; i += 3) {
        const ax = positions[i * 3], ay = positions[i * 3 + 1], az = positions[i * 3 + 2];
        const bx = positions[(i + 1) * 3], by = positions[(i + 1) * 3 + 1], bz = positions[(i + 1) * 3 + 2];
        const cx = positions[(i + 2) * 3], cy = positions[(i + 2) * 3 + 1], cz = positions[(i + 2) * 3 + 2];
        const e1x = bx - ax, e1y = by - ay, e1z = bz - az;
        const e2x = cx - ax, e2y = cy - ay, e2z = cz - az;
        let nx = e1y * e2z - e1z * e2y;
        let ny = e1z * e2x - e1x * e2z;
        let nz = e1x * e2y - e1y * e2x;
        const nl = Math.hypot(nx, ny, nz) || 1;
        nx /= nl; ny /= nl; nz /= nl;
        for (let k = 0; k < 3; k++) {
          normals[(i + k) * 3] = nx;
          normals[(i + k) * 3 + 1] = ny;
          normals[(i + k) * 3 + 2] = nz;
        }
      }

      const pHx = Math.max(0.03, (maxX - minX) * 0.5);
      const pHy = Math.max(0.03, (maxY - minY) * 0.5);
      const pHz = Math.max(0.03, (maxZ - minZ) * 0.5);
      const contactPoints: Vec3[] = [];
      const stride = Math.max(1, Math.floor(posAttr.count / 12));
      for (let i = 0; i < posAttr.count && contactPoints.length < 14; i += stride) {
        contactPoints.push({
          x: positions[i * 3],
          y: positions[i * 3 + 1],
          z: positions[i * 3 + 2],
        });
      }

      const volumeRatio = Math.min(0.4, Math.max(0.06, (8 * pHx * pHy * pHz) / Math.max(1e-4, totalVol)));
      pieces.push({
        positions,
        normals,
        uvs,
        innerMask,
        localOffset: { x: centroid.x + avgX, y: centroid.y + avgY, z: centroid.z + avgZ },
        halfExtents: { x: pHx, y: pHy, z: pHz },
        contactPoints,
        volumeRatio,
        pieceClass: volumeRatio >= 0.14 ? 'major' : 'minor',
        distanceFromImpact: Math.hypot(
          centroid.x - imp.x,
          centroid.y - imp.y,
          centroid.z - imp.z,
        ),
      });
    }
  }
  return pieces;
}

export function generateFractureData(
  halfExtents: Vec3,
  material: BlockMaterialType,
  localImpact: Vec3,
  seed = 1,
): FracturePieceData[] {
  if (material === 'glass') {
    const pieces = generateGlassFractureData(halfExtents, localImpact, seed);
    if (pieces.length >= 3) return pieces;
  }
  if (material === 'metal') {
    const metalPieces = generateMetalTearFractureData(halfExtents, localImpact, seed);
    if (metalPieces.length >= 4) return metalPieces;
  }
  const pieces = generate3DVoronoiFractureData(
    halfExtents,
    material === 'glass' ? 'stone' : material,
    localImpact,
    seed,
  );
  if (pieces.length > 0) return pieces;

  // Deterministic fallback split into 4 asymmetric angular wedges (never a raw cube/sphere)
  const base = createBoxPolyhedron(halfExtents.x, halfExtents.y, halfExtents.z);
  const splitA = clipConvexPolyhedron(base, { x: 0.92, y: 0.35, z: 0.17 }, 0, true);
  const splitB = clipConvexPolyhedron(base, { x: -0.92, y: -0.35, z: -0.17 }, 0, true);
  const fallback: FracturePieceData[] = [];
  for (const [idx, cell] of [splitA, splitB].entries()) {
    if (!cell) continue;
    const data = finalizeFacesToPieceData(
      cell,
      halfExtents,
      localImpact,
      material,
      0,
      seed + idx * 17,
    );
    if (data) fallback.push(data);
  }
  return fallback;
}

export function buildFractureBufferGeometry(data: FracturePieceData): THREE.BufferGeometry {
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(data.positions, 3));
  geo.setAttribute('normal', new THREE.BufferAttribute(data.normals, 3));
  geo.setAttribute('uv', new THREE.BufferAttribute(data.uvs, 2));
  geo.setAttribute('aInnerFace', new THREE.BufferAttribute(data.innerMask, 1));
  geo.computeBoundingBox();
  geo.computeBoundingSphere();
  return geo;
}

export function generateFracturePieces(
  halfExtents: Vec3,
  material: BlockMaterialType,
  localImpact: Vec3,
  seed = 1,
): FracturePieceSpec[] {
  const raw = generateFractureData(halfExtents, material, localImpact, seed);
  return raw.map((d) => ({
    ...d,
    geometry: buildFractureBufferGeometry(d),
  }));
}

/**
 * Helper to ensure a BufferGeometry is non-indexed and contains valid aInnerFace + UVs.
 */
function finalizeSculptedGeometry(
  rawGeo: THREE.BufferGeometry,
  innerFn: (x: number, y: number, z: number, nx: number, ny: number, nz: number) => number,
): THREE.BufferGeometry {
  const geo = rawGeo.index ? rawGeo.toNonIndexed() : rawGeo;
  if (rawGeo.index) rawGeo.dispose();
  geo.center();
  geo.computeVertexNormals();

  const pos = geo.attributes.position as THREE.BufferAttribute;
  const nrm = geo.attributes.normal as THREE.BufferAttribute;
  const count = pos.count;
  const inner = new Float32Array(count);
  const uvs = geo.attributes.uv ? null : new Float32Array(count * 2);

  for (let i = 0; i < count; i++) {
    const x = pos.getX(i);
    const y = pos.getY(i);
    const z = pos.getZ(i);
    const nx = nrm.getX(i);
    const ny = nrm.getY(i);
    const nz = nrm.getZ(i);
    inner[i] = innerFn(x, y, z, nx, ny, nz);
    if (uvs) {
      const anx = Math.abs(nx);
      const any = Math.abs(ny);
      const anz = Math.abs(nz);
      if (any >= anx && any >= anz) {
        uvs[i * 2] = x * 1.4 + 0.5;
        uvs[i * 2 + 1] = z * 1.4 + 0.5;
      } else if (anx >= anz) {
        uvs[i * 2] = z * 1.4 + 0.5;
        uvs[i * 2 + 1] = y * 1.4 + 0.5;
      } else {
        uvs[i * 2] = x * 1.4 + 0.5;
        uvs[i * 2 + 1] = y * 1.4 + 0.5;
      }
    }
  }
  geo.setAttribute('aInnerFace', new THREE.BufferAttribute(inner, 1));
  if (uvs) geo.setAttribute('uv', new THREE.BufferAttribute(uvs, 2));
  geo.computeBoundingBox();
  geo.computeBoundingSphere();
  return geo;
}

/**
 * Generates multi-variant sculpted 3D secondary debris geometries
 * (ZERO flat cardboard prisms, ZERO smooth cubes/spheres!) for InstancedMesh pools.
 */
export function createSecondaryDebrisVariants(
  material: BlockMaterialType,
  variantCount = 3,
): THREE.BufferGeometry[] {
  const variants: THREE.BufferGeometry[] = [];

  for (let v = 0; v < variantCount; v++) {
    const rand = seededRand(
      v * 97 + (material === 'wood' ? 11 : material === 'glass' ? 23 : material === 'metal' ? 47 : 37),
    );
    if (material === 'wood') {
      // 3 distinct timber debris archetypes across variants: forked plank slab, twisted 3D splinter spike, bowed bark peel
      if (v % 3 === 0) {
        const len = 0.22 + rand() * 0.16;
        const w = 0.05 + rand() * 0.036;
        const thick = 0.025 + rand() * 0.02;
        const shape = new THREE.Shape();
        shape.moveTo(-len, -w * (0.7 + rand() * 0.22));
        shape.lineTo(-len * 0.22, -w * (0.86 + rand() * 0.2));
        shape.lineTo(len * (0.52 + rand() * 0.28), -w * 0.72);
        shape.lineTo(len * (1.08 + rand() * 0.28), -w * 0.36);
        shape.lineTo(len * 0.34, -w * 0.05);
        shape.lineTo(len * (1.24 + rand() * 0.3), w * (0.16 + rand() * 0.12));
        shape.lineTo(len * 0.44, w * 0.5);
        shape.lineTo(len * (0.9 + rand() * 0.26), w * 0.76);
        shape.lineTo(-len * 0.25, w * (0.84 + rand() * 0.18));
        shape.lineTo(-len * (0.8 + rand() * 0.18), w * 0.6);
        shape.closePath();

        const raw = new THREE.ExtrudeGeometry(shape, {
          depth: thick,
          bevelEnabled: true,
          bevelThickness: 0.006,
          bevelSize: 0.005,
          bevelSegments: 2,
          curveSegments: 1,
        });
        const pos = raw.attributes.position as THREE.BufferAttribute;
        const twist = (rand() - 0.5) * 0.48;
        for (let i = 0; i < pos.count; i++) {
          const x = pos.getX(i);
          const y = pos.getY(i);
          const z = pos.getZ(i);
          const grainWarp = Math.sin(x * 16 + v * 3.1) * 0.005 + (x > 0 ? y * twist : 0);
          const tipPinch = x > len * 0.35 ? Math.max(0.3, 1.0 - (x - len * 0.35) / len) : 1.0;
          pos.setXYZ(i, x, y, (z - thick * 0.5) * tipPinch + grainWarp);
        }
        variants.push(
          finalizeSculptedGeometry(raw, (x, _y, _z, _nx, _ny, nz) =>
            x > len * 0.22 || Math.abs(nz) < 0.72 ? 0.94 : 0.05,
          ),
        );
      } else if (v % 3 === 1) {
        // Sculpted 3D twisted splinter with irregular heptagonal rib profile & offset jagged fracture prongs
        const halfLen = 0.23 + rand() * 0.17;
        const baseW = 0.03 + rand() * 0.025;
        const baseH = 0.022 + rand() * 0.018;
        const twist = (rand() - 0.5) * 0.72;
        const bow = (rand() - 0.5) * 0.058;
        const rings = 7;
        const sides = 7;

        const stationAngles: number[] = [];
        const stationRadii: number[] = [];
        for (let s = 0; s < sides; s++) {
          stationAngles.push((s / sides) * Math.PI * 2 + (rand() - 0.5) * 0.28);
          stationRadii.push(0.56 + rand() * 0.72);
        }

        const ringPts: Vec3[][] = [];
        for (let r = 0; r < rings; r++) {
          const t = r / (rings - 1);
          const u = t * 2 - 1;
          const env = Math.sin(Math.pow(t, 0.82) * Math.PI * 0.92 + 0.14);
          const taper = 0.18 + 0.96 * env;
          const xBase = u * halfLen;
          const yBow = (1 - u * u) * bow;
          const rot = u * twist;
          const cosR = Math.cos(rot);
          const sinR = Math.sin(rot);

          const pts: Vec3[] = [];
          for (let s = 0; s < sides; s++) {
            const ang = stationAngles[s];
            const rib = 0.78 + 0.34 * Math.sin(t * 8.2 + s * 2.3 + v);
            const ly = Math.sin(ang) * baseH * stationRadii[s] * taper * rib;
            const lz = Math.cos(ang) * baseW * stationRadii[s] * taper * rib;
            const tipStagger =
              r === 0 || r === rings - 1
                ? (s % 2 === 0 ? 1.15 : -0.75) * halfLen * (0.16 + rand() * 0.18)
                : 0;
            pts.push({
              x: xBase + tipStagger,
              y: yBow + ly * cosR - lz * sinR,
              z: ly * sinR + lz * cosR,
            });
          }
          ringPts.push(pts);
        }

        const tailApex: Vec3 = {
          x: -halfLen * (1.28 + rand() * 0.28),
          y: (rand() - 0.5) * baseH * 0.45,
          z: (rand() - 0.5) * baseW * 0.35,
        };
        const headApex: Vec3 = {
          x: halfLen * (1.32 + rand() * 0.32),
          y: (rand() - 0.5) * baseH * 0.45,
          z: (rand() - 0.5) * baseW * 0.35,
        };

        const posArr: number[] = [];
        const nrmArr: number[] = [];
        const uvArr: number[] = [];
        const maskArr: number[] = [];

        const emitTri = (a: Vec3, b: Vec3, c: Vec3, innerVal: number) => {
          const e1 = sub(b, a);
          const e2 = sub(c, a);
          const fn = normalize(cross(e1, e2));
          for (const pt of [a, b, c]) {
            posArr.push(pt.x, pt.y, pt.z);
            nrmArr.push(fn.x, fn.y, fn.z);
            uvArr.push(pt.x * 1.6 + 0.5, (pt.y + pt.z) * 2.4 + 0.5);
            maskArr.push(innerVal);
          }
        };

        for (let r = 0; r < rings - 1; r++) {
          for (let s = 0; s < sides; s++) {
            const sn = (s + 1) % sides;
            const a = ringPts[r][s];
            const b = ringPts[r][sn];
            const c = ringPts[r + 1][sn];
            const d = ringPts[r + 1][s];
            const innerVal = s <= 1 ? 0.0 : s === 2 || s === 6 ? 0.78 : 0.96;
            emitTri(a, c, b, innerVal);
            emitTri(a, d, c, innerVal);
          }
        }
        for (let s = 0; s < sides; s++) {
          const sn = (s + 1) % sides;
          emitTri(tailApex, ringPts[0][s], ringPts[0][sn], 1.0);
          emitTri(headApex, ringPts[rings - 1][sn], ringPts[rings - 1][s], 1.0);
        }

        const geo = new THREE.BufferGeometry();
        geo.setAttribute('position', new THREE.BufferAttribute(new Float32Array(posArr), 3));
        geo.setAttribute('normal', new THREE.BufferAttribute(new Float32Array(nrmArr), 3));
        geo.setAttribute('uv', new THREE.BufferAttribute(new Float32Array(uvArr), 2));
        geo.setAttribute('aInnerFace', new THREE.BufferAttribute(new Float32Array(maskArr), 1));
        geo.center();
        geo.computeBoundingBox();
        geo.computeBoundingSphere();
        variants.push(geo);
      } else {
        // Tapered curved wood wedge/peel with split diagonal grain fracture
        const len = 0.2 + rand() * 0.14;
        const w = 0.065 + rand() * 0.04;
        const shape = new THREE.Shape();
        shape.moveTo(-len, -w * 0.22);
        shape.lineTo(-len * 0.15, -w * (0.78 + rand() * 0.25));
        shape.lineTo(len * 0.85, -w * 0.42);
        shape.lineTo(len * (1.1 + rand() * 0.2), w * 0.08);
        shape.lineTo(len * 0.35, w * (0.85 + rand() * 0.2));
        shape.lineTo(-len * 0.65, w * 0.55);
        shape.closePath();
        const raw = new THREE.ExtrudeGeometry(shape, {
          depth: 0.02 + rand() * 0.014,
          bevelEnabled: true,
          bevelThickness: 0.007,
          bevelSize: 0.006,
          bevelSegments: 2,
          curveSegments: 1,
        });
        const pos = raw.attributes.position as THREE.BufferAttribute;
        const arch = (rand() - 0.5) * 0.18;
        for (let i = 0; i < pos.count; i++) {
          const x = pos.getX(i);
          const y = pos.getY(i);
          const z = pos.getZ(i);
          pos.setXYZ(i, x, y, z + (x * x) * arch);
        }
        variants.push(
          finalizeSculptedGeometry(raw, (_x, _y, _z, _nx, _ny, nz) => (Math.abs(nz) < 0.78 ? 0.92 : 0.08)),
        );
      }
    } else if (material === 'glass') {
      // 3 distinct razor conchoidal glass shard silhouettes
      const pts: THREE.Vector2[] = [];
      const sub = v % 3;
      const sides = sub === 0 ? 4 + (v % 2) : sub === 1 ? 6 : 5 + (v % 3);
      for (let i = 0; i < sides; i++) {
        const ang = (i / sides) * Math.PI * 2 + (rand() - 0.5) * 0.44;
        const r =
          sub === 0
            ? (i === 0 ? 0.34 : i === 2 ? 0.24 : 0.08) + rand() * 0.1
            : sub === 1
              ? (i % 2 === 0 ? 0.25 : 0.13) + rand() * 0.11
              : (i === 0 ? 0.28 : 0.14) + rand() * 0.14;
        pts.push(new THREE.Vector2(Math.cos(ang) * r, Math.sin(ang) * r));
      }
      const shape = new THREE.Shape(pts);
      const raw = new THREE.ExtrudeGeometry(shape, {
        depth: (sub === 2 ? 0.032 : 0.018) + rand() * 0.014,
        bevelEnabled: true,
        bevelThickness: 0.009,
        bevelSize: 0.013,
        bevelSegments: 3,
        curveSegments: 1,
      });
      variants.push(
        finalizeSculptedGeometry(raw, (_x, _y, _z, _nx, _ny, nz) => (Math.abs(nz) < 0.84 ? 1.0 : 0.0)),
      );
    } else if (material === 'metal') {
      // 3 distinct twisted/bent/notched steel shrapnel shapes
      const sub = v % 3;
      const w = (sub === 0 ? 0.19 : sub === 1 ? 0.16 : 0.14) + rand() * 0.09;
      const h = (sub === 1 ? 0.12 : 0.085) + rand() * 0.06;
      const shape = new THREE.Shape();
      if (sub === 1) {
        // Bent L-flange / bracket tear
        shape.moveTo(-w, -h);
        shape.lineTo(w * 0.9, -h * 0.72);
        shape.lineTo(w * 0.72, -h * 0.15);
        shape.lineTo(-w * 0.18, -h * 0.1);
        shape.lineTo(-w * 0.12, h * (0.9 + rand() * 0.25));
        shape.lineTo(-w * 0.88, h * 0.76);
        shape.closePath();
      } else {
        shape.moveTo(-w, -h * 0.65);
        shape.lineTo(-w * 0.35, -h * (0.9 + rand() * 0.28));
        shape.lineTo(w * 0.18, -h * 0.52);
        shape.lineTo(w * 0.85, -h * 0.68);
        shape.lineTo(w * (1.02 + rand() * 0.2), h * 0.15);
        shape.lineTo(w * 0.35, h * (0.78 + rand() * 0.35));
        shape.lineTo(-w * 0.15, h * 0.58);
        shape.lineTo(-w * 0.72, h * 0.92);
        shape.closePath();
      }

      const raw = new THREE.ExtrudeGeometry(shape, {
        depth: 0.022 + rand() * 0.016,
        bevelEnabled: true,
        bevelThickness: 0.008,
        bevelSize: 0.008,
        bevelSegments: 3,
        curveSegments: 1,
      });
      const pos = raw.attributes.position as THREE.BufferAttribute;
      const bend = (sub === 2 ? 3.2 : 1.9) + rand() * 1.6;
      const twistAmt = (rand() - 0.5) * 1.5;
      for (let i = 0; i < pos.count; i++) {
        const x = pos.getX(i);
        const y = pos.getY(i);
        const z = pos.getZ(i);
        const dimple = spatialHash3(x * 20, y * 20, z * 20, v * 17 + 3) * 0.005;
        const zBent = z + x * x * bend + y * x * twistAmt + dimple;
        pos.setXYZ(i, x, y, zBent);
      }
      variants.push(
        finalizeSculptedGeometry(raw, (_x, _y, _z, _nx, _ny, nz) => (Math.abs(nz) < 0.72 ? 1.0 : 0.0)),
      );
    } else {
      // 12-cut craggy alpine granite / split masonry rubble slab (flat-bedded spall, blocky chunk, or angular wedge)
      const sub = v % 3;
      let poly: PolyFace[] | null = createBoxPolyhedron(
        sub === 0 ? 0.29 : sub === 1 ? 0.21 : 0.25,
        sub === 0 ? 0.13 : sub === 1 ? 0.21 : 0.16,
        sub === 0 ? 0.24 : sub === 1 ? 0.20 : 0.17,
      );
      const cuts: Vec3[] = [
        { x: 0.78, y: 0.52, z: 0.34 },
        { x: -0.68, y: 0.54, z: -0.49 },
        { x: 0.36, y: -0.82, z: 0.44 },
        { x: -0.56, y: -0.34, z: 0.75 },
        { x: 0.18, y: 0.86, z: -0.47 },
        { x: -0.86, y: 0.14, z: 0.49 },
        { x: 0.58, y: -0.45, z: -0.68 },
        { x: 0.24, y: 0.28, z: 0.92 },
        { x: -0.42, y: 0.74, z: 0.52 },
        { x: 0.84, y: -0.18, z: -0.51 },
        { x: -0.22, y: -0.88, z: -0.41 },
        { x: 0.48, y: 0.64, z: -0.59 },
      ];
      for (let c = 0; c < cuts.length; c++) {
        const raw = cuts[c];
        const n = normalize({
          x: raw.x + (rand() - 0.5) * 0.48,
          y: raw.y + (rand() - 0.5) * 0.48,
          z: raw.z + (rand() - 0.5) * 0.48,
        });
        if (poly) {
          const clipped = clipConvexPolyhedron(
            poly,
            n,
            (sub === 0 ? 0.092 : 0.104) + rand() * 0.088,
            c % 4 !== 0,
          );
          if (clipped && clipped.length >= 5) {
            poly = clipped;
          }
        }
      }
      let stoneGeo: THREE.BufferGeometry | null = null;
      if (poly) {
        const data = finalizeFacesToPieceData(
          poly,
          { x: 0.30, y: 0.22, z: 0.26 },
          { x: 0, y: 0, z: 0 },
          'stone',
          0,
          v * 73 + 9,
        );
        if (data) {
          stoneGeo = buildFractureBufferGeometry(data);
        }
      }
      if (!stoneGeo) {
        const fbPoly = createBoxPolyhedron(0.22, 0.16, 0.19);
        const fbClip = clipConvexPolyhedron(fbPoly, { x: 0.7, y: 0.5, z: 0.4 }, 0.08, true) ?? fbPoly;
        const fbData = finalizeFacesToPieceData(
          fbClip,
          { x: 0.24, y: 0.18, z: 0.21 },
          { x: 0, y: 0, z: 0 },
          'stone',
          0,
          v * 31 + 3,
        )!;
        stoneGeo = buildFractureBufferGeometry(fbData);
      }
      variants.push(stoneGeo);
    }
  }

  return variants;
}

/**
 * Generates angular sculpted torn sod-crust slabs & fractured stratified hardpan/shale earth wedges
 * (ZERO round meatballs!) for hyper-realistic crater ejecta and upturned berm debris.
 */
export function createSoilClodVariants(variantCount = 4): THREE.BufferGeometry[] {
  const variants: THREE.BufferGeometry[] = [];
  for (let v = 0; v < variantCount; v++) {
    const rand = seededRand(v * 131 + 59);
    if (v % 2 === 1) {
      // Stratified fractured shale/hardpan earth wedge (10 cleavage cuts -> sharp angular rock-earth slab)
      let poly: PolyFace[] | null = createBoxPolyhedron(0.24, 0.12, 0.21);
      const cuts: Vec3[] = [
        { x: 0.82, y: 0.44, z: 0.36 },
        { x: -0.74, y: 0.48, z: -0.46 },
        { x: 0.32, y: -0.84, z: 0.43 },
        { x: -0.58, y: -0.28, z: 0.76 },
        { x: 0.16, y: 0.88, z: -0.44 },
        { x: -0.88, y: 0.18, z: 0.44 },
        { x: 0.62, y: -0.42, z: -0.66 },
        { x: 0.22, y: 0.34, z: 0.91 },
        { x: -0.44, y: 0.72, z: 0.54 },
        { x: 0.76, y: -0.32, z: -0.56 },
      ];
      for (let c = 0; c < cuts.length; c++) {
        const raw = cuts[c];
        const n = normalize({
          x: raw.x + (rand() - 0.5) * 0.42,
          y: raw.y + (rand() - 0.5) * 0.34,
          z: raw.z + (rand() - 0.5) * 0.42,
        });
        if (poly) {
          const clipped = clipConvexPolyhedron(poly, n, 0.088 + rand() * 0.082, true);
          if (clipped && clipped.length >= 5) {
            poly = clipped;
          }
        }
      }
      if (poly) {
        const data = finalizeFacesToPieceData(
          poly,
          { x: 0.26, y: 0.15, z: 0.23 },
          { x: 0, y: 0, z: 0 },
          'stone',
          0,
          v * 97 + 19,
        );
        if (data) {
          // Remap innerMask so upward top crust preserves turf-loam hint while sheared sides stay dark subsoil
          for (let i = 0; i < data.innerMask.length; i++) {
            const ny = data.normals[i * 3 + 1];
            data.innerMask[i] = ny > 0.48 ? 0.12 : 0.88;
          }
          variants.push(buildFractureBufferGeometry(data));
          continue;
        }
      }
    }

    // Angular torn sod-turf crust slab with sheared planar cleavage sides & lumpy root underside
    const raw = new THREE.IcosahedronGeometry(0.185, 2);
    const nonIdx = raw.index ? raw.toNonIndexed() : raw;
    if (raw.index) raw.dispose();

    const pos = nonIdx.attributes.position as THREE.BufferAttribute;
    const sx = 1.15 + rand() * 0.45;
    const sy = 0.36 + rand() * 0.16;
    const sz = 0.88 + rand() * 0.42;
    const seed = v * 29.7 + 7.1;

    // 5 vertical/angled shear planes to break spherical silhouette into torn turf slabs
    const planes: Array<{ nx: number; ny: number; nz: number; d: number }> = [];
    for (let p = 0; p < 5; p++) {
      const ang = (p / 5) * Math.PI * 2 + (rand() - 0.5) * 0.45;
      const tilt = (rand() - 0.5) * 0.42;
      const n = normalize({ x: Math.cos(ang), y: tilt, z: Math.sin(ang) });
      planes.push({ nx: n.x, ny: n.y, nz: n.z, d: 0.095 + rand() * 0.055 });
    }

    for (let i = 0; i < pos.count; i++) {
      const ox = pos.getX(i);
      const oy = pos.getY(i);
      const oz = pos.getZ(i);
      // Sample noise using quantized original coords so shared triangle corners deform identically
      const qx = Math.round(ox * 40);
      const qy = Math.round(oy * 40);
      const qz = Math.round(oz * 40);
      const n1 = spatialHash3(qx, qy, qz, seed);
      const n2 = Math.sin(ox * 20.0 + seed) * Math.cos(oz * 18.0 - seed * 0.7) * Math.sin(oy * 14.0 + 1.2);
      const disp = 1.0 + n1 * 0.22 + n2 * 0.16;
      const flatY = oy < 0 ? oy * 0.74 : oy;

      let x = ox * sx * disp;
      let y = flatY * sy * disp;
      let z = oz * sz * disp;

      for (const pl of planes) {
        const proj = x * pl.nx + y * pl.ny + z * pl.nz;
        if (proj > pl.d) {
          const push = (proj - pl.d) * 0.92;
          x -= pl.nx * push;
          y -= pl.ny * push;
          z -= pl.nz * push;
        }
      }
      pos.setXYZ(i, x, y, z);
    }

    variants.push(
      finalizeSculptedGeometry(nonIdx, (_x, y, _z, _nx, ny) => (ny > 0.42 && y > -0.01 ? 0.08 : 0.92)),
    );
  }
  return variants;
}

/**
 * Generates sculpted forged-iron architectural hardware variants (beveled L-brackets,
 * twisted riveted tie-straps, and sheared hinge plates) replacing plain BoxGeometry.
 */
export function createIronHardwareVariants(variantCount = 3): THREE.BufferGeometry[] {
  const variants: THREE.BufferGeometry[] = [];
  for (let v = 0; v < variantCount; v++) {
    const rand = seededRand(v * 149 + 83);
    const shape = new THREE.Shape();
    if (v % 3 === 0) {
      // Forged corner L-bracket with chamfered heel
      shape.moveTo(-0.11, -0.04);
      shape.lineTo(0.11, -0.04);
      shape.lineTo(0.11, -0.008);
      shape.lineTo(-0.068, -0.008);
      shape.lineTo(-0.068, 0.085);
      shape.lineTo(-0.11, 0.085);
      shape.closePath();
    } else if (v % 3 === 1) {
      // Flared riveted medieval iron tie-strap
      shape.moveTo(-0.14, -0.022);
      shape.lineTo(-0.08, -0.032);
      shape.lineTo(0.08, -0.028);
      shape.lineTo(0.13, -0.042);
      shape.lineTo(0.14, 0.022);
      shape.lineTo(0.06, 0.03);
      shape.lineTo(-0.07, 0.026);
      shape.lineTo(-0.135, 0.036);
      shape.closePath();
    } else {
      // Notched sheared hinge-plate / spike
      shape.moveTo(-0.12, -0.038);
      shape.lineTo(0.09, -0.026);
      shape.lineTo(0.135, 0.0);
      shape.lineTo(0.085, 0.03);
      shape.lineTo(-0.12, 0.042);
      shape.lineTo(-0.10, 0.0);
      shape.closePath();
    }

    const raw = new THREE.ExtrudeGeometry(shape, {
      depth: 0.038 + rand() * 0.016,
      bevelEnabled: true,
      bevelThickness: 0.006,
      bevelSize: 0.006,
      bevelSegments: 2,
      curveSegments: 2,
    });
    const pos = raw.attributes.position as THREE.BufferAttribute;
    const twist = (rand() - 0.5) * 2.2;
    for (let i = 0; i < pos.count; i++) {
      const x = pos.getX(i);
      const y = pos.getY(i);
      const z = pos.getZ(i);
      pos.setXYZ(i, x, y + x * x * 1.1, z + x * y * twist);
    }
    variants.push(
      finalizeSculptedGeometry(raw, (_x, _y, _z, nx, ny, nz) => (Math.abs(nx) > 0.78 || Math.abs(ny) > 0.78 || Math.abs(nz) < 0.4 ? 0.9 : 0.0)),
    );
  }
  return variants;
}

function recenterPolyFaces(faces: PolyFace[], offset: Vec3): PolyFace[] {
  return faces.map((f) => ({
    normal: { ...f.normal },
    isInner: f.isInner,
    vertices: f.vertices.map((v) => ({
      x: v.x - offset.x,
      y: v.y - offset.y,
      z: v.z - offset.z,
    })),
  }));
}

/**
 * Pure-math progressive cleavage for partially damaged blocks & snapping beams (Node-testable).
 * Supports:
 * - 'split': snaps elongated beams/pillars across an oblique fractured cleavage plane into two surviving sub-bodies + break shards.
 * - 'chip': cleaves a struck corner/face off a block into 2-4 Voronoi shards while sculpting the surviving masonry/wood/glass block.
 */
export function computePartialCleavage(
  halfExtents: Vec3,
  material: BlockMaterialType,
  localImpact: Vec3,
  localDir: Vec3,
  severity: number,
  seed: number,
  existingFaces?: PolyFace[],
): PartialCleavageData | null {
  const rand = seededRand(seed);
  const baseFaces = existingFaces && existingFaces.length >= 4
    ? existingFaces
    : createBoxPolyhedron(halfExtents.x, halfExtents.y, halfExtents.z);

  const dims = [halfExtents.x, halfExtents.y, halfExtents.z];
  let majorAxis: 0 | 1 | 2 = 0;
  if (dims[1] > dims[majorAxis]) majorAxis = 1;
  if (dims[2] > dims[majorAxis]) majorAxis = 2;
  const minDim = Math.min(dims[0], dims[1], dims[2]);
  const maxDim = dims[majorAxis];
  const aspect = maxDim / Math.max(0.05, minDim);
  const grainAxis = majorAxis;

  const impArr = [localImpact.x, localImpact.y, localImpact.z];
  const projMajor = impArr[majorAxis];
  const canBeamSplit =
    aspect >= 2.2 &&
    maxDim >= 0.75 &&
    Math.abs(projMajor) < maxDim * 0.62 &&
    (material === 'wood' || material === 'stone') &&
    severity >= 0.45;

  if (canBeamSplit) {
    // Snap elongated beam/column along an oblique splintered/scarf cleavage plane
    const splitCoord = Math.max(-maxDim * 0.48, Math.min(maxDim * 0.48, projMajor));
    const nVec: Vec3 = {
      x: majorAxis === 0 ? 1 : (rand() - 0.5) * 0.65,
      y: majorAxis === 1 ? 1 : (rand() - 0.5) * 0.55,
      z: majorAxis === 2 ? 1 : (rand() - 0.5) * 0.65,
    };
    const planeN = normalize(nVec);
    const planeCenter: Vec3 = {
      x: majorAxis === 0 ? splitCoord : 0,
      y: majorAxis === 1 ? splitCoord : 0,
      z: majorAxis === 2 ? splitCoord : 0,
    };
    const planeD = dot(planeN, planeCenter);
    const gap = Math.min(0.06, maxDim * 0.045);

    const facesA = clipConvexPolyhedron(baseFaces, planeN, planeD - gap, true);
    const negN: Vec3 = { x: -planeN.x, y: -planeN.y, z: -planeN.z };
    const facesB = clipConvexPolyhedron(baseFaces, negN, -(planeD + gap), true);
    if (facesA && facesB && facesA.length >= 4 && facesB.length >= 4) {
      const dataA = finalizeFacesToPieceData(
        facesA,
        halfExtents,
        localImpact,
        material,
        grainAxis,
        seed + 11,
      );
      const dataB = finalizeFacesToPieceData(
        facesB,
        halfExtents,
        localImpact,
        material,
        grainAxis,
        seed + 29,
      );
      if (dataA && dataB && dataA.volumeRatio >= 0.16 && dataB.volumeRatio >= 0.16) {
        const recenteredA = recenterPolyFaces(facesA, dataA.localOffset);
        const recenteredB = recenterPolyFaces(facesB, dataB.localOffset);

        // Generate 2-3 small break-zone shards from the cleavage seam
        const detachedPieces: FracturePieceData[] = [];
        const seamHalf: Vec3 = {
          x: Math.max(0.06, Math.min(halfExtents.x, majorAxis === 0 ? gap * 2.4 : halfExtents.x * 0.72)),
          y: Math.max(0.06, Math.min(halfExtents.y, majorAxis === 1 ? gap * 2.4 : halfExtents.y * 0.72)),
          z: Math.max(0.06, Math.min(halfExtents.z, majorAxis === 2 ? gap * 2.4 : halfExtents.z * 0.72)),
        };
        const seamSeeds = generate3DVoronoiFractureData(
          seamHalf,
          material,
          { x: 0, y: 0, z: 0 },
          seed + 71,
        );
        for (let k = 0; k < Math.min(3, seamSeeds.length); k++) {
          const sp = seamSeeds[k];
          sp.localOffset.x += planeCenter.x;
          sp.localOffset.y += planeCenter.y;
          sp.localOffset.z += planeCenter.z;
          detachedPieces.push(sp);
        }

        return {
          kind: 'split',
          survivorA: {
            polyFaces: recenteredA,
            halfExtents: dataA.halfExtents,
            centroidOffset: dataA.localOffset,
            volumeRatio: dataA.volumeRatio,
            pieceData: dataA,
          },
          survivorB: {
            polyFaces: recenteredB,
            halfExtents: dataB.halfExtents,
            centroidOffset: dataB.localOffset,
            volumeRatio: dataB.volumeRatio,
            pieceData: dataB,
          },
          detachedPieces,
        };
      }
    }
  }

  // Localized corner/face cleavage: slice off 18%-36% near localImpact while keeping sturdy core survivor
  const clampedImp: Vec3 = {
    x: Math.max(-halfExtents.x, Math.min(halfExtents.x, localImpact.x)),
    y: Math.max(-halfExtents.y, Math.min(halfExtents.y, localImpact.y)),
    z: Math.max(-halfExtents.z, Math.min(halfExtents.z, localImpact.z)),
  };
  let cutNormalRaw: Vec3 = {
    x: clampedImp.x / Math.max(0.08, halfExtents.x) - localDir.x * 0.35 + (rand() - 0.5) * 0.38,
    y: clampedImp.y / Math.max(0.08, halfExtents.y) - localDir.y * 0.35 + (rand() - 0.5) * 0.38,
    z: clampedImp.z / Math.max(0.08, halfExtents.z) - localDir.z * 0.35 + (rand() - 0.5) * 0.38,
  };
  if (Math.hypot(cutNormalRaw.x, cutNormalRaw.y, cutNormalRaw.z) < 0.15) {
    cutNormalRaw = { x: 0.72, y: 0.55, z: 0.42 };
  }
  const cutN = normalize(cutNormalRaw);

  // Compute support extent along cutN so cleavage removes ~22-34% depth from that side
  let minProj = Infinity;
  let maxProj = -Infinity;
  for (const f of baseFaces) {
    for (const v of f.vertices) {
      const p = dot(v, cutN);
      if (p < minProj) minProj = p;
      if (p > maxProj) maxProj = p;
    }
  }
  const span = maxProj - minProj;
  if (span < 0.08) return null;
  const chipFraction = 0.22 + Math.min(0.14, severity * 0.12);
  const cutD = maxProj - span * chipFraction;

  const survivorFaces = clipConvexPolyhedron(baseFaces, cutN, cutD, true);
  const chipCapFaces = clipConvexPolyhedron(
    baseFaces,
    { x: -cutN.x, y: -cutN.y, z: -cutN.z },
    -cutD,
    true,
  );
  if (!survivorFaces || survivorFaces.length < 4 || !chipCapFaces || chipCapFaces.length < 4) {
    return null;
  }

  const survivorData = finalizeFacesToPieceData(
    survivorFaces,
    halfExtents,
    localImpact,
    material,
    grainAxis,
    seed + 37,
  );
  if (!survivorData || survivorData.volumeRatio < 0.42) return null;

  // Sub-fracture the detached cap polyhedron into 2..4 sharp Voronoi shards
  const capSummary = finalizeFacesToPieceData(
    chipCapFaces,
    halfExtents,
    localImpact,
    material,
    grainAxis,
    seed + 51,
  );
  const detachedPieces: FracturePieceData[] = [];
  if (capSummary) {
    const splitDirA = normalize({
      x: cutN.z + (rand() - 0.5) * 0.4,
      y: cutN.x + (rand() - 0.5) * 0.4,
      z: -cutN.y + (rand() - 0.5) * 0.4,
    });
    const dSplit = dot(capSummary.localOffset, splitDirA);
    const subA = clipConvexPolyhedron(chipCapFaces, splitDirA, dSplit, true);
    const subB = clipConvexPolyhedron(
      chipCapFaces,
      { x: -splitDirA.x, y: -splitDirA.y, z: -splitDirA.z },
      -dSplit,
      true,
    );
    const subPolys = [subA, subB].filter((p): p is PolyFace[] => Boolean(p && p.length >= 4));
    if (subPolys.length > 0) {
      for (let s = 0; s < subPolys.length; s++) {
        const piece = finalizeFacesToPieceData(
          subPolys[s],
          halfExtents,
          localImpact,
          material,
          grainAxis,
          seed + 91 + s * 19,
        );
        if (piece) detachedPieces.push(piece);
      }
    } else {
      detachedPieces.push(capSummary);
    }
  }

  return {
    kind: 'chip',
    survivorA: {
      polyFaces: recenterPolyFaces(survivorFaces, survivorData.localOffset),
      halfExtents: survivorData.halfExtents,
      centroidOffset: survivorData.localOffset,
      volumeRatio: survivorData.volumeRatio,
      pieceData: survivorData,
    },
    detachedPieces,
  };
}

/**
 * Creates a tessellated metal armor block geometry supporting true plastic vertex denting
 * with per-vertex plastic strain stored in aInnerFace (`0` = smooth forged steel, `>0` = bruised/tempered crease).
 */
export function createTessellatedMetalGeometry(hx: number, hy: number, hz: number): THREE.BufferGeometry {
  const segX = Math.max(4, Math.min(10, Math.round(hx * 6)));
  const segY = Math.max(4, Math.min(10, Math.round(hy * 6)));
  const segZ = Math.max(4, Math.min(10, Math.round(hz * 6)));
  const raw = new THREE.BoxGeometry(hx * 2, hy * 2, hz * 2, segX, segY, segZ);
  const geo = raw.index ? raw.toNonIndexed() : raw;
  if (raw.index) raw.dispose();
  const count = geo.attributes.position.count;
  geo.setAttribute('aInnerFace', new THREE.BufferAttribute(new Float32Array(count), 1));
  geo.computeBoundingBox();
  geo.computeBoundingSphere();
  return geo;
}

/**
 * Plastically indents a tessellated metal BufferGeometry around `localImpact` with a
 * volume-conserving extruded rim bulge and heat-temper strain attribute (`aInnerFace`).
 */
export function deformMetalGeometry(
  geo: THREE.BufferGeometry,
  halfExtents: Vec3,
  localImpact: Vec3,
  localDir: Vec3,
  radius: number,
  depth: number,
  seed = 1,
): void {
  const pos = geo.attributes.position as THREE.BufferAttribute;
  const inner = geo.attributes.aInnerFace as THREE.BufferAttribute | undefined;
  const r = Math.max(0.22, radius);
  const maxR = r * 1.48;
  const dirLen = Math.hypot(localDir.x, localDir.y, localDir.z);
  const dx = dirLen > 1e-4 ? localDir.x / dirLen : -Math.sign(localImpact.x || 1);
  const dy = dirLen > 1e-4 ? localDir.y / dirLen : 0;
  const dz = dirLen > 1e-4 ? localDir.z / dirLen : 0;
  const minFloorX = halfExtents.x * 0.28;
  const minFloorY = halfExtents.y * 0.28;
  const minFloorZ = halfExtents.z * 0.28;

  for (let i = 0; i < pos.count; i++) {
    const vx = pos.getX(i);
    const vy = pos.getY(i);
    const vz = pos.getZ(i);
    const dist = Math.hypot(vx - localImpact.x, vy - localImpact.y, vz - localImpact.z);
    if (dist > maxR) continue;

    const u = dist / r;
    const craterPush = u < 0.85 ? Math.pow(1 - (u / 0.85) * (u / 0.85), 1.5) * depth : 0;
    const rimBulge = Math.exp(-Math.pow((u - 0.96) / 0.24, 2)) * depth * 0.34;
    const ripple = (spatialHash3(vx * 8, vy * 8, vz * 8, seed) * 0.14 + 0.86);

    // Direction away from center for rim bulge, inward along impact dir for dent crater
    const cLen = Math.hypot(vx, vy, vz) || 1;
    const outX = vx / cLen;
    const outY = vy / cLen;
    const outZ = vz / cLen;

    let nx = vx + dx * craterPush * ripple + outX * rimBulge;
    let ny = vy + dy * craterPush * ripple + outY * rimBulge;
    let nz = vz + dz * craterPush * ripple + outZ * rimBulge;

    // Prevent concave faces from collapsing completely across thin plate center
    if (Math.sign(vx) === Math.sign(nx) && Math.abs(nx) < minFloorX && Math.abs(vx) > minFloorX) {
      nx = Math.sign(vx) * minFloorX;
    }
    if (Math.sign(vy) === Math.sign(ny) && Math.abs(ny) < minFloorY && Math.abs(vy) > minFloorY) {
      ny = Math.sign(vy) * minFloorY;
    }
    if (Math.sign(vz) === Math.sign(nz) && Math.abs(nz) < minFloorZ && Math.abs(vz) > minFloorZ) {
      nz = Math.sign(vz) * minFloorZ;
    }

    pos.setXYZ(i, nx, ny, nz);
    if (inner) {
      const strain = Math.min(1, inner.getX(i) + (craterPush > 0.01 ? 0.82 : rimBulge * 2.2));
      inner.setX(i, strain);
    }
  }

  pos.needsUpdate = true;
  if (inner) inner.needsUpdate = true;
  geo.computeVertexNormals();
  geo.computeBoundingBox();
  geo.computeBoundingSphere();
}
