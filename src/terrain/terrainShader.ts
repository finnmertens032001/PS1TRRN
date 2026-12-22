/**
 * PSX terrain material: quantized satellite tile multiplied with dual-scale procedural
 * grime detail up close, slope-based side-projected cliff rock strata, plus per-chunk R8
 * forest density shader blending:
 * - Close/mid forest floor needle & leaf litter darkening (covers bare ground between trees)
 * - Far-band noisy canopy crowns with self-shadowing, slope relief, and spruce/broadleaf tint
 */

import * as THREE from 'three';
import type { PsxSharedUniforms } from '../style/psxShaderChunks';
import type { GroundDetailTextureSet } from '../textures/groundDetail';

export interface TerrainUvOptions {
  /** True when geometry supplies a `uvTile` attribute mapping to the parent z13 tile. */
  useTileUvAttr?: boolean;
  /** True when `beachMap` is cropped to the cell's local [0,1] UV instead of tile-wide UV. */
  beachUsesLocalUv?: boolean;
}

export function createTerrainMaterial(
  satTex: THREE.Texture,
  grimeMap: THREE.Texture,
  cliffMap: THREE.Texture,
  shared: PsxSharedUniforms,
  forestDensityMap?: THREE.Texture | null,
  forestCanopyMap?: THREE.Texture | null,
  forestFloorMap?: THREE.Texture | null,
  waterBedMap?: THREE.Texture | null,
  beachMap?: THREE.Texture | null,
  groundDetail?: GroundDetailTextureSet | null,
  uvOpts?: TerrainUvOptions,
): THREE.MeshLambertMaterial {
  const mat = new THREE.MeshLambertMaterial({
    map: satTex,
    color: 0xffffff,
    vertexColors: true,
    flatShading: false,
  });

  const hasForest = Boolean(forestDensityMap && forestCanopyMap && forestFloorMap);
  const hasWaterBed = Boolean(waterBedMap);
  const hasBeach = Boolean(beachMap);
  const hasDetail = Boolean(groundDetail);
  const useTileUvAttr = Boolean(uvOpts?.useTileUvAttr);
  const beachUsesLocalUv = Boolean(uvOpts?.beachUsesLocalUv);
  const tileUvExpr = useTileUvAttr ? 'vTileUv' : 'vMapUv';
  const beachUvExpr = beachUsesLocalUv ? 'vMapUv' : tileUvExpr;
  mat.customProgramCacheKey = () =>
    `psx-terrain-v11-${hasForest ? 'f1' : 'f0'}-${hasWaterBed ? 'w1' : 'w0'}-${hasBeach ? 'b1' : 'b0'}-${hasDetail ? 'd1' : 'd0'}-${useTileUvAttr ? 't1' : 't0'}-${beachUsesLocalUv ? 'bl1' : 'bl0'}`;

  mat.onBeforeCompile = (shader) => {
    shader.uniforms.uGrimeMap = { value: grimeMap };
    shader.uniforms.uCliffMap = { value: cliffMap };
    shader.uniforms.uResolution = shared.uResolution;
    shader.uniforms.uSnapEnabled = shared.uSnapEnabled;
    shader.uniforms.uAffineEnabled = shared.uAffineEnabled;
    shader.uniforms.uCloudShadowTex = shared.uCloudShadowTex;
    shader.uniforms.uCloudShadowOffset = shared.uCloudShadowOffset;
    shader.uniforms.uCloudShadowScale = shared.uCloudShadowScale;
    shader.uniforms.uCloudCoverage = shared.uCloudCoverage;
    shader.uniforms.uCloudShadowsOn = shared.uCloudShadowsOn;
    shader.uniforms.uCameraPos = shared.uCameraPos;
    shader.uniforms.uTreeLineM = shared.uTreeLineM;
    shader.uniforms.uBaseElevation = shared.uBaseElevation;
    shader.uniforms.uForestMidRadiusM = shared.uForestMidRadiusM;
    shader.uniforms.uDebugView = shared.uDebugView;
    if (hasForest) {
      shader.uniforms.uForestDensityMap = { value: forestDensityMap };
      shader.uniforms.uForestCanopyMap = { value: forestCanopyMap };
      shader.uniforms.uForestCanopyMeanLuma = {
        value: (forestCanopyMap?.userData?.meanLuma as number | undefined) ?? 0.22,
      };
      shader.uniforms.uForestFloorMap = { value: forestFloorMap };
    }
    if (hasWaterBed) {
      shader.uniforms.uWaterBedMap = { value: waterBedMap };
    }
    if (hasBeach) {
      shader.uniforms.uBeachMap = { value: beachMap };
    }
    if (groundDetail) {
      shader.uniforms.uMeadowAtlas = { value: groundDetail.meadowAtlas };
      shader.uniforms.uEarthAtlas = { value: groundDetail.earthAtlas };
      shader.uniforms.uForestDetailAtlas = { value: groundDetail.forestDetailAtlas };
      shader.uniforms.uMeadowMeanLuma = { value: groundDetail.meadowMeanLuma };
      shader.uniforms.uEarthMeanLuma = { value: groundDetail.earthMeanLuma };
      shader.uniforms.uForestMeanLuma = { value: groundDetail.forestMeanLuma };
    }

    shader.vertexShader = shader.vertexShader
      .replace(
        '#include <common>',
        `#include <common>
        uniform vec2 uResolution;
        uniform float uSnapEnabled;
        ${useTileUvAttr ? 'attribute vec2 uvTile;\nvarying vec2 vTileUv;' : ''}
        varying vec3 vTerrainWorldPos;
        varying vec3 vTerrainWorldNormal;
        varying vec3 vPsxTerrainAffine;`,
      )
      .replace(
        '#include <project_vertex>',
        `#include <project_vertex>
        vTerrainWorldPos = (modelMatrix * vec4(transformed, 1.0)).xyz;
        vTerrainWorldNormal = normalize(mat3(modelMatrix) * objectNormal);
        ${useTileUvAttr ? 'vTileUv = uvTile;' : ''}
        if (uSnapEnabled > 0.5) {
          vec2 grid = max(uResolution * 0.5, vec2(64.0));
          vec4 sn = gl_Position;
          sn.xy = floor((sn.xy / max(sn.w, 0.001)) * grid + 0.5) / grid * sn.w;
          gl_Position = sn;
        }
        vPsxTerrainAffine = vec3(vMapUv * gl_Position.w, gl_Position.w);`,
      );

    shader.fragmentShader = shader.fragmentShader
      .replace(
        '#include <common>',
        `#include <common>
        uniform sampler2D uGrimeMap;
        uniform sampler2D uCliffMap;
        uniform float uAffineEnabled;
        uniform sampler2D uCloudShadowTex;
        uniform vec2 uCloudShadowOffset;
        uniform float uCloudShadowScale;
        uniform float uCloudCoverage;
        uniform float uCloudShadowsOn;
        uniform vec3 uCameraPos;
        uniform float uTreeLineM;
        uniform float uBaseElevation;
        uniform float uForestMidRadiusM;
        uniform float uDebugView;
        ${hasForest ? 'uniform sampler2D uForestDensityMap;\nuniform sampler2D uForestCanopyMap;\nuniform float uForestCanopyMeanLuma;\nuniform sampler2D uForestFloorMap;' : ''}
        ${hasWaterBed ? 'uniform sampler2D uWaterBedMap;' : ''}
        ${hasBeach ? 'uniform sampler2D uBeachMap;' : ''}
        ${
          hasDetail || hasForest
            ? `
        float gdHash(vec2 p) {
          vec3 p3 = fract(vec3(p.xyx) * 0.1031);
          p3 += dot(p3, p3.yzx + 33.33);
          return fract((p3.x + p3.y) * p3.z);
        }
        float gdNoise(vec2 p) {
          vec2 i = floor(p);
          vec2 f = fract(p);
          f = f * f * (3.0 - 2.0 * f);
          float a = gdHash(i);
          float b = gdHash(i + vec2(1.0, 0.0));
          float c = gdHash(i + vec2(0.0, 1.0));
          float d = gdHash(i + vec2(1.0, 1.0));
          return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
        }`
            : ''
        }
        ${
          hasDetail
            ? `
        uniform sampler2D uMeadowAtlas;
        uniform sampler2D uEarthAtlas;
        uniform sampler2D uForestDetailAtlas;
        uniform vec4 uMeadowMeanLuma;
        uniform vec4 uEarthMeanLuma;
        uniform vec4 uForestMeanLuma;
        vec3 gdSampleAtlas(sampler2D atlas, vec2 uv, vec2 tileCoord) {
          vec2 f = fract(uv);
          float inset = 0.5 / 256.0;
          vec2 sub = clamp(f * 0.5, vec2(inset), vec2(0.5 - inset));
          return texture2D(atlas, tileCoord * 0.5 + sub).rgb;
        }
        vec3 gdSampleAntiTile(sampler2D atlas, vec2 wXz, float scaleA, float scaleB, vec2 warp, vec2 tileCoord, float rotBlend) {
          mat2 rot53 = mat2(0.6018150, -0.7986355, 0.7986355, 0.6018150);
          vec3 a = gdSampleAtlas(atlas, wXz * scaleA + warp, tileCoord);
          vec3 b = gdSampleAtlas(atlas, (rot53 * wXz) * scaleB - warp * 0.73 + vec2(13.7, 7.9), tileCoord);
          return mix(a, b, rotBlend);
        }`
            : ''
        }
        ${useTileUvAttr ? 'varying vec2 vTileUv;' : ''}
        varying vec3 vTerrainWorldPos;
        varying vec3 vTerrainWorldNormal;
        varying vec3 vPsxTerrainAffine;`,
      )
      .replace(
        '#include <map_fragment>',
        `#ifdef USE_MAP
          vec2 satUv = vMapUv;
          if (uAffineEnabled > 0.5) {
            float invW = 1.0 / max(abs(vPsxTerrainAffine.z), 0.35);
            vec2 aff = vPsxTerrainAffine.xy * invW;
            satUv = mix(vMapUv, aff, 0.45);
          }
          vec4 sampledDiffuseColor = texture2D( map, satUv );
          ${hasForest ? `float fDen = texture2D(uForestDensityMap, ${tileUvExpr}).r;` : 'float fDen = 0.0;'}
          ${hasWaterBed ? `float wDepth = texture2D(uWaterBedMap, ${tileUvExpr}).r;` : 'float wDepth = 0.0;'}
          ${hasBeach ? `vec4 beachSample = texture2D(uBeachMap, ${beachUvExpr});\nfloat bAlpha = beachSample.a;` : 'float bAlpha = 0.0;'}
          float camDist = length(vTerrainWorldPos - uCameraPos);
          float slope = 1.0 - clamp(vTerrainWorldNormal.y, 0.0, 1.0);
          float altRatio = clamp(vTerrainWorldPos.y / max(uTreeLineM, 100.0), 0.0, 1.25);

          if (uDebugView > 3.5) {
            sampledDiffuseColor.rgb = vec3(fDen);
          } else if (uDebugView > 0.5 && uDebugView < 1.5) {
            // Mode 1: raw baked tile only
          } else {
          if (uDebugView < 2.5 || uDebugView > 3.5) {
          ${
            hasDetail
              ? `
          // Non-repeating macro brightness & subtle warm/cool variation (zero tiling lookup)
          vec2 wXz = vTerrainWorldPos.xz;
          float macroA = gdNoise(wXz * 0.0075 + vec2(3.1, 11.4));
          float macroB = gdNoise(wXz * 0.0029 + vec2(19.7, 5.2));
          float macroBright = 1.0 + (macroA - 0.5) * 0.12 + (macroB - 0.5) * 0.08;
          vec3 macroTint = mix(vec3(0.98, 1.00, 1.02), vec3(1.03, 1.01, 0.96), macroA);
          sampledDiffuseColor.rgb = max(sampledDiffuseColor.rgb * macroBright * macroTint, vec3(0.03));

          // Biome-aware anti-tiled ground detail modulated gently around satellite base
          float detailFade = 1.0 - smoothstep(100.0, 380.0, camDist);
          float landMask = (1.0 - smoothstep(0.02, 0.25, wDepth)) * (1.0 - smoothstep(0.18, 0.65, bAlpha));
          if (detailFade > 0.005 && landMask > 0.01) {
            vec2 warp = vec2(
              gdNoise(wXz * 0.037 + vec2(2.7, 8.3)) - 0.5,
              gdNoise(wXz * 0.037 + vec2(17.1, 4.9)) - 0.5
            ) * 0.55;
            float rotBlend = clamp(0.26 + 0.48 * gdNoise(wXz * 0.023 + vec2(9.2, 14.6)), 0.22, 0.78);

            // Low-frequency non-repeating patch masks with soft transitions
            float nTall = gdNoise(wXz * 0.022 + vec2(5.1, 12.7));
            float nDry = gdNoise(wXz * 0.017 + vec2(23.4, 7.8));
            float nDirt = gdNoise(wXz * 0.031 + vec2(41.2, 19.3));
            float nClover = gdNoise(wXz * 0.043 + vec2(11.9, 31.5));
            float nMoss = gdNoise(wXz * 0.029 + vec2(29.6, 43.1));
            float nAlt = gdNoise(wXz * 0.027 + vec2(61.3, 13.8));

            // Base weights from biome, forest density, slope, altitude & patches
            float wForest = smoothstep(0.10, 0.68, fDen);
            float wScree = smoothstep(0.10, 0.28, slope) * 0.85 + smoothstep(0.86, 1.15, altRatio) * 0.65;
            wScree = clamp(wScree, 0.0, 1.0) * (1.0 - wForest * 0.55);
            float openAmt = (1.0 - wForest) * (1.0 - wScree * 0.8);

            float wTall = openAmt * smoothstep(0.38, 0.78, nTall) * (1.0 - smoothstep(0.75, 1.05, altRatio)) * 0.65;
            float wDry = openAmt * smoothstep(0.46, 0.84, nDry + altRatio * 0.14) * 0.62;
            float wDirt = smoothstep(0.56, 0.88, nDirt + slope * 0.35) * (1.0 - wForest * 0.35) * 0.68;
            float wClover = openAmt * smoothstep(0.54, 0.86, nClover) * (1.0 - smoothstep(0.08, 0.18, slope)) * (1.0 - smoothstep(0.58, 0.86, altRatio)) * 0.60;
            float wMoss = (wForest * 0.42 + smoothstep(0.55, 0.82, altRatio) * 0.32) * smoothstep(0.46, 0.82, nMoss) * 0.65;
            float wShort = max(0.0, openAmt * 0.80 - (wTall * 0.40 + wDry * 0.35 + wDirt * 0.45 + wClover * 0.30));

            float coniferMixD = smoothstep(0.32, 0.62, altRatio);
            float wNeedles = wForest * coniferMixD;
            float wLeaves = wForest * (1.0 - coniferMixD);

            // Accumulate weighted detail color & linear mean luminance
            vec3 detSum = vec3(0.0);
            float meanSum = 0.0;
            float wTotal = 0.0;
            float sA = 0.21;
            float sB = 0.155;

            if (wShort > 0.03) {
              detSum += gdSampleAntiTile(uMeadowAtlas, wXz, sA, sB, warp, vec2(0.0, 0.0), rotBlend) * wShort;
              meanSum += uMeadowMeanLuma.x * wShort;
              wTotal += wShort;
            }
            if (wTall > 0.03) {
              detSum += gdSampleAntiTile(uMeadowAtlas, wXz, sA * 0.96, sB * 1.04, warp, vec2(1.0, 0.0), rotBlend) * wTall;
              meanSum += uMeadowMeanLuma.y * wTall;
              wTotal += wTall;
            }
            if (wDry > 0.03) {
              detSum += gdSampleAntiTile(uMeadowAtlas, wXz, sA, sB, warp, vec2(0.0, 1.0), rotBlend) * wDry;
              meanSum += uMeadowMeanLuma.z * wDry;
              wTotal += wDry;
            }
            if (wClover > 0.03) {
              detSum += gdSampleAntiTile(uMeadowAtlas, wXz, sA * 1.12, sB * 1.08, warp, vec2(1.0, 1.0), rotBlend) * wClover;
              meanSum += uMeadowMeanLuma.w * wClover;
              wTotal += wClover;
            }
            if (wDirt > 0.03) {
              vec2 dirtTile = nAlt > 0.5 ? vec2(1.0, 1.0) : vec2(0.0, 0.0);
              float dirtMean = nAlt > 0.5 ? uEarthMeanLuma.w : uEarthMeanLuma.x;
              detSum += gdSampleAntiTile(uEarthAtlas, wXz, sA * 1.06, sB * 0.98, warp, dirtTile, rotBlend) * wDirt;
              meanSum += dirtMean * wDirt;
              wTotal += wDirt;
            }
            if (wMoss > 0.03) {
              detSum += gdSampleAntiTile(uEarthAtlas, wXz, sA * 1.08, sB * 1.02, warp, vec2(1.0, 0.0), rotBlend) * wMoss;
              meanSum += uEarthMeanLuma.y * wMoss;
              wTotal += wMoss;
            }
            if (wScree > 0.03) {
              detSum += gdSampleAntiTile(uEarthAtlas, wXz, sA * 0.88, sB * 0.92, warp, vec2(0.0, 1.0), rotBlend) * wScree;
              meanSum += uEarthMeanLuma.z * wScree;
              wTotal += wScree;
            }
            if (wNeedles > 0.03) {
              vec2 nTile = nAlt > 0.52 ? vec2(0.0, 1.0) : vec2(0.0, 0.0);
              float nMean = nAlt > 0.52 ? uForestMeanLuma.z : uForestMeanLuma.x;
              detSum += gdSampleAntiTile(uForestDetailAtlas, wXz, sA * 1.06, sB * 1.0, warp, nTile, rotBlend) * wNeedles;
              meanSum += nMean * wNeedles;
              wTotal += wNeedles;
            }
            if (wLeaves > 0.03) {
              vec2 lTile = nAlt > 0.52 ? vec2(1.0, 1.0) : vec2(1.0, 0.0);
              float lMean = nAlt > 0.52 ? uForestMeanLuma.w : uForestMeanLuma.y;
              detSum += gdSampleAntiTile(uForestDetailAtlas, wXz, sA * 1.04, sB * 0.96, warp, lTile, rotBlend) * wLeaves;
              meanSum += lMean * wLeaves;
              wTotal += wLeaves;
            }

            if (wTotal > 0.001) {
              vec3 detRgb = detSum / wTotal;
              float detMean = max(meanSum / wTotal, 0.01);
              float detLuma = dot(detRgb, vec3(0.2126, 0.7152, 0.0722));
              float rel = clamp(detLuma / detMean, 0.80, 1.22);
              vec3 satBase = sampledDiffuseColor.rgb;
              float satLuma = dot(satBase, vec3(0.2126, 0.7152, 0.0722));
              // Preserve satellite base hue/brightness while nudging gently toward biome grain
              vec3 hueMatched = detRgb * (satLuma / max(detLuma, 0.004));
              float hueAmt = clamp(0.10 + wForest * 0.08 + wScree * 0.08 + wDry * 0.06 + wDirt * 0.06, 0.10, 0.22);
              vec3 detailed = mix(satBase, hueMatched, hueAmt) * rel;
              float patchWeight = clamp(wDry * 0.06 + wDirt * 0.08 + wForest * 0.06, 0.0, 0.10);
              detailed = mix(detailed, detRgb * clamp(satLuma / detMean, 0.84, 1.16), patchWeight);
              sampledDiffuseColor.rgb = max(mix(satBase, detailed, detailFade * landMask * 0.74), vec3(0.03));
            }
          }
          `
              : `
          vec3 grime = texture2D( uGrimeMap, vTerrainWorldPos.xz * 0.045 ).rgb;
          vec3 grimeMicro = texture2D( uGrimeMap, vTerrainWorldPos.xz * 0.22 ).rgb;
          vec3 detail = clamp(grime * grimeMicro * 1.95, vec3(0.55), vec3(1.28));
          sampledDiffuseColor.rgb = max(sampledDiffuseColor.rgb * mix(vec3(1.0), detail, 0.55), vec3(0.035));
          `
          }
          }

          ${
            hasForest
              ? `
          // Per-chunk R8 forest density blending (under-canopy litter near player + crown relief far away)
          if (fDen > 0.06) {
            float fSmooth = smoothstep(0.08, 0.72, fDen);
            float coniferMix = smoothstep(0.32, 0.62, altRatio);

            // Near/mid forest floor needle & leaf litter (skip legacy repeating map when groundDetail is active)
            ${
              hasDetail
                ? ''
                : `
            vec3 floorTex = texture2D(uForestFloorMap, vTerrainWorldPos.xz * 0.075).rgb;
            vec3 litterTint = mix(vec3(1.05, 0.96, 0.84), vec3(0.76, 0.84, 0.72), coniferMix);
            vec3 forestGround = floorTex * litterTint;
            float nearFloorBlend = fSmooth * 0.72 * (1.0 - smoothstep(uForestMidRadiusM * 0.65, uForestMidRadiusM * 1.05, camDist));
            sampledDiffuseColor.rgb = mix(sampledDiffuseColor.rgb, forestGround, nearFloorBlend);
            `
            }
            // Under-canopy ground darkening (acts as forest-wide soft occlusion)
            sampledDiffuseColor.rgb *= mix(1.0, 0.72, fSmooth * (1.0 - smoothstep(uForestMidRadiusM * 0.75, uForestMidRadiusM * 1.15, camDist)));

            // Far canopy crown relief: strict open-land gate, anti-tiled, mean-normalized, fades beyond ~1200 m
            float farCanopyStart = max(240.0, uForestMidRadiusM * 0.58);
            float farCanopyFadeIn = smoothstep(farCanopyStart, uForestMidRadiusM * 1.08, camDist);
            float farCanopyFadeOut = 1.0 - smoothstep(1050.0, 1450.0, camDist);
            float canopyMask = smoothstep(0.35, 0.85, fDen);
            float farBlend = farCanopyFadeIn * farCanopyFadeOut * canopyMask;
            if (farBlend > 0.01 && (uDebugView < 1.5 || uDebugView > 2.5)) {
              vec2 fcXz = vTerrainWorldPos.xz;
              vec2 fcWarp = vec2(
                gdNoise(fcXz * 0.0085 + vec2(4.3, 19.1)) - 0.5,
                gdNoise(fcXz * 0.0085 + vec2(13.7, 6.2)) - 0.5
              ) * 0.42;
              mat2 fcRot37 = mat2(0.7986355, -0.6018150, 0.6018150, 0.7986355);
              vec3 canopyA = texture2D(uForestCanopyMap, fcXz * 0.0173 + fcWarp).rgb;
              vec3 canopyB = texture2D(uForestCanopyMap, (fcRot37 * fcXz) * 0.0091 - fcWarp * 0.63 + vec2(0.37, 0.61)).rgb;
              float fcScaleMix = clamp(0.32 + 0.36 * gdNoise(fcXz * 0.0053 + vec2(27.4, 8.9)), 0.25, 0.72);
              vec3 canopy = mix(canopyA, canopyB, fcScaleMix);

              // Non-repeating macro breakup so no repeat reads from 50 m to 1500 m altitude
              float fcMacroA = gdNoise(fcXz * 0.0041 + vec2(9.7, 31.2));
              float fcMacroB = gdNoise(fcXz * 0.0019 + vec2(41.5, 11.8));
              float fcMacro = 0.90 + (fcMacroA * 0.6 + fcMacroB * 0.4) * 0.20;

              // Modulate satellite luminance around ~1.0 mean rather than replacing landscape color
              float canopyLuma = dot(canopy, vec3(0.2126, 0.7152, 0.0722));
              float canopyRel = clamp((canopyLuma / max(uForestCanopyMeanLuma, 0.01)) * fcMacro, 0.78, 1.25);
              vec3 speciesTint = mix(vec3(1.04, 1.05, 0.94), vec3(0.92, 1.01, 0.96), coniferMix);
              float slopeRelief = clamp(0.92 + vTerrainWorldNormal.x * 0.08 - vTerrainWorldNormal.z * 0.11, 0.84, 1.10);
              vec3 canopyMod = sampledDiffuseColor.rgb * canopyRel * mix(vec3(1.0), speciesTint, 0.35) * slopeRelief;
              sampledDiffuseColor.rgb = max(mix(sampledDiffuseColor.rgb, canopyMod, farBlend * 0.40), vec3(0.03));
            }
          }
          `
              : ''
          }

          ${
            hasWaterBed
              ? `
          // Darken/tint carved river & lake beds and soften baked satellite water pixels under 3D water
          if (wDepth > 0.02) {
            float bedMix = smoothstep(0.02, 0.55, wDepth);
            vec3 wetMud = vec3(0.18, 0.17, 0.13);
            vec3 deepBed = vec3(0.07, 0.10, 0.11);
            vec3 bedCol = mix(wetMud, deepBed, clamp(wDepth * 1.2, 0.0, 1.0));
            // Suppress baked bright blue/cyan satellite water hues right inside carved basin
            float bakedBlue = clamp((sampledDiffuseColor.b - max(sampledDiffuseColor.r, sampledDiffuseColor.g) * 0.85) * 3.0, 0.0, 1.0);
            float tintAmt = clamp(bedMix * 0.78 + bakedBlue * bedMix * 0.25, 0.0, 0.88);
            sampledDiffuseColor.rgb = mix(sampledDiffuseColor.rgb, bedCol, tintAmt);
          }
          `
              : ''
          }

          ${
            hasBeach
              ? `
          // Environment-aware beach/shoreline RGBA overlay with reused grime micro-grain
          if (bAlpha > 0.01) {
            vec3 bGrainA = texture2D(uGrimeMap, vTerrainWorldPos.xz * 0.35).rgb;
            vec3 bGrainB = texture2D(uGrimeMap, vTerrainWorldPos.xz * 0.11 + vec2(0.41, 0.73)).rgb;
            vec3 bDetail = clamp(bGrainA * bGrainB * 2.1, vec3(0.76), vec3(1.22));
            vec3 beachCol = beachSample.rgb * mix(vec3(1.0), bDetail, 0.60);
            ${hasWaterBed ? 'float deepSuppress = 1.0 - smoothstep(0.68, 0.98, wDepth);' : 'float deepSuppress = 1.0;'}
            float beachMix = smoothstep(0.02, 0.52, bAlpha) * (0.62 + 0.38 * deepSuppress);
            sampledDiffuseColor.rgb = mix(sampledDiffuseColor.rgb, beachCol, beachMix);
          }
          `
              : ''
          }

          // Side-projected cracked cliff rock on steep faces (prevents stretched satellite UVs)
          float cliffMask = smoothstep(0.16, 0.36, slope);
          if (cliffMask > 0.01) {
            vec3 nAbs = abs(vTerrainWorldNormal);
            vec2 cliffUv = (nAbs.x > nAbs.z)
              ? vTerrainWorldPos.zy * 0.032
              : vTerrainWorldPos.xy * 0.032;
            vec3 cliffCol = texture2D(uCliffMap, cliffUv).rgb;
            cliffCol *= mix(vec3(1.0), sampledDiffuseColor.rgb * 1.55 + vec3(0.18), 0.25);
            sampledDiffuseColor.rgb = mix(sampledDiffuseColor.rgb, cliffCol, cliffMask);
          }

          // Subtle moving ground cloud shadow multiply matching the sky cloud plane
          if (uCloudShadowsOn > 0.5) {
            vec2 cUv = vTerrainWorldPos.xz * uCloudShadowScale + uCloudShadowOffset;
            float cDen = texture2D(uCloudShadowTex, cUv).r;
            float cThresh = mix(0.76, 0.24, clamp(uCloudCoverage, 0.0, 1.0));
            float cMask = smoothstep(cThresh, cThresh + 0.22, cDen);
            sampledDiffuseColor.rgb *= mix(1.0, 0.80, cMask);
          }
          }

          diffuseColor *= sampledDiffuseColor;
        #endif`,
      );
  };

  return mat;
}
