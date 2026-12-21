import { describe, expect, it } from 'vitest';
import {
  SPECIES_BIRCH,
  SPECIES_BROADLEAF,
  SPECIES_CONIFER,
  SPECIES_DWARF_PINE,
} from '../world/forestField';
import {
  TREE_VARIANTS,
  VARIANT_PROPORTIONS,
  pickTreeVariant,
  type TreeVariant,
} from '../worldCells/cellVegetation';

function sampleSet(
  species: typeof SPECIES_CONIFER | typeof SPECIES_BROADLEAF | typeof SPECIES_BIRCH | typeof SPECIES_DWARF_PINE,
  biome: 'arid' | 'semi_arid' | 'temperate' | 'boreal' | 'snow',
  absLat: number,
  nearWater: boolean,
  count = 400,
): Set<TreeVariant> {
  const seen = new Set<TreeVariant>();
  for (let i = 0; i < count; i++) {
    seen.add(pickTreeVariant(species, biome, absLat, nearWater, i * 29 - 2000, (i * 53) % 1900 - 950));
  }
  return seen;
}

describe('biome tree variants', () => {
  it('defines proportions for every variant and preserves deterministic selection', () => {
    for (const v of TREE_VARIANTS) {
      const p = VARIANT_PROPORTIONS[v];
      expect(p.widthMult).toBeGreaterThan(0);
      expect(p.heightMult).toBeGreaterThan(0);
    }

    const a = pickTreeVariant(SPECIES_BROADLEAF, 'temperate', 46.6, false, 123.4, -567.8);
    const b = pickTreeVariant(SPECIES_BROADLEAF, 'temperate', 46.6, false, 123.4, -567.8);
    expect(a).toBe(b);
  });

  it('spawns rich temperate variety (spruce, pine, oak, poplar, birch, willow)', () => {
    const conifers = sampleSet(SPECIES_CONIFER, 'temperate', 46.6, false);
    expect(conifers.has('conifer')).toBe(true);
    expect(conifers.has('spruceTall')).toBe(true);
    expect(conifers.has('pine')).toBe(true);

    const broads = sampleSet(SPECIES_BROADLEAF, 'temperate', 46.6, false);
    expect(broads.has('broad')).toBe(true);
    expect(broads.has('giantOak')).toBe(true);
    expect(broads.has('poplar')).toBe(true);
    expect(broads.has('birch')).toBe(true);

    const bank = sampleSet(SPECIES_BROADLEAF, 'temperate', 46.6, true);
    expect(bank.has('willow')).toBe(true);
    expect(bank.has('poplar')).toBe(true);
  });

  it('spawns arid/semi-arid palms & acacias and tropical palms near equator', () => {
    const arid = sampleSet(SPECIES_BROADLEAF, 'arid', 24, false);
    expect(arid.has('palm')).toBe(true);
    expect(arid.has('acacia')).toBe(true);

    const oasis = sampleSet(SPECIES_BROADLEAF, 'arid', 24, true);
    expect(oasis.has('palm')).toBe(true);
    expect(oasis.has('willow')).toBe(true);

    const tropic = sampleSet(SPECIES_BROADLEAF, 'temperate', 12, false);
    expect(tropic.has('palm')).toBe(true);
    expect(tropic.has('giantOak')).toBe(true);
  });

  it('favors spruces, pine, birch, and dwarf pine in boreal/snow biomes', () => {
    const boreal = sampleSet(SPECIES_CONIFER, 'boreal', 61, false);
    expect(boreal.has('spruceTall')).toBe(true);
    expect(boreal.has('conifer')).toBe(true);
    expect(boreal.has('pine')).toBe(true);

    const snow = sampleSet(SPECIES_CONIFER, 'snow', 68, false);
    expect(snow.has('snowSpruce')).toBe(true);
    expect(snow.has('snowPine')).toBe(true);
    expect(snow.has('spruceTall')).toBe(true);

    const snowBroad = sampleSet(SPECIES_BROADLEAF, 'snow', 68, false);
    expect(snowBroad.has('snowBirch')).toBe(true);

    expect(pickTreeVariant(SPECIES_DWARF_PINE, 'temperate', 46.6, false, 10, 20)).toBe('dwarf');
  });
});
