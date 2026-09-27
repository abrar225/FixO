#!/usr/bin/env node
/**
 * Extracts the authoritative God's Eye View command contract from GEV's own
 * source into a tracked JSON file, so FixO's voice layer validates actions and
 * arguments against the real schema instead of a hand-typed list.
 *
 *   node scripts/extract_gev_contract.mjs            # regenerate
 *   node scripts/extract_gev_contract.mjs --check    # drift gate (CI)
 *
 * Why not import the modules? vite.config.js is a 7,800-line build config and
 * gevActions.js touches Cesium/DOM at load time. Both are unusable under plain
 * node. The constants we need are top-level literals, so we read them as text,
 * evaluate the literal in an isolated Function scope, and write JSON. Nothing
 * from GEV's runtime executes.
 */
import { readFileSync, writeFileSync, mkdirSync, existsSync } from 'node:fs';
import { join, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';

const REPO = join(dirname(fileURLToPath(import.meta.url)), '..');
const GEV = join(REPO, 'spike', 'gods-eye-view');
const OUT = join(REPO, 'config', 'gev_contract.json');

const SOURCES = {
  tools: join(GEV, 'vite.config.js'),
  actions: join(GEV, 'src', 'voice', 'gevActions.js'),
};

/**
 * Return the source text of `const <name> = <literal>`, bracket-balanced so
 * nested arrays/objects and quoted brackets never truncate the slice. Handles
 * prefixed constructors (`new Map([ ... ])`, `new Set([ ... ])`).
 */
function literalOf(src, name) {
  const marker = `const ${name} = `;
  const start = src.indexOf(marker);
  if (start === -1) throw new Error(`could not locate "${marker}"`);

  const closes = { '(': ')', '[': ']', '{': '}' };
  let i = start + marker.length;

  // Advance to the first opening delimiter; anything before it (`new Map`,
  // `Object.freeze`) is part of the literal.
  while (i < src.length && !'([{'.includes(src[i])) {
    if (src[i] === ';' || src[i] === '\n') {
      throw new Error(`${name}: value is not a bracketed literal`);
    }
    i += 1;
  }
  const literalStart = start + marker.length;

  const stack = [];
  let quote = null;
  for (; i < src.length; i += 1) {
    const ch = src[i];
    if (quote) {
      if (ch === '\\') i += 1;
      else if (ch === quote) quote = null;
      continue;
    }
    if (ch === '"' || ch === "'" || ch === '`') { quote = ch; continue; }
    if (ch === '\n' && stack.length === 0 && i > literalStart) break;
    if ('([{'.includes(ch)) stack.push(ch);
    else if (')]}'.includes(ch)) {
      const open = stack.pop();
      if (!open || closes[open] !== ch) throw new Error(`${name}: unbalanced literal`);
      if (stack.length === 0) return src.slice(literalStart, i + 1);
    }
  }
  throw new Error(`${name}: unbalanced literal (ran off the file)`);
}

const cache = new Map();
const srcOf = (key) => {
  if (!cache.has(key)) cache.set(key, readFileSync(SOURCES[key], 'utf8'));
  return cache.get(key);
};

/** Evaluate a literal; `optional` skips it with a warning instead of failing. */
function grab(key, name, { optional = false } = {}) {
  try {
    return Function(`"use strict"; return (${literalOf(srcOf(key), name)});`)();
  } catch (err) {
    if (optional) {
      console.warn(`  ! skipped ${name}: ${err.message}`);
      return null;
    }
    throw new Error(`${name}: ${err.message}`);
  }
}

const asEntries = (v) => (v instanceof Map ? Object.fromEntries(v) : v);
const asList = (v) => (v instanceof Set ? [...v] : Array.isArray(v) ? v : [...v]);

// God's Eye View is a nested clone reproduced by scripts/gev-bootstrap.sh, so a
// fresh checkout legitimately has no upstream source to read. The committed
// contract is still authoritative — verify it stands up on its own and say so,
// rather than throwing a stack trace at the first person to clone the repo.
const sourcesPresent = Object.values(SOURCES).every(existsSync);
if (!sourcesPresent) {
  const check = process.argv.includes('--check');
  if (!check) {
    console.error("God's Eye View is not checked out yet.");
    console.error('Run ./scripts/gev-bootstrap.sh, then re-run this.');
    process.exit(1);
  }
  let committed;
  try {
    committed = JSON.parse(readFileSync(OUT, 'utf8'));
  } catch {
    console.error('config/gev_contract.json is missing and GEV is not checked out.');
    console.error('Run ./scripts/gev-bootstrap.sh (it will clone, patch and regenerate).');
    process.exit(1);
  }
  const count = committed.actions?.length ?? 0;
  if (!count || committed._meta?.action_count !== count) {
    console.error('config/gev_contract.json is internally inconsistent (action_count mismatch).');
    process.exit(1);
  }
  console.log(
    `GEV contract: ${count} actions, self-consistent. Skipped source comparison ` +
    `(upstream not checked out — run ./scripts/gev-bootstrap.sh to enable the drift gate).`
  );
  process.exit(0);
}

console.log('Reading GEV command contract from source...');
const tools = grab('tools', 'GEV_REALTIME_TOOLS');

const actions = tools.map((tool) => {
  const spec = tool.parameters ?? {};
  const props = spec.properties ?? {};
  const required = spec.required ?? [];
  return {
    name: tool.name,
    description: tool.description ?? '',
    // GEV declares additionalProperties:false on every action. An unexpected
    // argument is a contract violation, so FixO rejects it before sending
    // rather than letting GEV throw.
    strict: spec.additionalProperties === false,
    required,
    args: Object.fromEntries(
      Object.entries(props).map(([key, s]) => [
        key,
        {
          type: s.type ?? null,
          enum: s.enum ?? null,
          minimum: s.minimum ?? null,
          maximum: s.maximum ?? null,
          required: required.includes(key),
          description: s.description ?? '',
        },
      ]),
    ),
  };
});

// The curated-city list is authoritative in the fly_to_location schema, not in
// a constant — read it back out rather than duplicating it.
const locationEnum =
  actions.find((a) => a.name === 'fly_to_location')?.args?.locationId?.enum ?? [];

const vocab = {
  layer_aliases: asEntries(grab('actions', 'LAYER_ALIASES')),
  context_modes: asEntries(grab('actions', 'CONTEXT_MODE_ALIASES', { optional: true })) ?? {},
  map_stacks: asEntries(grab('actions', 'STACK_ALIASES', { optional: true })) ?? {},
  panels: asEntries(grab('actions', 'PANEL_ALIASES')),
  visual_styles: asList(grab('actions', 'ALLOWED_STYLES')),
  trackable_families: asList(grab('actions', 'TRACKABLE_FAMILIES')),
  frame_targets: asEntries(grab('actions', 'FRAME_TARGETS')),
  cockpit_target_layers: asList(grab('actions', 'COCKPIT_TARGET_LAYERS', { optional: true })) ?? [],
  location_ids: locationEnum,
};

const contract = {
  _meta: {
    source: 'spike/gods-eye-view :: vite.config.js#GEV_REALTIME_TOOLS',
    gev_pinned_sha: readFileSync(join(REPO, 'patches', 'gev-pin.txt'), 'utf8').trim(),
    action_count: actions.length,
    generated_by: 'scripts/extract_gev_contract.mjs',
    do_not_hand_edit: true,
  },
  actions,
  vocab,
};

const serialized = `${JSON.stringify(contract, null, 2)}\n`;

if (process.argv.includes('--check')) {
  let committed = '';
  try {
    committed = readFileSync(OUT, 'utf8');
  } catch {
    console.error('config/gev_contract.json is missing.');
    console.error('Run: node scripts/extract_gev_contract.mjs');
    process.exit(1);
  }
  if (committed !== serialized) {
    console.error('GEV CONTRACT DRIFT: config/gev_contract.json no longer matches GEV source.');
    console.error('Regenerate: node scripts/extract_gev_contract.mjs');
    process.exit(1);
  }
  console.log(`GEV contract ok: ${actions.length} actions @ ${contract._meta.gev_pinned_sha.slice(0, 8)}`);
  process.exit(0);
}

mkdirSync(dirname(OUT), { recursive: true });
writeFileSync(OUT, serialized);
console.log(`Wrote ${OUT}`);
console.log(`  ${actions.length} actions, ${Object.keys(vocab).length} vocab tables`);
