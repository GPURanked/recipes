#!/usr/bin/env node
/**
 * GPURanked Strict Recipe Schema & Security Validator (v1.0)
 *
 * Enforces:
 *  - Valid YAML & required fields
 *  - Zero `--trust-remote-code`
 *  - Zero pickle weight files (.bin, .pt, .pth, .ckpt, .pkl)
 *  - Zero LD_PRELOAD / pipe-to-shell RCE patterns
 *  - Valid qualityTier / verificationLevel / mode enums
 *  - Numeric metric sanity & unique slugs
 *  - Every local receipt path exists under public/
 */
import fs from 'node:fs';
import path from 'node:path';
import * as yaml from 'js-yaml';

const ROOT = process.cwd();
const RECIPES_DIR = path.join(ROOT, 'recipes');
const PUBLIC_DIR = path.join(ROOT, 'public');

const BANNED_PICKLE_RE = /\.(bin|pt|pth|ckpt|pkl)(\b|$)/i;
const BANNED_CMD_PATTERNS = [
  { re: /--trust-remote-code/i, msg: 'BANNED: --trust-remote-code is forbidden in v1 declarative recipes' },
  { re: /\bLD_PRELOAD\s*=/i, msg: 'BANNED: LD_PRELOAD env injection is forbidden' },
  { re: /\bLD_LIBRARY_PATH\s*=/i, msg: 'BANNED: LD_LIBRARY_PATH override is forbidden' },
  { re: /(curl|wget)\s+[^|\n]+\|\s*(sh|bash|zsh|python)/i, msg: 'BANNED: remote pipe-to-shell pattern detected' },
  { re: /\beval\s+/i, msg: 'BANNED: shell eval detected in launchCommand' },
];

const VALID_TIERS = new Set(['L0_BIT_EXACT', 'L1_PROD', 'L2_CAVEAT']);
const VALID_MODES = new Set(['bare_metal', 'confidential_compute']);
const VALID_VERIFY = new Set(['lab_verified', 'community_receipt']);

function walkYaml(dir) {
  const out = [];
  if (!fs.existsSync(dir)) return out;
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) out.push(...walkYaml(full));
    else if (entry.isFile() && /\.(ya?ml)$/i.test(entry.name)) out.push(full);
  }
  return out.sort();
}

export function validateRecipeFile(filePath, { checkLocalReceipts = true } = {}) {
  const errors = [];
  let doc;
  try {
    const raw = fs.readFileSync(filePath, 'utf-8');
    doc = yaml.load(raw);
  } catch (err) {
    return { ok: false, errors: [`YAML parse error: ${err.message}`], doc: null };
  }

  if (!doc || typeof doc !== 'object') {
    return { ok: false, errors: ['YAML root must be a mapping/object'], doc: null };
  }

  const reqStrings = [
    'id',
    'slug',
    'title',
    'shortName',
    'verifiedDate',
    'gpuClass',
    'modelFamily',
    'modelRepo',
    'modelFile',
    'quant',
    'engine',
    'author',
    'qualityLabel',
    'qualitySummary',
    'launchCommand',
  ];
  for (const field of reqStrings) {
    if (typeof doc[field] !== 'string' || !doc[field].trim()) {
      errors.push(`Missing or empty required string field: ${field}`);
    }
  }

  if (!VALID_TIERS.has(doc.qualityTier)) {
    errors.push(`Invalid qualityTier "${doc.qualityTier}" (allowed: ${[...VALID_TIERS].join(', ')})`);
  }
  if (!VALID_MODES.has(doc.mode)) {
    errors.push(`Invalid mode "${doc.mode}" (allowed: ${[...VALID_MODES].join(', ')})`);
  }
  const vLevel = doc.verificationLevel || 'lab_verified';
  if (!VALID_VERIFY.has(vLevel)) {
    errors.push(`Invalid verificationLevel "${vLevel}" (allowed: ${[...VALID_VERIFY].join(', ')})`);
  }

  // Security Checks: Pickle weight ban
  if (typeof doc.modelFile === 'string' && BANNED_PICKLE_RE.test(doc.modelFile)) {
    errors.push(`BANNED weight format in modelFile "${doc.modelFile}" — binary-safe weights only (.safetensors, .gguf, .basalt, .mlx)`);
  }
  if (typeof doc.launchCommand === 'string' && BANNED_PICKLE_RE.test(doc.launchCommand)) {
    errors.push('BANNED pickle weight reference detected inside launchCommand');
  }

  // Security Checks: Dangerous command / flag / env injection
  const scanBlob = [
    doc.launchCommand || '',
    JSON.stringify(doc.keyFlags || {}),
    doc.engineVersion || '',
  ].join('\n');

  for (const { re, msg } of BANNED_CMD_PATTERNS) {
    if (re.test(scanBlob)) {
      errors.push(msg);
    }
  }

  // Metric sanity checks
  const m = doc.metrics;
  if (!m || typeof m !== 'object') {
    errors.push('Missing required metrics object');
  } else {
    for (const numField of ['c1DecodeTokS', 'c8AggDecodeTokS', 'prefill8kTokS', 'peakVramMib', 'meanPowerW', 'tokSPerWattC8']) {
      if (typeof m[numField] !== 'number' || !Number.isFinite(m[numField]) || m[numField] <= 0) {
        errors.push(`metrics.${numField} must be a positive finite number (got ${m[numField]})`);
      }
    }
  }

  // Receipts presence & local existence check
  if (!Array.isArray(doc.receipts) || doc.receipts.length === 0) {
    errors.push('At least one raw telemetry receipt must be attached under receipts[]');
  } else if (checkLocalReceipts) {
    for (const r of doc.receipts) {
      if (typeof r?.href === 'string' && r.href.startsWith('/')) {
        const localPath = path.join(PUBLIC_DIR, r.href.replace(/^\//, ''));
        if (!fs.existsSync(localPath)) {
          errors.push(`Missing staged receipt file on disk: public${r.href}`);
        }
      }
    }
  }

  return { ok: errors.length === 0, errors, doc };
}

// CLI execution
const isMain = process.argv[1] && path.resolve(process.argv[1]) === path.resolve(new URL(import.meta.url).pathname);
if (isMain) {
  const args = process.argv.slice(2);
  const asMarkdown = args.includes('--markdown');
  const fileArgs = args.filter((a) => !a.startsWith('--'));
  const files = fileArgs.length > 0 ? fileArgs.map((f) => path.resolve(f)) : walkYaml(RECIPES_DIR);

  if (files.length === 0) {
    console.error('No recipe YAML files found.');
    process.exit(1);
  }

  const seenSlugs = new Set();
  let failed = 0;
  const rows = [];

  for (const file of files) {
    const rel = path.relative(ROOT, file);
    const res = validateRecipeFile(file);
    if (res.doc?.slug) {
      if (seenSlugs.has(res.doc.slug)) {
        res.ok = false;
        res.errors.push(`Duplicate slug "${res.doc.slug}"`);
      }
      seenSlugs.add(res.doc.slug);
    }
    if (!res.ok) {
      failed++;
      rows.push({ rel, ok: false, doc: res.doc, errors: res.errors });
    } else {
      rows.push({ rel, ok: true, doc: res.doc, errors: [] });
    }
  }

  if (asMarkdown) {
    console.log('### GPURanked Static Security & Schema Gate\n');
    console.log('| File | GPU | Model | Quality Tier | Verdict |');
    console.log('|---|---|---|---|---|');
    for (const r of rows) {
      const verdict = r.ok ? '✅ PASS' : `❌ FAIL (${r.errors.join('; ')})`;
      console.log(`| \`${r.rel}\` | ${r.doc?.gpuClass || '—'} | ${r.doc?.modelFamily || '—'} | ${r.doc?.qualityTier || '—'} | ${verdict} |`);
    }
    if (failed === 0) {
      console.log('\n✅ **All declarative security & schema checks passed.** Maintainer can add label `ok-to-bench` to verify on owned hardware.');
    }
  } else {
    for (const r of rows) {
      if (r.ok) {
        console.log(`PASS  ${r.rel} (${r.doc.gpuClass} · ${r.doc.modelFamily} · ${r.doc.metrics.c8AggDecodeTokS} tok/s c=8)`);
      } else {
        console.error(`FAIL  ${r.rel}`);
        for (const err of r.errors) console.error(`      - ${err}`);
      }
    }
    console.log(`\nValidated ${rows.length} recipe(s): ${rows.length - failed} passed, ${failed} failed.`);
  }

  process.exit(failed > 0 ? 1 : 0);
}
