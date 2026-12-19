#!/usr/bin/env node
// Run with node tools/check-core-exports.js. Check the two TypeScript entry points
// without executing engine code or requiring a TypeScript installation.
'use strict';
const fs = require('node:fs');
const path = require('node:path');
const src = path.resolve(__dirname, '../src');
const cache = new Map();
const errors = [];

// A type cannot satisfy a runtime import (e.g. the Vec3 constructor), or vice versa.
const VALUE = 1, TYPE = 2, BOTH = VALUE | TYPE;
function add(map, name, kind) {
  map.set(name, (map.get(name) || 0) | kind);
}

function resolve(file, specifier) {
  const base = path.resolve(path.dirname(file), specifier);
  if (!specifier.startsWith('.') || !base.startsWith(src + path.sep)) {
    throw new Error(`Expected a relative re-export inside src: ${specifier}`);
  }
  for (const candidate of [base + '.ts', path.join(base, 'index.ts'), base]) {
    if (fs.statSync(candidate, { throwIfNoEntry: false })?.isFile()) return candidate;
  }
  throw new Error(`Cannot resolve ${specifier} from ${file}`);
}

// Mask comments and strings (including shader text), keeping module specifiers.
// Match statements across newlines and multiple export statements on one line.
function source(file) {
  return fs.readFileSync(file, 'utf8').replace(
    /\/\/[^\n]*|\/\*[\s\S]*?\*\/|\bfrom\s*['"][^'"\n]+['"]|"(?:\\[\s\S]|[^"\\])*"|'(?:\\[\s\S]|[^'\\])*'|`(?:\\[\s\S]|[^`\\])*`/g,
    token => token.startsWith('from') ? token : ' ');
}

function exportsOf(file) {
  if (cache.has(file)) return cache.get(file);
  const code = source(file);
  const names = new Map();
  cache.set(file, names);
  const locals = new Map();
  const declaration = /\b(export\s+)?(?:declare\s+)?(?:async\s+|abstract\s+|const\s+(?=enum\b))?(function|const|let|var|class|type|interface|enum)\s+([\w$]+)/g;
  for (const [, exported, keyword, name] of code.matchAll(declaration)) {
    const kind = /^(type|interface)$/.test(keyword) ? TYPE : /^(class|enum)$/.test(keyword) ? BOTH : VALUE;
    add(locals, name, kind);
    if (exported) add(names, name, kind);
  }

  const list = /\b(export|import)\s*(type\s*)?(\*|\{[^}]*\})(?:\s*from\s*['"]([^'"]+)['"])?/g;
  for (const [, action, typeOnly, clause, from] of code.matchAll(list)) {
    const importing = action === 'import';
    if (importing && !from?.startsWith('.')) continue; // Perry built-ins
    const bindings = from ? exportsOf(resolve(file, from)) : locals;
    const mask = typeOnly ? TYPE : BOTH;
    if (clause === '*') {
      for (const [name, kind] of bindings) {
        if (name !== 'default' && (kind & mask)) add(names, name, kind & mask);
      }
      continue;
    }
    for (const part of clause.slice(1, -1).split(',')) {
      if (!part.trim()) continue;
      const match = /^(type\s+)?([\w$]+)(?:\s+as\s+([\w$]+))?$/.exec(part.trim());
      if (!match) throw new Error(`Unsupported specifier in ${file}: ${part}`);
      const [, inlineType, name, alias] = match;
      const kind = bindings.get(name) & (inlineType ? TYPE : mask);
      if (kind) add(importing ? locals : names, alias || name, kind);
      else if (!importing) errors.push(`${path.relative(src, file)}: unresolved ${name} from ${from || 'local declarations'}`);
    }
  }
  return names;
}

const root = exportsOf(path.join(src, 'index.ts'));
const core = exportsOf(path.join(src, 'core/index.ts'));
const exceptions = new Set();
for (const line of fs.readFileSync(path.join(__dirname, 'core-exports-root-only.txt'), 'utf8').split(/\r?\n/)) {
  if (!line.trim() || line.trim().startsWith('#')) continue;
  const match = /^([\w$]+)\s+#\s*\S/.exec(line);
  if (!match) throw new Error(`Expected "name # reason": ${line}`);
  const name = match[1];
  if (exceptions.has(name) || !root.has(name) || core.has(name)) errors.push(`Duplicate or stale exception: ${name}`);
  exceptions.add(name);
}

for (const [kind, label] of [[VALUE, 'values'], [TYPE, 'types']]) {
  const missing = [...root.keys()].filter(name =>
    !exceptions.has(name) && (root.get(name) & kind) && !(core.get(name) & kind));
  if (missing.length) errors.push(`Missing /core ${label} (${missing.length}): ${missing.join(', ')}`);
}
if (errors.length) {
  console.error(errors.join('\n'));
  process.exitCode = 1;
} else {
  console.log(`Core exports OK: ${root.size} root names, ${exceptions.size} intentional root-only exceptions.`);
}
