import fs from 'node:fs';
import { solveStateStringCFOP, solveStateStringKociemba } from '../src/lib/cubeSolver.js';

console.log = (...args) => console.error(...args);

const readStdin = async () => {
  let data = '';
  for await (const chunk of process.stdin) {
    data += chunk;
  }
  return data;
};

const normalizeFormula = (formula) => (formula || '').trim().replace(/\s+/g, ' ');

const solve = (payload) => {
  const stateString = String(payload.stateString || '').trim();
  const currentPhase = payload.currentPhase || 'unknown';
  const candidates = [];

  if (stateString.length !== 54) {
    return {
      ok: false,
      formula: '',
      source: 'invalid-state',
      candidates,
      diagnostics: {
        currentPhase,
        stateStringLength: stateString.length,
        error: `stateString must be 54 facelets, got ${stateString.length}`
      }
    };
  }

  const cfopFormula = normalizeFormula(solveStateStringCFOP(stateString));
  if (cfopFormula) {
    candidates.push({
      source: 'backend-cfop',
      formula: cfopFormula,
      solver: 'rubiks-cube-solver'
    });
  }

  const kociembaFormula = normalizeFormula(solveStateStringKociemba(stateString));
  if (kociembaFormula) {
    candidates.push({
      source: 'backend-kociemba',
      formula: kociembaFormula,
      solver: 'cubejs-two-phase'
    });
  }

  const preferred = candidates.find(candidate => candidate.source === 'backend-cfop') || null;

  return {
    ok: Boolean(preferred),
    formula: preferred?.formula || '',
    source: preferred?.source || 'no-cfop-candidate',
    candidates,
    phaseSegments: preferred
      ? [{ phase: currentPhase === 'Solved' ? 'P' : currentPhase, start: 0, end: null, formula: preferred.formula }]
      : [],
    diagnostics: {
      currentPhase,
      stateStringLength: stateString.length,
      solver: preferred ? preferred.solver : null,
      fallbackAvailable: candidates.some(candidate => candidate.source === 'backend-kociemba')
    }
  };
};

try {
  const input = process.argv[2]
    ? fs.readFileSync(process.argv[2], 'utf8')
    : await readStdin();
  const payload = input.trim() ? JSON.parse(input) : {};
  process.stdout.write(JSON.stringify(solve(payload)));
} catch (error) {
  process.stdout.write(JSON.stringify({
    ok: false,
    formula: '',
    source: 'adapter-error',
    candidates: [],
    diagnostics: {
      error: error instanceof Error ? error.message : String(error)
    }
  }));
  process.exitCode = 1;
}
