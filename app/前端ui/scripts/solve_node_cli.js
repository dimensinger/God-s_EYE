import fs from 'node:fs';
import { solveStateStringCFOP, solveStateStringKociemba } from '../src/lib/cubeSolver.js';
import {
  CUBE_NET_SOLVED,
  applyFormulaToCubeNetFacelet54,
} from '../src/lib/cubeNetState.js';

console.log = (...args) => console.error(...args);

const readStdin = async () => {
  let data = '';
  for await (const chunk of process.stdin) {
    data += chunk;
  }
  return data;
};

const normalizeFormula = (formula) => (formula || '').trim().replace(/\s+/g, ' ');

const verifyCandidate = (cubeNetFacelet54, formula) => {
  if (!cubeNetFacelet54) return { backendVerified: null };
  const result = applyFormulaToCubeNetFacelet54(cubeNetFacelet54, formula);
  return {
    backendVerified: result.ok && result.state === CUBE_NET_SOLVED,
    stateAfterSolution: result.state,
    unsupportedMove: result.unsupportedMove || null,
  };
};

const solve = (payload) => {
  const stateString = String(payload.stateString || '').trim();
  const cubeNetFacelet54 = String(payload.cubeNetFacelet54 || '').trim();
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

  if (!cubeNetFacelet54) {
    const cfopFormula = normalizeFormula(solveStateStringCFOP(stateString));
    if (cfopFormula) {
      candidates.push({
        source: 'backend-cfop',
        formula: cfopFormula,
        solver: 'rubiks-cube-solver',
        ...verifyCandidate(cubeNetFacelet54, cfopFormula)
      });
    }
  }

  const kociembaFormula = normalizeFormula(solveStateStringKociemba(stateString));
  if (kociembaFormula) {
    candidates.push({
      source: 'backend-kociemba',
      formula: kociembaFormula,
      solver: 'cubejs-two-phase',
      ...verifyCandidate(cubeNetFacelet54, kociembaFormula)
    });
  }

  const usableCandidates = cubeNetFacelet54
    ? candidates.filter(candidate => candidate.backendVerified)
    : candidates;
  const preferred =
    usableCandidates.find(candidate => candidate.source === 'backend-cfop')
    || usableCandidates.find(candidate => candidate.source === 'backend-kociemba')
    || null;

  return {
    ok: Boolean(preferred),
    formula: preferred?.formula || '',
    source: preferred?.source || 'no-solver-candidate',
    candidates,
    phaseSegments: preferred
      ? [{ phase: currentPhase === 'Solved' ? 'P' : currentPhase, start: 0, end: null, formula: preferred.formula }]
      : [],
    diagnostics: {
      currentPhase,
      stateStringLength: stateString.length,
      solver: preferred ? preferred.solver : null,
      cfopAvailable: candidates.some(candidate => candidate.source === 'backend-cfop'),
      fallbackAvailable: candidates.some(candidate => candidate.source === 'backend-kociemba'),
      verifiedCandidateCount: usableCandidates.length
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
