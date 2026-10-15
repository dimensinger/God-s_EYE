import fs from 'node:fs';
import {
  applyFormulaToCubeNetFacelet54,
  isCubeNetColorSolved,
} from '../src/lib/cubeNetState.js';

const readStdin = async () => {
  let data = '';
  for await (const chunk of process.stdin) {
    data += chunk;
  }
  return data;
};

try {
  const input = process.argv[2]
    ? fs.readFileSync(process.argv[2], 'utf8')
    : await readStdin();
  const payload = input.trim() ? JSON.parse(input) : {};
  const cubeNetFacelet54 = String(payload.cubeNetFacelet54 || '');
  const formula = String(payload.formula || '');
  const result = applyFormulaToCubeNetFacelet54(cubeNetFacelet54, formula);
  const solves = result.ok && isCubeNetColorSolved(result.state);

  process.stdout.write(JSON.stringify({
    ok: result.ok,
    solves,
    stateAfterSolution: result.state,
    unsupportedMove: result.unsupportedMove || null,
  }));
} catch (error) {
  process.stdout.write(JSON.stringify({
    ok: false,
    solves: false,
    error: error instanceof Error ? error.message : String(error),
  }));
  process.exitCode = 1;
}
