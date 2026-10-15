import fs from 'node:fs';
import {
  cubeNetToNativeCfopStateString,
  findCubeNetCenterRestoreFormula,
  getCubeNetCenterSignature,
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
  const result = findCubeNetCenterRestoreFormula(cubeNetFacelet54);

  process.stdout.write(JSON.stringify({
    ...result,
    centerSignature: getCubeNetCenterSignature(result.state || cubeNetFacelet54),
    stateString: result.ok ? cubeNetToNativeCfopStateString(result.state) : '',
  }));
} catch (error) {
  process.stdout.write(JSON.stringify({
    ok: false,
    formula: '',
    state: '',
    stateString: '',
    error: error instanceof Error ? error.message : String(error),
  }));
  process.exitCode = 1;
}
