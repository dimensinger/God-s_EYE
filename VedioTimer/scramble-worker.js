import min2phase from './vendor/min2phase.js';
// 复用 obsidian_cstimer 的三阶生成流程；目标状态以实际公式为准。
self.onmessage = () => {
  try {
    const scramble = min2phase.solve(min2phase.randomCube()).trim().replace(/\s+/g, ' ');
    if (!/^[URFDLB](?:2|')?(?: [URFDLB](?:2|')?)*$/.test(scramble)) throw new Error('生成器未返回有效公式');
    self.postMessage({scramble, targetFacelets: min2phase.fromScramble(scramble)});
  } catch (error) { self.postMessage({error: error.message}); }
};
