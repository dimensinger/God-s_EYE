import assert from 'node:assert/strict';
import { normalizeRecognitionFormula, parseRecognitionResult, recognizeVideo } from '../src/lib/videoRecognition.js';
import { applyMove, createInitialState, isCubeSolved, parseFormulaToSnapshots } from '../src/lib/cubeLogic.js';

assert.equal(normalizeRecognitionFormula(['R', 'U2', 'F’']), "R U2 F'");
assert.throws(() => normalizeRecognitionFormula('R malformed'), /不支持/);
assert.throws(() => parseRecognitionResult(''), /没有动作公式/);
assert.throws(() => parseRecognitionResult('<html>login</html>'), /不支持/);
assert.throws(() => parseRecognitionResult('{invalid'), /有效的 JSON/);
assert.equal(parseRecognitionResult('"R U"').formula, 'R U');

const backendResult = {
  solved: null,
  candidates: [
    { path: ['R', 'U'], trace: [{ start_seconds: 0, end_seconds: 0.2 }] },
    { path: ["F'"], solved: true },
  ],
  run_metadata: { arguments: { scramble: 'F R' } },
};
assert.deepEqual(parseRecognitionResult(JSON.stringify(backendResult)), {
  formula: 'R U', initialScramble: 'F R', hasTiming: true,
});
assert.equal(parseRecognitionResult({ status: 'done', result: backendResult }).formula, 'R U');
assert.throws(() => parseRecognitionResult({ status: 'failed', message: '模型缺失' }), /模型缺失/);

const file = new File(['test video bytes'], 'sample.mp4', { type: 'video/mp4' });
const endpoint = 'http://127.0.0.1:9876/upload';
let uploadCount = 0;
const synchronous = await recognizeVideo({
  endpoint, file, initialScramble: "U' R'",
  fetchImpl: async (url, request) => {
    uploadCount++;
    assert.equal(url, endpoint);
    assert.equal(request.method, 'POST');
    assert.equal(request.body.get('video').name, 'sample.mp4');
    assert.equal(await request.body.get('video').text(), 'test video bytes');
    assert.equal(request.body.get('scramble'), "U' R'");
    return new Response('R U');
  },
});
assert.equal(uploadCount, 1);
assert.equal(synchronous.formula, 'R U');

const calls = [];
const messages = [];
const progressEvents = [];
const responses = [
  { job_id: 'abc', status: 'queued', status_url: '/jobs/abc' },
  { status: 'running', message: '正在搜索', progress: 0.5, stage: 'search', stage_progress: .4,
    processed_frames: 40, total_frames: 100, updated_at: 1000, started_at: 990 },
  { status: 'done', result: backendResult },
];
const asyncResult = await recognizeVideo({
  endpoint, file, pollIntervalMs: 1,
  onProgress: event => { messages.push(event.message); progressEvents.push(event); },
  fetchImpl: async (url) => {
    calls.push(url);
    return Response.json(responses.shift());
  },
});
assert.equal(asyncResult.formula, 'R U');
assert.deepEqual(calls, [endpoint, 'http://127.0.0.1:9876/jobs/abc', 'http://127.0.0.1:9876/jobs/abc']);
assert.ok(messages.includes('正在搜索'));
assert.equal(progressEvents[0].stage, 'upload');
assert.equal(progressEvents[0].stageProgress, undefined, 'Upload byte progress must not be invented');
assert.deepEqual(progressEvents.find(event => event.stage === 'search'), {
  message: '正在搜索', progress: .5, stage: 'search', stageProgress: .4,
  processedFrames: 40, totalFrames: 100, totalFramesEstimated: undefined, updatedAt: 1000, startedAt: 990,
});
assert.equal(progressEvents.at(-1).stageProgress, 1);

await assert.rejects(recognizeVideo({ endpoint: '', file }), /填写并保存/);
await assert.rejects(recognizeVideo({ endpoint: 'file:///video', file }), /HTTP/);
await assert.rejects(recognizeVideo({ endpoint, file, fetchImpl: async () =>
  Response.json({ job_id: 'missing-status-url' }, { status: 202 }) }), /status_url/);
await assert.rejects(recognizeVideo({ endpoint, file, fetchImpl: async () =>
  Response.json({ error: '不支持该视频格式' }, { status: 400 }) }), /不支持该视频格式/);
await assert.rejects(recognizeVideo({ endpoint, file, fetchImpl: async () =>
  { throw new TypeError('Failed to fetch'); } }), /无法连接/);

const stop = new AbortController();
await assert.rejects(recognizeVideo({
  endpoint, file, signal: stop.signal,
  fetchImpl: async () => {
    stop.abort();
    return Response.json({ job_id: 'cancel', status: 'queued', status_url: '/jobs/cancel' });
  },
}), { name: 'AbortError' });
await assert.rejects(recognizeVideo({
  endpoint, file, timeoutMs: 5,
  fetchImpl: async (_, { signal }) => new Promise((_, reject) => {
    signal.addEventListener('abort', () => reject(new DOMException('timeout', 'AbortError')), { once: true });
  }),
}), /超时/);

// A fragment must replay from the supplied scramble, rather than an assumed solved endpoint.
const fragmentInitial = applyMove(createInitialState(), 'F');
const fragment = await parseFormulaToSnapshots(fragmentInitial, 'R U', null, { skipBackendAnalysis: true });
assert.equal(fragment.length, 3);
assert.deepEqual(fragment[0].state, fragmentInitial);
assert.notEqual(fragment[0].phase, 'Init', 'The first recognized move must count toward its actual phase');
assert.deepEqual(fragment[2].state, applyMove(applyMove(fragmentInitial, 'R'), 'U'));
assert.equal(isCubeSolved(fragment[2].state), false);

console.log('Video recognition checks passed: backend result, upload, polling, errors, abort, timeout, fragment replay.');
