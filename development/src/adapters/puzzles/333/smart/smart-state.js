import cube from '../../../../vendor/min2phase.js';
export const SOLVED = 'URFDLB'.split('').map(face => face.repeat(9)).join('');
export function inverse(moves) {
  return [...moves].reverse().map(move => move.endsWith('2') ? move : move.endsWith("'") ? move[0] : move + "'").join(' ');
}
export class SmartState {
  constructor() { this.reset(); }
  reset() {
    this.facelets = null; this.serial = null; this.synced = false;
    this.anchor = 0; this.alternateHalf = new Map();
    this.target = null; this.checkpoints = []; this.completed = false;
    this.stage = 'scrambling'; this.deviations = []; this.revision = 0;
    this.issues = new Set();
  }
  setTarget(scramble, target) {
    this.target = target; this.completed = false; this.deviations = [];
    this.stage = 'scrambling'; this.revision++;
    let state = SOLVED;
    this.checkpoints = [state]; this.alternateHalf = new Map(); this.anchor = 0;
    for (const move of scramble.split(/\s+/).filter(Boolean)) {
      if (move.endsWith('2')) {
        this.alternateHalf.set(cube.applyMove(state, move[0]+"'"),this.checkpoints.length);
        state = cube.applyMove(state, move[0]); this.checkpoints.push(state);
        state = cube.applyMove(state, move[0]); this.checkpoints.push(state);
      } else { state = cube.applyMove(state, move); this.checkpoints.push(state); }
    }
    this.update();
  }
  snapshot(event, explicit = false) {
    // 序号过旧的状态不能覆盖已处理的新动作。
    if (!explicit && this.serial !== null && event.serial !== this.serial) return;
    cube.applyMove(event.facelets, 'U');
    const mismatch = this.facelets && this.facelets !== event.facelets;
    if (mismatch && !explicit) { this.synced = false; this.issues.add('state_mismatch'); this.revision++; return; }
    if (explicit) { this.deviations = []; this.completed = false; this.stage = 'scrambling'; }
    this.facelets = event.facelets; this.serial = event.serial; this.synced = true;
    this.revision++; this.update();
  }
  move(event) {
    if (this.serial !== null) {
      const delta = (event.serial - this.serial + 256) % 256;
      if (delta === 0 || delta > 128) return false;
      if (delta !== 1) { this.synced = false; this.issues.add('missing_moves'); }
    }
    this.serial = event.serial; this.revision++;
    if (this.facelets && this.synced) this.facelets = cube.applyMove(this.facelets, event.move);
    if (event.localTimestamp == null || event.cubeTimestamp == null) this.issues.add('missing_timestamps');
    if (this.completed && ['waiting','rollback','starting'].includes(this.stage)) {
      this.deviations.push(event.move); this.stage = 'rollback';
    }
    if (this.synced && this.stage === 'scrambling' && this.progress < 0) {
      if (inverse([event.move]) === this.deviations.at(-1)) this.deviations.pop();
      else this.deviations.push(event.move);
    }
    this.update(); return true;
  }
  update() {
    if (!this.synced || !this.target) return;
    if (this.stage === 'scrambling' && this.progress >= 0) {
      this.anchor = this.progress; this.deviations = [];
    }
    if (this.facelets === this.target && ['scrambling','waiting','rollback'].includes(this.stage)) {
      this.anchor = this.checkpoints.length-1; this.completed = true; this.stage = 'waiting'; this.deviations = [];
    }
  }
  get canStart() { return this.synced && this.completed && this.stage === 'waiting' && this.facelets === this.target; }
  get progress() { const index = this.checkpoints.lastIndexOf(this.facelets); return index >= 0 ? index : (this.alternateHalf?.get(this.facelets) ?? -1); }
  disconnect() { this.synced = false; this.revision++; this.issues.add('disconnected'); }
}
