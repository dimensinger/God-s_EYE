const { createInitialState, applyMove, invertSequence } = require('./前端ui/src/lib/cubeLogic.js');
// Wait, cubeLogic uses ES modules (import/export). I cannot require it directly in Node.
