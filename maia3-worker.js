// SPDX-License-Identifier: AGPL-3.0-only
//
// Maia 3 in a Web Worker, spoken to in UCI. One command per message in, one or
// more lines per message out.
//
// The board and move encoding follows maia3/dataset.py and maia3/utils.py of
// https://github.com/CSSLab/maia3 (AGPL-3.0), rewritten in JavaScript on
// 2026-12-20. See NOTICE.txt and LICENSE.
//
// This program judges no move. The caller sends the moves it may choose from
// (`go searchmoves …`) and gets back how likely Maia 3 finds each:
//
//   uci                                   -> id …, option …, uciok
//   isready                               -> info string load <got> <of>, readyok
//   setoption name SelfElo value 700
//   setoption name OppoElo value 700
//   position startpos moves e2e4 e7e5     (or: position fen <six fields> moves …)
//   go searchmoves g1f3 f1c4 d1h5         -> info string policy g1f3:0.41 …
//                                            bestmove g1f3
//
// Two model sizes: the 5M one unless the worker is started with `?model=23m`.
'use strict';

const MODELS = {
  '5m': {
    name: 'Maia3 5M',
    file: 'maia3-5m-fp16.onnx',
    bytes: 10823483,
    sha256: '4a013e05d69da7e74f102874384c41de93c761b7758cbda9368eb76d7da1af60',
  },
  '23m': {
    name: 'Maia3 23M',
    file: 'maia3-23m-fp16.onnx',
    bytes: 45856158,
    sha256: '2fe46e15b0f62598cdea38fb387b88ca603870b562416c6874ec5413522fd915',
  },
};
const MODEL =
  MODELS[new URL(self.location.href).searchParams.get('model') || '5m'];
if (!MODEL) throw new Error('no such model');
// ONNX Runtime asks for a shared WebAssembly memory that may grow to 4 GiB.
// WebKit on iPhone and iPad reserves the whole maximum at once and can refuse
// it ("RangeError: Out of memory"), however small the model. So ask for at most
// 1 GiB, far more than either model uses, and for less while that is refused.
const NativeMemory = WebAssembly.Memory;
WebAssembly.Memory = function Memory(descriptor) {
  if (!descriptor || !descriptor.shared) return new NativeMemory(descriptor);
  let maximum = Math.min(descriptor.maximum, 16384); // pages of 64 KiB
  for (;;) {
    try {
      return new NativeMemory({ ...descriptor, maximum });
    } catch (error) {
      if (!(error instanceof RangeError) || maximum <= 4096) throw error;
      maximum /= 2;
    }
  }
};
WebAssembly.Memory.prototype = NativeMemory.prototype;

// ONNX Runtime Web (MIT), served beside this file.
importScripts('ort.wasm.min.js');
ort.env.wasm.numThreads = 1;
ort.env.wasm.wasmPaths = new URL('./', self.location.href).href;

const HISTORY = 8;
const TYPES = { p: 0, n: 1, b: 2, r: 3, q: 4, k: 5 };
const PROMOTIONS = { q: 0, r: 1, b: 2, n: 3 };
const START = ['rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR', 'w'];

const say = (line) => postMessage(line);

/** a1 = 0 … h8 = 63. */
const square = (name) =>
  (name.charCodeAt(1) - 49) * 8 + (name.charCodeAt(0) - 97);

function fromFen(fields) {
  const squares = new Array(64).fill(null);
  let rank = 7;
  let file = 0;
  for (const c of fields[0]) {
    if (c === '/') {
      rank -= 1;
      file = 0;
    } else if (c >= '1' && c <= '8') {
      file += Number(c);
    } else {
      squares[rank * 8 + file] = c;
      file += 1;
    }
  }
  return { squares, white: fields[1] !== 'b' };
}

/** The board after a move already known to be legal. */
function after(board, uci) {
  const from = square(uci.slice(0, 2));
  const to = square(uci.slice(2, 4));
  const squares = board.squares.slice();
  let piece = squares[from];
  if (!piece) throw new Error(`no piece to move for ${uci}`);
  const kind = piece.toLowerCase();
  // En passant: a pawn takes onto an empty square.
  if (kind === 'p' && from % 8 !== to % 8 && !squares[to]) {
    squares[from - (from % 8) + (to % 8)] = null;
  }
  // Castling: the king steps two files and the rook comes over.
  if (kind === 'k' && Math.abs((to % 8) - (from % 8)) === 2) {
    const row = from - (from % 8);
    const short = to % 8 === 6;
    squares[row + (short ? 5 : 3)] = squares[row + (short ? 7 : 0)];
    squares[row + (short ? 7 : 0)] = null;
  }
  if (uci.length === 5) {
    piece = board.white ? uci[4].toUpperCase() : uci[4];
  }
  squares[to] = piece;
  squares[from] = null;
  return { squares, white: !board.white };
}

/** The last eight positions, each seen by its own side to move. */
function encode(history) {
  const last = history.slice(-HISTORY);
  while (last.length < HISTORY) last.unshift(last[0]);
  const data = new Float32Array(64 * 12 * HISTORY);
  last.forEach((board, h) => {
    for (let at = 0; at < 64; at += 1) {
      const piece = board.squares[at];
      if (!piece) continue;
      const own = (piece === piece.toUpperCase()) === board.white;
      const seen = board.white ? at : at ^ 56;
      data[seen * 12 * HISTORY + h * 12 +
        TYPES[piece.toLowerCase()] + (own ? 0 : 6)] = 1;
    }
  });
  return data;
}

/** Where [uci] sits in the model's 4352 moves, mirrored for Black. */
function moveIndex(uci, white) {
  let from = square(uci.slice(0, 2));
  let to = square(uci.slice(2, 4));
  if (!white) {
    from ^= 56;
    to ^= 56;
  }
  if (uci.length === 5) {
    return 4096 + ((from % 8) * 8 + (to % 8)) * 4 + PROMOTIONS[uci[4]];
  }
  return from * 64 + to;
}

/** The kept copy of the model, in IndexedDB. */
function store(action, key, value) {
  return new Promise((resolve, reject) => {
    const open = indexedDB.open('maia3-uci', 1);
    open.onupgradeneeded = () => open.result.createObjectStore('files');
    open.onerror = () => reject(open.error);
    open.onsuccess = () => {
      const db = open.result;
      const deal = db.transaction(
        'files', action === 'get' ? 'readonly' : 'readwrite');
      const files = deal.objectStore('files');
      const request =
        action === 'get' ? files.get(key) : files.put(value, key);
      deal.oncomplete = () => {
        db.close();
        resolve(request.result);
      };
      deal.onerror = deal.onabort = () => {
        db.close();
        reject(deal.error);
      };
    };
  });
}

async function matches(bytes) {
  // Browsers hash only on secure pages; elsewhere the size is what is checked.
  if (!self.crypto || !self.crypto.subtle) return true;
  const digest = await self.crypto.subtle.digest('SHA-256', bytes);
  const hex = Array.from(new Uint8Array(digest),
    (b) => b.toString(16).padStart(2, '0')).join('');
  return hex === MODEL.sha256;
}

async function modelBytes() {
  const key = `${MODEL.file}:${MODEL.sha256}`;
  const kept = await store('get', key).catch(() => undefined);
  if (kept && kept.byteLength === MODEL.bytes) {
    say(`info string load ${MODEL.bytes} ${MODEL.bytes}`);
    return new Uint8Array(kept);
  }
  const response = await fetch(MODEL.file);
  if (!response.ok) throw new Error(`model answered ${response.status}`);
  const bytes = new Uint8Array(MODEL.bytes);
  const reader = response.body.getReader();
  let got = 0;
  let told = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    if (got + value.length > MODEL.bytes) {
      throw new Error('the model is not the expected file');
    }
    bytes.set(value, got);
    got += value.length;
    if (got - told >= 500000 || got === MODEL.bytes) {
      told = got;
      say(`info string load ${got} ${MODEL.bytes}`);
    }
  }
  if (got !== MODEL.bytes || !(await matches(bytes))) {
    throw new Error('the model is not the expected file');
  }
  // A browser that will not keep it downloads it again next time.
  await store('put', key, bytes.buffer).catch(() => {});
  return bytes;
}

let session = null;
let selfElo = 1500;
let oppoElo = 1500;
let history = [fromFen(START)];

async function load() {
  if (session) return;
  session = await ort.InferenceSession.create(
    await modelBytes(), { executionProviders: ['wasm'] });
}

function position(words) {
  const moves = words.indexOf('moves');
  const fields = words[1] === 'fen' ? words.slice(2, 8) : START;
  const line = [fromFen(fields)];
  for (const uci of moves < 0 ? [] : words.slice(moves + 1)) {
    line.push(after(line[line.length - 1], uci));
  }
  history = line;
}

const elo = (value) =>
  BigInt64Array.of(BigInt(Math.min(5000, Math.max(0, Math.round(value)))));

async function go(words) {
  const moves = words.slice(words.indexOf('searchmoves') + 1);
  if (words.indexOf('searchmoves') < 0 || moves.length === 0) {
    throw new Error('go needs searchmoves');
  }
  await load();
  const board = history[history.length - 1];
  const out = await session.run({
    tokens: new ort.Tensor('float32', encode(history), [1, 64, 12 * HISTORY]),
    self_elo: new ort.Tensor('int64', elo(selfElo), [1]),
    oppo_elo: new ort.Tensor('int64', elo(oppoElo), [1]),
  }, ['policy']);
  const scores = moves.map((m) => out.policy.data[moveIndex(m, board.white)]);
  const top = Math.max(...scores);
  const weights = scores.map((s) => Math.exp(s - top));
  const sum = weights.reduce((a, b) => a + b, 0);
  say('info string policy ' +
    moves.map((m, i) => `${m}:${(weights[i] / sum).toFixed(6)}`).join(' '));
  say(`bestmove ${moves[scores.indexOf(top)]}`);
}

async function command(line) {
  const words = line.split(/\s+/);
  switch (words[0]) {
    case 'uci':
      say(`id name ${MODEL.name}`);
      say('id author CSSLab, University of Toronto');
      say('option name SelfElo type spin default 1500 min 0 max 5000');
      say('option name OppoElo type spin default 1500 min 0 max 5000');
      say('uciok');
      break;
    case 'isready':
      await load();
      say('readyok');
      break;
    case 'setoption': {
      const set = /^setoption name (\S+) value (\d+)$/.exec(line);
      if (set && set[1] === 'SelfElo') selfElo = Number(set[2]);
      if (set && set[1] === 'OppoElo') oppoElo = Number(set[2]);
      break;
    }
    case 'ucinewgame':
      history = [fromFen(START)];
      break;
    case 'position':
      position(words);
      break;
    case 'go':
      await go(words);
      break;
    default:
      break;
  }
}

let queue = Promise.resolve();
onmessage = (event) => {
  const line = String(event.data).trim();
  if (line === 'quit') {
    close();
    return;
  }
  queue = queue.then(() => command(line)).catch((error) => {
    const why = String((error && error.message) || error).replace(/\s+/g, ' ');
    say(`info string error ${why}`);
  });
};
