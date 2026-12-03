import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

function makeLine(cells: number[], clue: number[]) {
  // State s has consumed s symbols of the shortest legal line. At a gap
  // an extra dot can be consumed without advancing to the next state.
  const symbols: number[] = [];
  const gap = [true];
  for (const run of clue) {
    if (symbols.length) {
      symbols.push(0);
      gap.push(true);
    }
    for (let i = 0; i < run; i++) {
      symbols.push(1);
      gap.push(false);
    }
  }
  const end = symbols.length;
  gap[end] = true;
  const states = end + 1;
  return {
    cells, symbols, gap, end, states,
    forward: new Float64Array((cells.length + 1) * states),
    backward: new Float64Array(states + 1),
  };
}

type Line = ReturnType<typeof makeLine>;
type Observe = (cell: number, filled: number, empty: number) => void;

// Sum accepting paths through each possible cell value, omitting that
// cell's own weight. A zero sum rules the value out. With soft evidence
// normalize each layer. During search all weights are 0, 1/2 or 1.
function scan(line: Line, weights: Float64Array, soft: boolean, observe: Observe) {
  const { cells, symbols, gap, states, end, forward, backward } = line;
  const slack = cells.length - end;
  forward[0] = 1;
  for (let i = 0; i < cells.length; i++) {
    const p = weights[cells[i]], q = 1 - p;
    const offset = i * states, next = offset + states;
    const low = Math.max(0, i + 1 - slack), high = Math.min(i + 1, end);
    let total = 0;
    for (let s = low; s <= high; s++) {
      let mass = gap[s] ? q * forward[offset + s] : 0;
      if (s > 0) mass += (symbols[s - 1] ? p : q) * forward[offset + s - 1];
      forward[next + s] = mass;
      total += mass;
    }
    if (total === 0) return false;
    if (soft) {
      for (let s = low; s <= high; s++) forward[next + s] /= total;
    }
  }

  backward.fill(0);
  backward[end] = 1;
  for (let i = cells.length - 1; i >= 0; i--) {
    const cell = cells[i], p = weights[cell], q = 1 - p;
    const low = Math.max(0, i - slack), high = Math.min(i, end);
    let filled = 0, empty = 0, total = 0;
    for (let s = low; s <= high; s++) {
      const advance = backward[s + 1];
      const ink = symbols[s] === 1 ? advance : 0;
      const dot = (gap[s] ? backward[s] : 0) + (symbols[s] === 0 ? advance : 0);
      const prefix = forward[i * states + s];
      filled += prefix * ink;
      empty += prefix * dot;
      backward[s] = p * ink + q * dot;
      total += backward[s];
    }
    if (soft) {
      if (total === 0) return false;
      for (let s = low; s <= high; s++) backward[s] /= total;
    }
    observe(cell, filled, empty);
  }
  return true;
}

function update(line: Line, incoming: Float64Array, outgoing: Float64Array) {
  scan(line, incoming, true, (cell, filled, empty) => {
    if (filled + empty === 0) return;
    const message = filled / (filled + empty);
    const damped = outgoing[cell] + 0.65 * (message - outgoing[cell]);
    outgoing[cell] = Math.max(1e-12, Math.min(1 - 1e-12, damped));
  });
}

function complete(lines: Line[], width: number, height: number,
                  belief: Float64Array, cutoff: number, budget: number) {
  const grid = new Float64Array(belief.length).fill(0.5);
  const trail: number[] = [];
  const queue: number[] = [];
  const pending = new Uint8Array(lines.length);
  const failures = new Uint32Array(lines.length);
  const order = Array.from(grid.keys()).sort((a, b) =>
    Math.abs(belief[b] - 0.5) - Math.abs(belief[a] - 0.5));
  const row = (c: number) => Math.floor(c / width);
  const col = (c: number) => height + c % width;

  function enqueue(k: number) {
    if (pending[k]) return;
    pending[k] = 1;
    queue.push(k);
  }
  function assign(cell: number, value: number) {
    grid[cell] = value;
    trail.push(cell);
  }
  for (const cell of order) {
    if (Math.min(belief[cell], 1 - belief[cell]) < cutoff) {
      assign(cell, Number(belief[cell] > 0.5));
    }
  }
  for (let k = 0; k < lines.length; k++) enqueue(k);

  let nodes = 0;
  function visit(): boolean {
    if (++nodes > budget) return false;
    for (let head = 0; head < queue.length; head++) {
      const k = queue[head];
      pending[k] = 0;
      const viable = scan(lines[k], grid, false, (cell, filled, empty) => {
        if (grid[cell] !== 0.5 || (filled > 0 && empty > 0)) return;
        assign(cell, Number(filled > 0));
        enqueue(k < height ? col(cell) : row(cell));
      });
      if (!viable) {
        failures[k]++;
        pending.fill(0);
        queue.length = 0;
        return false;
      }
    }
    queue.length = 0;
    if (trail.length === grid.length) return true;

    // Revisit lines that caused contradictions, breaking ties by confidence.
    let best = -1, bestWeight = -1;
    for (const cell of order) {
      if (grid[cell] !== 0.5) continue;
      const weight = failures[row(cell)] + failures[col(cell)];
      if (weight > bestWeight) {
        bestWeight = weight;
        best = cell;
      }
    }
    const mark = trail.length, first = Number(belief[best] > 0.5);
    for (const value of [first, 1 - first]) {
      assign(best, value);
      enqueue(row(best));
      enqueue(col(best));
      if (visit()) return true;
      if (nodes > budget) return false;
      while (trail.length > mark) grid[trail.pop()!] = 0.5;
    }
    return false;
  }
  return visit() ? grid : null;
}

function solve(width: number, height: number, clues: number[][]) {
  const lines = clues.map((clue, k) => {
    const cells = k < height
      ? Array.from({ length: width }, (_, x) => k * width + x)
      : Array.from({ length: height }, (_, y) => y * width + k - height);
    return makeLine(cells, clue);
  });
  const rows = new Float64Array(width * height).fill(0.5);
  const cols = rows.slice(), belief = rows.slice();
  for (let round = 1; round <= 76; round++) {
    for (let k = 0; k < height; k++) update(lines[k], cols, rows);
    for (let k = height; k < lines.length; k++) update(lines[k], rows, cols);
    if (![18, 32, 48, 76].includes(round)) continue;
    for (let c = 0; c < belief.length; c++) {
      const filled = rows[c] * cols[c];
      const empty = (1 - rows[c]) * (1 - cols[c]);
      belief[c] = filled / (filled + empty);
    }
    const result = complete(lines, width, height, belief,
      round < 48 ? 1e-5 : 5e-8, round === 18 ? 800 : 4000);
    if (result) return result;
  }
  // Retry with all confidence-based assumptions released.
  return complete(lines, width, height, belief, 0, 10000)
    ?? belief.map(p => Number(p > 0.5));
}

const input = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const output = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
for (const id of readdirSync(input).sort()) {
  const text = readFileSync(join(input, id, 'puzzle.txt'), 'utf8');
  const [header, ...rest] = text.trim().split(/\r?\n/);
  const numbers = (s: string) => s.trim().split(/\s+/).map(Number);
  const [width, height] = numbers(header);
  const clues = rest.map(s => numbers(s).filter(n => n > 0));
  const grid = solve(width, height, clues);
  const rows: string[] = [];
  for (let y = 0; y < height; y++) {
    let line = '';
    for (let x = 0; x < width; x++) line += grid[y * width + x] ? '#' : '.';
    rows.push(line);
  }
  mkdirSync(join(output, id), { recursive: true });
  writeFileSync(join(output, id, 'solution.txt'), rows.join('\n') + '\n');
}
