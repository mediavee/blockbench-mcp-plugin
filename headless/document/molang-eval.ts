/**
 * Sandboxed, zero-eval Molang AST parser & evaluator shared by headless pose
 * sampling, animation validation gates, Bedrock export, and the WebGPU renderer.
 *
 * Follows Minecraft / Blockbench Molang conventions:
 * - Trigonometric functions (`math.sin`, `math.cos`, `math.tan`, `math.asin`,
 *   `math.acos`, `math.atan`, `math.atan2`) operate in **degrees**, not radians.
 * - Supports numbers, `true`/`false`, arithmetic, comparisons, logical ops,
 *   ternary `?:`, null-coalescing `??`, statements separated by `;`, `return`,
 *   local `t.`/`temp.` and `v.`/`variable.` assignments, `q.`/`query.` and
 *   `c.`/`context.` lookups, and standard `math.*` functions.
 * - Strict token and evaluation step budgets prevent pathological inputs from
 *   stalling the server.
 *
 * @module
 */

const DEG_TO_RAD = Math.PI / 180;
const RAD_TO_DEG = 180 / Math.PI;
const MAX_TOKENS = 2048;
const MAX_STEPS = 4096;

/** Runtime query/variable context for evaluating a Molang expression. */
export interface IMolangContext {
  /** Animation playback time in seconds (`q.anim_time` / `query.anim_time`). */
  animTime?: number;
  /** Entity lifetime in seconds (`q.life_time`); defaults to `animTime`. */
  lifeTime?: number;
  /** Additional query overrides, keyed without the `q.`/`query.` prefix (case-insensitive). */
  queries?: Readonly<Record<string, number>>;
  /** Additional `variable.*` / `v.*` values, keyed without prefix (case-insensitive). */
  variables?: Readonly<Record<string, number>>;
}

type TokenKind = "number" | "ident" | "op" | "punct" | "eof";
interface IToken {
  kind: TokenKind;
  value: string;
}

type Expr =
  | { kind: "num"; value: number }
  | { kind: "ref"; scope: string; name: string }
  | { kind: "unary"; op: "-" | "+" | "!"; arg: Expr }
  | { kind: "binary"; op: string; left: Expr; right: Expr }
  | { kind: "ternary"; cond: Expr; then: Expr; else: Expr }
  | { kind: "call"; fn: string; args: Expr[] }
  | { kind: "assign"; scope: string; name: string; value: Expr }
  | { kind: "return"; value: Expr };

/** Pre-compiled Molang program that can be evaluated repeatedly without re-parsing. */
export interface ICompiledMolang {
  readonly source: string;
  readonly statements: readonly Expr[];
  /** Query names referenced that were not built-in time/math constants. */
  readonly queries: readonly string[];
}

const TWO_CHAR_OPS = new Set(["==", "!=", "<=", ">=", "&&", "||", "??", "->"]);
const SINGLE_OPS = new Set(["+", "-", "*", "/", "%", "<", ">", "!", "=", "?", ":"]);
const PUNCTS = new Set(["(", ")", ",", ";"]);

const MAX_SOURCE_LENGTH = 8192;
const MAX_IDENT_LENGTH = 128;

function tokenize(source: string): IToken[] {
  if (source.length > MAX_SOURCE_LENGTH) throw new Error("Molang expression exceeds source length limit.");
  const tokens: IToken[] = [];
  let i = 0;
  const n = source.length;

  while (i < n) {
    if (tokens.length >= MAX_TOKENS) throw new Error("Molang expression exceeds token limit.");
    const ch = source[i]!;
    if (ch <= " ") {
      i++;
      continue;
    }
    if ((ch >= "0" && ch <= "9") || (ch === "." && i + 1 < n && source[i + 1]! >= "0" && source[i + 1]! <= "9")) {
      const start = i;
      while (i < n && source[i]! >= "0" && source[i]! <= "9") i++;
      if (i < n && source[i] === ".") {
        i++;
        while (i < n && source[i]! >= "0" && source[i]! <= "9") i++;
      }
      if (i < n && (source[i] === "e" || source[i] === "E")) {
        const expStart = i;
        i++;
        if (i < n && (source[i] === "+" || source[i] === "-")) i++;
        const digitsStart = i;
        while (i < n && source[i]! >= "0" && source[i]! <= "9") i++;
        if (i === digitsStart) i = expStart;
      }
      if (i < n && (source[i] === "f" || source[i] === "F")) i++;
      tokens.push({ kind: "number", value: source.slice(start, i).replace(/[fF]$/, "") });
      continue;
    }
    if ((ch >= "a" && ch <= "z") || (ch >= "A" && ch <= "Z") || ch === "_") {
      const start = i;
      i++;
      while (i < n) {
        const c = source[i]!;
        if ((c >= "a" && c <= "z") || (c >= "A" && c <= "Z") || (c >= "0" && c <= "9") || c === "_" || c === ".") i++;
        else break;
      }
      const ident = source.slice(start, i);
      if (ident.length > MAX_IDENT_LENGTH) throw new Error("Molang identifier exceeds length limit.");
      tokens.push({ kind: "ident", value: ident });
      continue;
    }
    const two = i + 1 < n ? source.slice(i, i + 2) : "";
    if (TWO_CHAR_OPS.has(two)) {
      tokens.push({ kind: "op", value: two });
      i += 2;
      continue;
    }
    if (SINGLE_OPS.has(ch)) {
      tokens.push({ kind: "op", value: ch });
      i++;
      continue;
    }
    if (PUNCTS.has(ch)) {
      tokens.push({ kind: "punct", value: ch });
      i++;
      continue;
    }
    throw new Error(`Unexpected character "${ch}" in Molang expression.`);
  }
  tokens.push({ kind: "eof", value: "" });
  return tokens;
}

class Parser {
  private pos = 0;
  readonly queries = new Set<string>();

  constructor(private readonly tokens: readonly IToken[]) {}

  private peek(): IToken {
    return this.tokens[this.pos]!;
  }

  private consume(): IToken {
    return this.tokens[this.pos++]!;
  }

  private matchOp(op: string): boolean {
    if (this.peek().kind === "op" && this.peek().value === op) {
      this.pos++;
      return true;
    }
    return false;
  }

  private matchPunct(p: string): boolean {
    if (this.peek().kind === "punct" && this.peek().value === p) {
      this.pos++;
      return true;
    }
    return false;
  }

  parseProgram(): Expr[] {
    const statements: Expr[] = [];
    while (this.peek().kind !== "eof") {
      while (this.matchPunct(";")) {
        // skip empty statements
      }
      if (this.peek().kind === "eof") break;
      statements.push(this.parseStatement());
      if (this.peek().kind !== "eof" && !this.matchPunct(";")) {
        throw new Error(`Expected ";" between Molang statements, got "${this.peek().value}".`);
      }
    }
    return statements;
  }

  private parseStatement(): Expr {
    if (this.peek().kind === "ident" && this.peek().value.toLowerCase() === "return") {
      this.consume();
      return { kind: "return", value: this.parseTernary() };
    }
    const left = this.parseTernary();
    if (this.matchOp("=")) {
      if (left.kind !== "ref") throw new Error("Left-hand side of Molang assignment must be a variable.");
      return { kind: "assign", scope: left.scope, name: left.name, value: this.parseTernary() };
    }
    return left;
  }

  private parseTernary(): Expr {
    const cond = this.parseCoalesce();
    if (!this.matchOp("?")) return cond;
    const thenBranch = this.parseTernary();
    if (!this.matchOp(":")) {
      // Molang allows binary conditional `cond ? value` (evaluates to 0 when false).
      return { kind: "ternary", cond, then: thenBranch, else: { kind: "num", value: 0 } };
    }
    const elseBranch = this.parseTernary();
    return { kind: "ternary", cond, then: thenBranch, else: elseBranch };
  }

  private parseCoalesce(): Expr {
    let expr = this.parseOr();
    while (this.matchOp("??")) {
      expr = { kind: "binary", op: "??", left: expr, right: this.parseOr() };
    }
    return expr;
  }

  private parseOr(): Expr {
    let expr = this.parseAnd();
    while (this.matchOp("||")) {
      expr = { kind: "binary", op: "||", left: expr, right: this.parseAnd() };
    }
    return expr;
  }

  private parseAnd(): Expr {
    let expr = this.parseEquality();
    while (this.matchOp("&&")) {
      expr = { kind: "binary", op: "&&", left: expr, right: this.parseEquality() };
    }
    return expr;
  }

  private parseEquality(): Expr {
    let expr = this.parseComparison();
    for (;;) {
      if (this.matchOp("==")) expr = { kind: "binary", op: "==", left: expr, right: this.parseComparison() };
      else if (this.matchOp("!=")) expr = { kind: "binary", op: "!=", left: expr, right: this.parseComparison() };
      else return expr;
    }
  }

  private parseComparison(): Expr {
    let expr = this.parseAdditive();
    for (;;) {
      if (this.matchOp("<")) expr = { kind: "binary", op: "<", left: expr, right: this.parseAdditive() };
      else if (this.matchOp("<=")) expr = { kind: "binary", op: "<=", left: expr, right: this.parseAdditive() };
      else if (this.matchOp(">")) expr = { kind: "binary", op: ">", left: expr, right: this.parseAdditive() };
      else if (this.matchOp(">=")) expr = { kind: "binary", op: ">=", left: expr, right: this.parseAdditive() };
      else return expr;
    }
  }

  private parseAdditive(): Expr {
    let expr = this.parseMultiplicative();
    for (;;) {
      if (this.matchOp("+")) expr = { kind: "binary", op: "+", left: expr, right: this.parseMultiplicative() };
      else if (this.matchOp("-")) expr = { kind: "binary", op: "-", left: expr, right: this.parseMultiplicative() };
      else return expr;
    }
  }

  private parseMultiplicative(): Expr {
    let expr = this.parseUnary();
    for (;;) {
      if (this.matchOp("*")) expr = { kind: "binary", op: "*", left: expr, right: this.parseUnary() };
      else if (this.matchOp("/")) expr = { kind: "binary", op: "/", left: expr, right: this.parseUnary() };
      else if (this.matchOp("%")) expr = { kind: "binary", op: "%", left: expr, right: this.parseUnary() };
      else return expr;
    }
  }

  private parseUnary(): Expr {
    if (this.matchOp("-")) return { kind: "unary", op: "-", arg: this.parseUnary() };
    if (this.matchOp("+")) return { kind: "unary", op: "+", arg: this.parseUnary() };
    if (this.matchOp("!")) return { kind: "unary", op: "!", arg: this.parseUnary() };
    return this.parsePrimary();
  }

  private parsePrimary(): Expr {
    const token = this.peek();
    if (token.kind === "number") {
      this.consume();
      const value = Number(token.value);
      if (!Number.isFinite(value)) throw new Error(`Invalid number "${token.value}" in Molang expression.`);
      return { kind: "num", value };
    }
    if (this.matchPunct("(")) {
      const inner = this.parseTernary();
      if (!this.matchPunct(")")) throw new Error("Unclosed parenthesis in Molang expression.");
      return inner;
    }
    if (token.kind === "ident") {
      this.consume();
      const lower = token.value.toLowerCase();
      if (lower === "true") return { kind: "num", value: 1 };
      if (lower === "false") return { kind: "num", value: 0 };
      if (lower === "math.pi" || lower === "pi") return { kind: "num", value: Math.PI };

      if (this.matchPunct("(")) {
        const args: Expr[] = [];
        if (!this.matchPunct(")")) {
          do {
            args.push(this.parseTernary());
          } while (this.matchPunct(","));
          if (!this.matchPunct(")")) throw new Error(`Unclosed call to "${lower}" in Molang expression.`);
        }
        return { kind: "call", fn: lower, args };
      }

      const dot = lower.indexOf(".");
      if (dot > 0) {
        const rawScope = lower.slice(0, dot);
        const name = lower.slice(dot + 1);
        const scope = normalizeScope(rawScope);
        if (scope === "q") this.queries.add(name);
        return { kind: "ref", scope, name };
      }
      return { kind: "ref", scope: "v", name: lower };
    }
    throw new Error(`Unexpected token "${token.value || token.kind}" in Molang expression.`);
  }
}

function normalizeScope(raw: string): string {
  if (raw === "query" || raw === "q") return "q";
  if (raw === "variable" || raw === "v") return "v";
  if (raw === "temp" || raw === "t") return "t";
  if (raw === "context" || raw === "c") return "c";
  return raw;
}

const MATH_FNS: Readonly<Record<string, (...a: number[]) => number>> = {
  "math.abs": (a = 0) => Math.abs(a),
  "math.acos": (a = 0) => Math.acos(Math.max(-1, Math.min(1, a))) * RAD_TO_DEG,
  "math.asin": (a = 0) => Math.asin(Math.max(-1, Math.min(1, a))) * RAD_TO_DEG,
  "math.atan": (a = 0) => Math.atan(a) * RAD_TO_DEG,
  "math.atan2": (y = 0, x = 0) => Math.atan2(y, x) * RAD_TO_DEG,
  "math.ceil": (a = 0) => Math.ceil(a),
  "math.clamp": (v = 0, lo = 0, hi = 1) => Math.max(lo, Math.min(hi, v)),
  "math.cos": (a = 0) => Math.cos(a * DEG_TO_RAD),
  "math.die_roll": (num = 1, low = 0, high = 1) => num * ((low + high) / 2),
  "math.die_roll_integer": (num = 1, low = 0, high = 1) => Math.round(num * ((low + high) / 2)),
  "math.exp": (a = 0) => Math.exp(a),
  "math.floor": (a = 0) => Math.floor(a),
  "math.hermite_blend": (t = 0) => 3 * t * t - 2 * t * t * t,
  "math.lerp": (a = 0, b = 0, t = 0) => a + (b - a) * t,
  "math.lerprotate": (a = 0, b = 0, t = 0) => {
    const start = ((((a % 360) + 360) % 360) + 180) % 360 - 180;
    const end = ((((b % 360) + 360) % 360) + 180) % 360 - 180;
    let diff = end - start;
    if (diff > 180) diff -= 360;
    else if (diff < -180) diff += 360;
    return start + diff * t;
  },
  "math.ln": (a = 1) => (a > 0 ? Math.log(a) : 0),
  "math.max": (a = 0, b = 0) => Math.max(a, b),
  "math.min": (a = 0, b = 0) => Math.min(a, b),
  "math.min_angle": (a = 0) => {
    let angle = ((a % 360) + 360) % 360;
    if (angle >= 180) angle -= 360;
    return angle;
  },
  "math.mod": (a = 0, b = 1) => (b === 0 ? 0 : a % b),
  "math.pow": (a = 0, b = 1) => Math.pow(a, b),
  "math.random": (low = 0, high = 1) => (low + high) / 2,
  "math.random_integer": (low = 0, high = 1) => Math.round((low + high) / 2),
  "math.round": (a = 0) => Math.round(a),
  "math.sign": (a = 0) => Math.sign(a),
  "math.sin": (a = 0) => Math.sin(a * DEG_TO_RAD),
  "math.sqrt": (a = 0) => (a >= 0 ? Math.sqrt(a) : 0),
  "math.tan": (a = 0) => Math.tan(a * DEG_TO_RAD),
  "math.trunc": (a = 0) => Math.trunc(a),
};

const COMPILE_CACHE = new Map<string, ICompiledMolang>();

/**
 * Compiles a Molang expression into a reusable AST.
 *
 * @throws Error on syntax errors or excessive token count.
 */
export function compileMolang(source: string): ICompiledMolang {
  if (source.length > MAX_SOURCE_LENGTH) throw new Error("Molang expression exceeds source length limit.");
  const trimmed = source.trim();
  const cached = COMPILE_CACHE.get(trimmed);
  if (cached !== undefined) return cached;
  const tokens = tokenize(trimmed);
  const parser = new Parser(tokens);
  const statements = parser.parseProgram();
  const compiled: ICompiledMolang = { source: trimmed, statements, queries: [...parser.queries] };
  if (COMPILE_CACHE.size > 2048) COMPILE_CACHE.clear();
  COMPILE_CACHE.set(trimmed, compiled);
  return compiled;
}

/**
 * Evaluates a compiled Molang program against `context`.
 *
 * @returns Finite numeric result, or `undefined` if an unsupported function/query fails.
 */
export function evaluateCompiledMolang(compiled: ICompiledMolang, context: IMolangContext = {}): number | undefined {
  if (compiled.statements.length === 0) return 0;
  const temps = new Map<string, number>();
  const vars = new Map<string, number>();
  if (context.variables) {
    for (const [k, v] of Object.entries(context.variables)) vars.set(k.toLowerCase(), v);
  }
  const queries = new Map<string, number>();
  const animTime = context.animTime ?? 0;
  queries.set("anim_time", animTime);
  queries.set("life_time", context.lifeTime ?? animTime);
  queries.set("time_stamp", animTime);
  queries.set("modified_move_speed", 1);
  queries.set("ground_speed", 1);
  queries.set("modified_distance_moved", animTime * 4);
  if (context.queries) {
    for (const [k, v] of Object.entries(context.queries)) queries.set(k.toLowerCase(), v);
  }

  let steps = 0;
  const evalExpr = (expr: Expr): number => {
    if (++steps > MAX_STEPS) throw new Error("Molang expression exceeded step budget.");
    switch (expr.kind) {
      case "num":
        return expr.value;
      case "ref": {
        if (expr.scope === "t") return temps.get(expr.name) ?? 0;
        if (expr.scope === "v") return vars.get(expr.name) ?? 0;
        if (expr.scope === "q" || expr.scope === "c") return queries.get(expr.name) ?? 0;
        return 0;
      }
      case "unary": {
        const v = evalExpr(expr.arg);
        if (expr.op === "-") return -v;
        if (expr.op === "+") return v;
        return v === 0 ? 1 : 0;
      }
      case "binary": {
        if (expr.op === "&&") return evalExpr(expr.left) !== 0 && evalExpr(expr.right) !== 0 ? 1 : 0;
        if (expr.op === "||") return evalExpr(expr.left) !== 0 || evalExpr(expr.right) !== 0 ? 1 : 0;
        if (expr.op === "??") {
          // Molang ?? falls back only when a variable/query is undefined, preserving defined 0 values.
          if (expr.left.kind === "ref") {
            const { scope, name } = expr.left;
            const table = scope === "t" ? temps : scope === "v" ? vars : (scope === "q" || scope === "c") ? queries : undefined;
            if (table?.has(name)) return table.get(name)!;
            return evalExpr(expr.right);
          }
          const l = evalExpr(expr.left);
          return Number.isFinite(l) ? l : evalExpr(expr.right);
        }
        const l = evalExpr(expr.left);
        const r = evalExpr(expr.right);
        switch (expr.op) {
          case "+": return l + r;
          case "-": return l - r;
          case "*": return l * r;
          case "/": return r === 0 ? 0 : l / r;
          case "%": return r === 0 ? 0 : l % r;
          case "<": return l < r ? 1 : 0;
          case "<=": return l <= r ? 1 : 0;
          case ">": return l > r ? 1 : 0;
          case ">=": return l >= r ? 1 : 0;
          case "==": return Math.abs(l - r) < 1e-9 ? 1 : 0;
          case "!=": return Math.abs(l - r) >= 1e-9 ? 1 : 0;
          default: return 0;
        }
      }
      case "ternary":
        return evalExpr(expr.cond) !== 0 ? evalExpr(expr.then) : evalExpr(expr.else);
      case "call": {
        const fn = MATH_FNS[expr.fn];
        if (fn === undefined) {
          // Support query calls like `q.modified_move_speed()` as zero-arg query lookups.
          if (expr.fn.startsWith("q.") || expr.fn.startsWith("query.")) {
            const qName = expr.fn.slice(expr.fn.indexOf(".") + 1);
            return queries.get(qName) ?? 0;
          }
          throw new Error(`Unsupported Molang function "${expr.fn}".`);
        }
        const args = expr.args.map(evalExpr);
        const result = fn(...args);
        return Number.isFinite(result) ? result : 0;
      }
      case "assign": {
        const value = evalExpr(expr.value);
        if (expr.scope === "t") temps.set(expr.name, value);
        else vars.set(expr.name, value);
        return value;
      }
      case "return":
        return evalExpr(expr.value);
    }
  };

  try {
    let last = 0;
    for (const stmt of compiled.statements) {
      if (stmt.kind === "return") {
        const result = evalExpr(stmt.value);
        return Number.isFinite(result) ? result : undefined;
      }
      last = evalExpr(stmt);
    }
    return Number.isFinite(last) ? last : undefined;
  } catch {
    return undefined;
  }
}

/**
 * Parses and evaluates a Molang expression (or numeric literal) safely.
 *
 * @returns Finite numeric value, or `undefined` if parsing/evaluation fails.
 */
export function evaluateMolang(value: string | number | undefined, context: IMolangContext = {}, fallback = 0): number | undefined {
  if (value === undefined || value === "") return fallback;
  if (typeof value === "number") return Number.isFinite(value) ? value : undefined;
  const trimmed = value.trim();
  if (trimmed === "") return fallback;
  const plain = Number(trimmed.replace(/f$/i, ""));
  if (Number.isFinite(plain)) return plain;
  try {
    return evaluateCompiledMolang(compileMolang(trimmed), context);
  } catch {
    return undefined;
  }
}
