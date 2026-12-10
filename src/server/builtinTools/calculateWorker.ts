/**
 * @packageDocumentation
 * Worker thread that evaluates mathjs expressions off the LlamaForge main thread.
 *
 * The parent posts `{ id, expression }` or a test-only `{ id, delayMs }` and receives
 * `{ id, ok: true, result }` or `{ id, ok: false, error }`. A `{ ready: true }` message
 * is posted once mathjs has finished loading. Matrix, Unit, Complex, and BigNumber
 * results are formatted with `math.format`. Numbers and booleans stay as they are.
 */

import { all, create, type MathJsInstance } from "mathjs";

/** Expressions longer than this are rejected before mathjs sees them. */
const MAX_EXPRESSION_LENGTH = 1_000;

/** Matrices, ranges, and arrays with more elements than this are rejected. */
const MAX_RESULT_ELEMENTS = 10_000;

/** Formatted results longer than this are rejected. */
const MAX_FORMATTED_LENGTH = 100_000;

/** Upper bound on a test-only pre-evaluation delay, in milliseconds. */
const MAX_TEST_DELAY_MS = 60_000;

const EXPRESSION_LIMIT_MESSAGE = "Expression exceeds the 1,000 character limit.";
const SIZE_LIMIT_MESSAGE = "Calculation result exceeds the 10,000 element limit.";
const TEXT_LIMIT_MESSAGE = "Calculation result exceeds the 100,000 character limit.";

const MATRIX_FORMATS: ReadonlySet<string> = new Set(["dense", "sparse"]);

/**
 * Symbolic, parser-session, and documentation factories that are disabled inside
 * the calculator sandbox and never needed by `math.evaluate`, excluded from
 * `create(...)` to cut worker cold-start time.
 */
const EXCLUDED_MATHJS_FACTORIES: ReadonlySet<string> = new Set([
  "createSimplify",
  "createSimplifyCore",
  "createSimplifyConstant",
  "createResolve",
  "createDerivative",
  "createRationalize",
  "createLeafCount",
  "createHelp",
  "createHelpClass",
  "createChain",
  "createChainClass",
  "createReviver",
  "createParser",
  "createParserClass",
  "createSymbolicEqual",
  "createCreateUnit",
]);

if (!all) {
  throw new Error("mathjs factory map is unavailable.");
}

const filteredFactories = Object.fromEntries(
  Object.entries(all).filter(([key]) => !EXCLUDED_MATHJS_FACTORIES.has(key)),
);

const math: MathJsInstance = create(filteredFactories);

/** How long the next evaluation should wait. Armed only by the parent test seam. */
let nextDelayMs = 0;

/**
 * Reads a finite number from a mathjs scalar.
 *
 * @param value - Candidate numeric argument.
 * @returns The number, or `null` when the value is not a finite scalar.
 */
function toFiniteNumber(value: unknown): number | null {
  if (typeof value === "number") {
    return Number.isFinite(value) ? value : null;
  }
  if (math.isBigNumber(value)) {
    const numeric = value.toNumber();
    return Number.isFinite(numeric) ? numeric : null;
  }
  return null;
}

/**
 * Reads a non-negative integer dimension.
 *
 * @param value - Candidate dimension.
 * @returns The dimension, or `null` when it is not a safe count.
 */
function toCount(value: unknown): number | null {
  const numeric = toFiniteNumber(value);
  if (numeric === null || !Number.isInteger(numeric) || numeric < 0) {
    return null;
  }
  return numeric;
}

/**
 * Returns whether `value` names a mathjs matrix storage format.
 *
 * @param value - Argument that may be the trailing format string.
 * @returns `true` for `dense` or `sparse`.
 */
function isMatrixFormat(value: unknown): value is string {
  return typeof value === "string" && MATRIX_FORMATS.has(value);
}

/**
 * Drops a trailing matrix format argument.
 *
 * @param args - Arguments passed to a matrix factory.
 * @returns The arguments that describe the shape.
 */
function stripFormat(args: readonly unknown[]): readonly unknown[] {
  const last = args[args.length - 1];
  if (args.length > 0 && isMatrixFormat(last)) {
    return args.slice(0, -1);
  }
  return args;
}

/**
 * Rejects counts that are negative, non-finite, or above the element cap.
 *
 * @param count - Element count to test.
 * @throws When the count is not allowed.
 */
function assertElementCount(count: number): void {
  if (!Number.isFinite(count) || count < 0 || count > MAX_RESULT_ELEMENTS) {
    throw new Error(SIZE_LIMIT_MESSAGE);
  }
}

/**
 * Multiplies dimensions, stopping once the product exceeds the element cap.
 *
 * @param dimensions - Matrix dimensions.
 * @returns The product, or `Infinity` when a dimension is not a safe count.
 */
function productOfDimensions(dimensions: readonly number[]): number {
  if (dimensions.length === 0) {
    return 1;
  }
  let product = 1;
  for (const dimension of dimensions) {
    if (!Number.isInteger(dimension) || dimension < 0) {
      return Number.POSITIVE_INFINITY;
    }
    product *= dimension;
    if (!Number.isFinite(product) || product > MAX_RESULT_ELEMENTS) {
      return product;
    }
  }
  return product;
}

/**
 * Estimates how many values an exclusive numeric range contains.
 *
 * The count is arithmetic so `range(0, 1e9)` does not loop. A tiny epsilon keeps
 * exact multiples from rounding up an extra step.
 *
 * @param start - First value.
 * @param end - End value, excluded.
 * @param step - Distance between values.
 * @returns The element count, or `Infinity` when the range cannot be measured.
 */
function exclusiveRangeCount(start: number, end: number, step: number): number {
  if (!Number.isFinite(start) || !Number.isFinite(end) || !Number.isFinite(step) || step === 0) {
    return Number.POSITIVE_INFINITY;
  }
  const delta = end - start;
  if (delta === 0 || delta * step <= 0) {
    return 0;
  }
  const raw = Math.abs(delta) / Math.abs(step);
  if (!Number.isFinite(raw)) {
    return Number.POSITIVE_INFINITY;
  }
  return Math.max(0, Math.ceil(raw - 1e-9));
}

/**
 * Parses a mathjs range string such as `0:10` or `0:2:10`.
 *
 * @param input - Text passed to `range`.
 * @returns The numeric bounds, or `null` when the string is not a simple range.
 */
function parseRangeString(input: string): { start: number; end: number; step: number } | null {
  const parts = input.split(":");
  if (parts.length < 2 || parts.length > 3) {
    return null;
  }
  const numbers = parts.map((part) => Number(part.trim()));
  if (numbers.some((part) => !Number.isFinite(part))) {
    return null;
  }
  const start = numbers[0];
  const middle = numbers[1];
  const last = numbers[2];
  if (start === undefined || middle === undefined) {
    return null;
  }
  if (numbers.length === 2) {
    return { start, end: middle, step: 1 };
  }
  if (last === undefined) {
    return null;
  }
  return { start, end: last, step: middle };
}

/**
 * Rejects ranges whose result would exceed the element cap.
 *
 * Runs before the original `range` allocates. Unknown bounds are rejected as well,
 * because a range that cannot be measured is not safe to materialize.
 *
 * @param args - Arguments forwarded to mathjs `range`.
 * @throws When the range is larger than the cap or its size cannot be proven.
 */
function assertRangeAllowed(args: readonly unknown[]): void {
  let start: number | null;
  let end: number | null;
  let step = 1;
  let includeEnd = false;

  if (typeof args[0] === "string") {
    const parsed = parseRangeString(args[0]);
    if (!parsed) {
      throw new Error(SIZE_LIMIT_MESSAGE);
    }
    start = parsed.start;
    end = parsed.end;
    step = parsed.step;
    if (typeof args[1] === "boolean") {
      includeEnd = args[1];
    }
  } else {
    start = toFiniteNumber(args[0]);
    end = toFiniteNumber(args[1]);
    if (args.length >= 3 && typeof args[2] === "boolean") {
      includeEnd = args[2];
    } else if (args.length >= 3) {
      const parsedStep = toFiniteNumber(args[2]);
      if (parsedStep === null) {
        throw new Error(SIZE_LIMIT_MESSAGE);
      }
      step = parsedStep;
      if (typeof args[3] === "boolean") {
        includeEnd = args[3];
      }
    }
  }

  if (start === null || end === null) {
    throw new Error(SIZE_LIMIT_MESSAGE);
  }
  const count = exclusiveRangeCount(start, end, step) + (includeEnd ? 1 : 0);
  assertElementCount(count);
}

/**
 * Reads a list of numeric dimensions from an array or matrix.
 *
 * @param value - Shape argument passed to a matrix factory.
 * @returns The dimensions, or `null` when any entry is not a count.
 */
function numericDimensions(value: unknown): number[] | null {
  const list = math.isMatrix(value) ? value.toArray() : value;
  if (!Array.isArray(list)) {
    return null;
  }
  const dimensions: number[] = [];
  for (const entry of list) {
    const count = toCount(entry);
    if (count === null) {
      return null;
    }
    dimensions.push(count);
  }
  return dimensions;
}

/**
 * Rejects `zeros` / `ones` / `identity` shapes above the element cap.
 *
 * @param args - Factory arguments, including an optional trailing format string.
 * @param squareSingle - When true, a single numeric argument is an n-by-n matrix.
 * @throws When the shape is too large or cannot be read.
 */
function assertFactoryShape(args: readonly unknown[], squareSingle: boolean): void {
  const shapeArgs = stripFormat(args);
  if (shapeArgs.length === 0) {
    return;
  }
  const only = shapeArgs[0];
  if (squareSingle && shapeArgs.length === 1 && !Array.isArray(only) && !math.isMatrix(only)) {
    const side = toCount(only);
    if (side === null) {
      throw new Error(SIZE_LIMIT_MESSAGE);
    }
    assertElementCount(side * side);
    return;
  }
  if (shapeArgs.length === 1 && (Array.isArray(only) || math.isMatrix(only))) {
    const dimensions = numericDimensions(only);
    if (!dimensions) {
      throw new Error(SIZE_LIMIT_MESSAGE);
    }
    assertElementCount(productOfDimensions(dimensions));
    return;
  }
  const dimensions: number[] = [];
  for (const arg of shapeArgs) {
    const count = toCount(arg);
    if (count === null) {
      throw new Error(SIZE_LIMIT_MESSAGE);
    }
    dimensions.push(count);
  }
  assertElementCount(productOfDimensions(dimensions));
}

/**
 * Rejects `random` / `randomInt` calls that ask for a matrix above the cap.
 *
 * Scalar calls such as `random(1, 6)` are left alone. Only a leading size
 * array or matrix is treated as an allocation.
 *
 * @param args - Arguments forwarded to the random factory.
 * @throws When the requested matrix is too large or its size cannot be read.
 */
function assertRandomAllowed(args: readonly unknown[]): void {
  const first = args[0];
  if (!Array.isArray(first) && !math.isMatrix(first)) {
    return;
  }
  const dimensions = numericDimensions(first);
  if (!dimensions) {
    throw new Error(SIZE_LIMIT_MESSAGE);
  }
  assertElementCount(productOfDimensions(dimensions));
}

/**
 * Describes the shape of a matrix, array, or scalar already in memory.
 *
 * @param value - Value whose shape is needed before another allocation.
 * @returns Dimensions, an empty list for a scalar, or `null` when unknown.
 */
function collectionShape(value: unknown): number[] | null {
  if (math.isMatrix(value)) {
    return value.size();
  }
  if (Array.isArray(value)) {
    return nestedArrayShape(value);
  }
  if (typeof value === "number" || math.isBigNumber(value) || typeof value === "boolean") {
    return [];
  }
  return null;
}

/**
 * Measures a nested JavaScript array's bounding shape across all children.
 *
 * Inspects every child so ragged arrays such as `[[1], [1..10000]]` cannot hide
 * oversized rows behind a short first element.
 *
 * @param value - Array to measure.
 * @param depth - Current recursion depth.
 * @returns Outer length followed by the maximum child dimensions.
 */
function nestedArrayShape(value: readonly unknown[], depth = 0): number[] {
  if (depth > 32) {
    return [MAX_RESULT_ELEMENTS + 1];
  }
  if (value.length === 0) {
    return [0];
  }
  let hasNested = false;
  let maxTail: number[] = [];
  for (const entry of value) {
    if (!Array.isArray(entry)) continue;
    hasNested = true;
    const childShape = nestedArrayShape(entry, depth + 1);
    const dims = Math.max(maxTail.length, childShape.length);
    const merged: number[] = [];
    for (let i = 0; i < dims; i++) {
      merged.push(Math.max(maxTail[i] ?? 0, childShape[i] ?? 0));
    }
    maxTail = merged;
  }
  return hasNested ? [value.length, ...maxTail] : [value.length];
}

/**
 * Counts elements already stored in a collection by walking every child.
 *
 * @param value - Matrix, array, or scalar.
 * @returns The element count, or `null` when the value is not a collection or scalar.
 */
function elementCountOf(value: unknown): number | null {
  if (math.isMatrix(value)) {
    return productOfDimensions(value.size());
  }
  if (Array.isArray(value)) {
    return countValueElements(value, 0);
  }
  if (typeof value === "number" || math.isBigNumber(value) || typeof value === "boolean") {
    return 1;
  }
  return null;
}

/**
 * Rejects `resize` and `reshape` targets above the element cap.
 *
 * @param args - Arguments whose second entry is the new size.
 * @throws When the new size is too large or cannot be read.
 */
function assertResizeAllowed(args: readonly unknown[]): void {
  const dimensions = numericDimensions(args[1]);
  if (!dimensions) {
    throw new Error(SIZE_LIMIT_MESSAGE);
  }
  assertElementCount(productOfDimensions(dimensions));
}

/**
 * Rejects a diagonal matrix that would be larger than the element cap.
 *
 * A vector of length n becomes an n-by-n matrix. A matrix input only reads a diagonal.
 *
 * @param args - Arguments forwarded to `diag`.
 * @throws When the resulting matrix would be too large.
 */
function assertDiagAllowed(args: readonly unknown[]): void {
  const shape = collectionShape(args[0]);
  if (!shape) {
    throw new Error(SIZE_LIMIT_MESSAGE);
  }
  let shift = 0;
  const second = args[1];
  if (args.length >= 2 && !isMatrixFormat(second)) {
    const parsed = toFiniteNumber(second);
    if (parsed === null) {
      throw new Error(SIZE_LIMIT_MESSAGE);
    }
    shift = Math.abs(parsed);
  }
  if (shape.length <= 1) {
    const length = shape.length === 0 ? 1 : (shape[0] ?? 0);
    assertElementCount((length + shift) * (length + shift));
    return;
  }
  const longest = shape.reduce((max, dimension) => Math.max(max, dimension), 0);
  assertElementCount(longest + shift);
}

/**
 * Rejects a Kronecker product whose element count is the product of the inputs.
 *
 * @param args - The two collections to multiply.
 * @throws When either side cannot be measured or the product is too large.
 */
function assertKronAllowed(args: readonly unknown[]): void {
  const left = elementCountOf(args[0]);
  const right = elementCountOf(args[1]);
  if (left === null || right === null) {
    throw new Error(SIZE_LIMIT_MESSAGE);
  }
  assertElementCount(left * right);
}

/**
 * Calls a mathjs function captured before the sandbox overrides were installed.
 *
 * @param original - Bound original implementation.
 * @param args - Arguments the guarded wrapper received.
 * @returns The original function's return value.
 */
function applyOriginal(
  original: (...args: unknown[]) => unknown,
  args: readonly unknown[],
): unknown {
  return original(...args);
}

/**
 * Binds a mathjs function so later `import` overrides do not replace the copy.
 *
 * @param fn - Function taken from the mathjs instance before overrides.
 * @returns A function that still calls the original implementation.
 * @throws When `fn` is not a function.
 */
function bindOriginal(fn: unknown): (...args: unknown[]) => unknown {
  if (typeof fn !== "function") {
    throw new Error("mathjs function is unavailable.");
  }
  const bound: unknown = fn.bind(math);
  if (typeof bound !== "function") {
    throw new Error("mathjs function is unavailable.");
  }
  return (...args: unknown[]) => (bound as (...args: unknown[]) => unknown)(...args);
}

/**
 * Rejects a Cartesian product whose pair count exceeds the element cap.
 *
 * @param args - Two sets/arrays passed to `setCartesian`.
 * @throws When either input cannot be measured or the output exceeds the cap.
 */
function assertSetCartesianAllowed(args: readonly unknown[]): void {
  const left = elementCountOf(args[0]);
  const right = elementCountOf(args[1]);
  if (left === null || right === null) {
    throw new Error(SIZE_LIMIT_MESSAGE);
  }
  assertElementCount(left * right * 2);
}

/**
 * Rejects a `concat` whose combined element count exceeds the element cap.
 *
 * @param args - Matrices/arrays plus optional trailing dimension.
 * @throws When the combined elements exceed the cap.
 */
function assertConcatAllowed(args: readonly unknown[]): void {
  let total = 0;
  for (const arg of args) {
    const count = elementCountOf(arg);
    if (count === null) continue;
    total += count;
    if (total > MAX_RESULT_ELEMENTS) {
      throw new Error(SIZE_LIMIT_MESSAGE);
    }
  }
}

/**
 * Rejects `flatten` calls whose input exceeds the element cap.
 *
 * @param args - Arguments forwarded to `flatten`.
 * @throws When the collection exceeds the cap.
 */
function assertFlattenAllowed(args: readonly unknown[]): void {
  const count = elementCountOf(args[0]);
  if (count !== null) {
    assertElementCount(count);
  }
}

/**
 * Rejects `subset` calls that would auto-resize a matrix/array beyond the element cap.
 *
 * @param args - Arguments forwarded to `subset(value, index, replacement?)`.
 * @throws When an index requests dimensions above the element cap.
 */
function assertSubsetAllowed(args: readonly unknown[]): void {
  const targetShape = collectionShape(args[0]) ?? [];
  const indexArg = args[1];
  if (
    indexArg &&
    typeof indexArg === "object" &&
    "max" in indexArg &&
    typeof (indexArg as { max?: unknown }).max === "function"
  ) {
    const maxIndices = (indexArg as { max: () => unknown }).max();
    if (Array.isArray(maxIndices)) {
      const dims: number[] = [];
      const dimCount = Math.max(targetShape.length, maxIndices.length);
      for (let i = 0; i < dimCount; i++) {
        const existingDim = targetShape[i] ?? 0;
        const maxIdx = toFiniteNumber(maxIndices[i]);
        if (maxIdx !== null) {
          if (maxIdx < 0 || maxIdx > MAX_RESULT_ELEMENTS) {
            throw new Error(SIZE_LIMIT_MESSAGE);
          }
          dims.push(Math.max(existingDim, Math.floor(maxIdx) + 1));
        } else {
          dims.push(Math.max(1, existingDim));
        }
      }
      assertElementCount(productOfDimensions(dims));
    }
  }
}

/**
 * Creates a stub function that throws a disabled-function error.
 *
 * @param name - Mathjs function name.
 * @returns Throwing stub.
 */
function disabledMathFunction(name: string): () => never {
  return () => {
    throw new Error(`Function ${name} is disabled`);
  };
}

/**
 * Returns the tensor shape of an operand, treating non-array/non-matrix values
 * (numbers, BigNumbers, Complex, Units, Fractions) as 0-D scalars (`[]`).
 *
 * @param value - Operand passed to an arithmetic function.
 * @returns Dimensions of the collection, or `[]` for scalar values.
 */
function operandShape(value: unknown): number[] {
  if (math.isMatrix(value)) {
    return value.size();
  }
  if (Array.isArray(value)) {
    return nestedArrayShape(value);
  }
  return [];
}

/**
 * Computes an upper-bound broadcasted shape for two elementwise operands.
 *
 * @param left - Shape of the first operand.
 * @param right - Shape of the second operand.
 * @returns Resulting broadcasted dimensions.
 */
function broadcastShape(left: readonly number[], right: readonly number[]): number[] {
  const ndim = Math.max(left.length, right.length);
  const out: number[] = [];
  for (let i = 0; i < ndim; i++) {
    const lDim = left[left.length - ndim + i] ?? 1;
    const rDim = right[right.length - ndim + i] ?? 1;
    out.push(Math.max(lDim, rDim));
  }
  return out;
}

/**
 * Fast-path check for primitive scalar operands that can never have matrix or array dimensions.
 *
 * @param value - Operand passed to an arithmetic wrapper.
 * @returns `true` for JS primitives (`number`, `bigint`, `boolean`, `string`).
 */
function isPrimitiveScalar(value: unknown): boolean {
  const t = typeof value;
  return t === "number" || t === "bigint" || t === "boolean" || t === "string";
}

/**
 * Rejects elementwise broadcasting operations (`add`, `subtract`, `dotMultiply`,
 * `dotDivide`, `dotPow`) whose broadcasted result would exceed the element cap.
 *
 * @param args - Operands passed to the elementwise mathjs function.
 * @throws When the broadcasted output exceeds {@link MAX_RESULT_ELEMENTS}.
 */
function assertBroadcastAllowed(args: readonly unknown[]): void {
  let allScalar = true;
  for (let i = 0; i < args.length; i++) {
    if (!isPrimitiveScalar(args[i])) {
      allScalar = false;
      break;
    }
  }
  if (allScalar) return;
  let shape: number[] = [];
  for (const arg of args) {
    shape = broadcastShape(shape, operandShape(arg));
    if (shape.length > 0) {
      assertElementCount(productOfDimensions(shape));
    }
  }
}

/**
 * Computes the output shape of multiplying two tensors (`left * right`) in mathjs.
 *
 * @param left - Dimensions of the left operand.
 * @param right - Dimensions of the right operand.
 * @returns Output dimensions (or an upper-bound shape when ranks are unusual).
 */
function multiplyPairShape(left: readonly number[], right: readonly number[]): number[] {
  if (left.length === 0) return [...right];
  if (right.length === 0) return [...left];
  if (left.length === 1 && right.length === 1) {
    return [];
  }
  if (left.length === 2 && right.length === 2) {
    return [left[0] ?? 0, right[1] ?? 0];
  }
  if (left.length === 2 && right.length === 1) {
    return [left[0] ?? 0];
  }
  if (left.length === 1 && right.length === 2) {
    return [right[1] ?? 0];
  }
  return broadcastShape(left, right);
}

/**
 * Rejects `multiply` calls whose matrix product (such as outer product
 * `ones(10000, 1) * ones(1, 10000)`) would exceed the element cap.
 *
 * @param args - Operands forwarded to mathjs `multiply`.
 * @throws When any intermediate or final product exceeds {@link MAX_RESULT_ELEMENTS}.
 */
function assertMultiplyAllowed(args: readonly unknown[]): void {
  if (args.length === 0) return;
  let allScalar = true;
  for (let i = 0; i < args.length; i++) {
    if (!isPrimitiveScalar(args[i])) {
      allScalar = false;
      break;
    }
  }
  if (allScalar) return;
  let currentShape = operandShape(args[0]);
  if (currentShape.length > 0) {
    assertElementCount(productOfDimensions(currentShape));
  }
  for (let i = 1; i < args.length; i++) {
    const nextShape = operandShape(args[i]);
    if (nextShape.length > 0) {
      assertElementCount(productOfDimensions(nextShape));
    }
    currentShape = multiplyPairShape(currentShape, nextShape);
    if (currentShape.length > 0) {
      assertElementCount(productOfDimensions(currentShape));
    }
  }
}

/**
 * Rejects `divide` calls whose matrix division (`A * pinv(B)`) could produce
 * a matrix larger than the element cap.
 *
 * @param args - Two operands forwarded to mathjs `divide`.
 * @throws When the matrix division result would exceed {@link MAX_RESULT_ELEMENTS}.
 */
function assertDivideAllowed(args: readonly unknown[]): void {
  if (isPrimitiveScalar(args[0]) && isPrimitiveScalar(args[1])) return;
  const left = operandShape(args[0]);
  const right = operandShape(args[1]);
  if (left.length > 0) {
    assertElementCount(productOfDimensions(left));
  }
  if (right.length > 0) {
    assertElementCount(productOfDimensions(right));
  }
  if (left.length === 2 && right.length === 2) {
    // A (m x k) / B (n x k) = A * pinv(B) (m x n)
    assertElementCount(productOfDimensions([left[0] ?? 0, right[0] ?? 0]));
  } else if (left.length > 0 && right.length > 0) {
    assertElementCount(productOfDimensions(broadcastShape(left, right)));
  }
}

/**
 * Rejects `pow` calls that would allocate an oversized matrix or enormous bigint.
 *
 * @param args - Base and exponent forwarded to mathjs `pow`.
 * @throws When the output shape or bigint size would exceed limits.
 */
function assertPowAllowed(args: readonly unknown[]): void {
  assertBroadcastAllowed(args);
  const base = args[0];
  const exp = args[1];
  if (typeof base === "bigint" && base !== 0n && base !== 1n && base !== -1n) {
    const expNum = typeof exp === "bigint" ? Number(exp) : toFiniteNumber(exp);
    if (expNum === null || !Number.isFinite(expNum) || expNum > MAX_FORMATTED_LENGTH) {
      throw new Error(TEXT_LIMIT_MESSAGE);
    }
  }
}

const originalEvaluate = bindOriginal(math.evaluate);
const originalRange = bindOriginal(math.range);
const originalZeros = bindOriginal(math.zeros);
const originalOnes = bindOriginal(math.ones);
const originalIdentity = bindOriginal(math.identity);
const originalRandom = bindOriginal(math.random);
const originalRandomInt = bindOriginal(math.randomInt);
const originalResize = bindOriginal(math.resize);
const originalReshape = bindOriginal(math.reshape);
const originalDiag = bindOriginal(math.diag);
const originalKron = bindOriginal(math.kron);
const originalSetCartesian = bindOriginal(math.setCartesian);
const originalConcat = bindOriginal(math.concat);
const originalSubset = bindOriginal(math.subset);
const originalFlatten = bindOriginal(math.flatten);
const originalMultiply = bindOriginal(math.multiply);
const originalDivide = bindOriginal(math.divide);
const originalAdd = bindOriginal(math.add);
const originalSubtract = bindOriginal(math.subtract);
const originalPow = bindOriginal(math.pow);
const originalDotMultiply = bindOriginal(math.dotMultiply);
const originalDotDivide = bindOriginal(math.dotDivide);
const originalDotPow = bindOriginal(math.dotPow);

math.import(
  {
    import: disabledMathFunction("import"),
    createUnit: disabledMathFunction("createUnit"),
    config: disabledMathFunction("config"),
    create: disabledMathFunction("create"),
    evaluate: disabledMathFunction("evaluate"),
    parse: disabledMathFunction("parse"),
    compile: disabledMathFunction("compile"),
    chain: disabledMathFunction("chain"),
    resolve: disabledMathFunction("resolve"),
    simplify: disabledMathFunction("simplify"),
    derivative: disabledMathFunction("derivative"),
    rationalize: disabledMathFunction("rationalize"),
    reviver: disabledMathFunction("reviver"),
    range: (...args: unknown[]) => {
      assertRangeAllowed(args);
      return applyOriginal(originalRange, args);
    },
    zeros: (...args: unknown[]) => {
      assertFactoryShape(args, false);
      return applyOriginal(originalZeros, args);
    },
    ones: (...args: unknown[]) => {
      assertFactoryShape(args, false);
      return applyOriginal(originalOnes, args);
    },
    identity: (...args: unknown[]) => {
      assertFactoryShape(args, true);
      return applyOriginal(originalIdentity, args);
    },
    random: (...args: unknown[]) => {
      assertRandomAllowed(args);
      return applyOriginal(originalRandom, args);
    },
    randomInt: (...args: unknown[]) => {
      assertRandomAllowed(args);
      return applyOriginal(originalRandomInt, args);
    },
    resize: (...args: unknown[]) => {
      assertResizeAllowed(args);
      return applyOriginal(originalResize, args);
    },
    reshape: (...args: unknown[]) => {
      assertResizeAllowed(args);
      return applyOriginal(originalReshape, args);
    },
    diag: (...args: unknown[]) => {
      assertDiagAllowed(args);
      return applyOriginal(originalDiag, args);
    },
    kron: (...args: unknown[]) => {
      assertKronAllowed(args);
      return applyOriginal(originalKron, args);
    },
    setCartesian: (...args: unknown[]) => {
      assertSetCartesianAllowed(args);
      return applyOriginal(originalSetCartesian, args);
    },
    concat: (...args: unknown[]) => {
      assertConcatAllowed(args);
      return applyOriginal(originalConcat, args);
    },
    subset: (...args: unknown[]) => {
      assertSubsetAllowed(args);
      return applyOriginal(originalSubset, args);
    },
    flatten: (...args: unknown[]) => {
      assertFlattenAllowed(args);
      return applyOriginal(originalFlatten, args);
    },
    multiply: (...args: unknown[]) => {
      assertMultiplyAllowed(args);
      return applyOriginal(originalMultiply, args);
    },
    divide: (...args: unknown[]) => {
      assertDivideAllowed(args);
      return applyOriginal(originalDivide, args);
    },
    add: (...args: unknown[]) => {
      assertBroadcastAllowed(args);
      return applyOriginal(originalAdd, args);
    },
    subtract: (...args: unknown[]) => {
      assertBroadcastAllowed(args);
      return applyOriginal(originalSubtract, args);
    },
    pow: (...args: unknown[]) => {
      assertPowAllowed(args);
      return applyOriginal(originalPow, args);
    },
    dotMultiply: (...args: unknown[]) => {
      assertBroadcastAllowed(args);
      return applyOriginal(originalDotMultiply, args);
    },
    dotDivide: (...args: unknown[]) => {
      assertBroadcastAllowed(args);
      return applyOriginal(originalDotDivide, args);
    },
    dotPow: (...args: unknown[]) => {
      assertBroadcastAllowed(args);
      return applyOriginal(originalDotPow, args);
    },
  },
  { override: true },
);

/**
 * Counts elements in a value, stopping once the cap is passed.
 *
 * @param value - Result or nested child to measure.
 * @param depth - Current nesting depth.
 * @returns An element count. Values above the cap are returned as-is so the caller can reject them.
 */
function countValueElements(value: unknown, depth: number): number {
  if (depth > 32) {
    return MAX_RESULT_ELEMENTS + 1;
  }
  if (math.isMatrix(value)) {
    return productOfDimensions(value.size());
  }
  if (Array.isArray(value)) {
    let total = 0;
    for (const entry of value) {
      total += countValueElements(entry, depth + 1);
      if (total > MAX_RESULT_ELEMENTS) {
        return total;
      }
    }
    return total;
  }
  return 1;
}

/**
 * Rejects text results that are larger than the formatted-string cap.
 *
 * @param value - Text to return to the parent.
 * @returns The same text when it fits.
 * @throws When the text is longer than 100,000 characters.
 */
function guardText(value: string): string {
  if (value.length > MAX_FORMATTED_LENGTH) {
    throw new Error(TEXT_LIMIT_MESSAGE);
  }
  return value;
}

/**
 * Converts a mathjs result into a structured-clone value the parent can JSON-encode.
 *
 * Numbers and booleans are preserved. Matrices and other mathjs objects become text
 * from `math.format`.
 *
 * @param value - Raw `math.evaluate` result.
 * @param depth - Current nesting depth for arrays.
 * @returns A JSON-safe value.
 * @throws When the value exceeds the element or text cap.
 */
function toJsonSafe(value: unknown, depth: number): unknown {
  if (depth > 32) {
    throw new Error(SIZE_LIMIT_MESSAGE);
  }
  if (value == null || typeof value === "boolean" || typeof value === "number") {
    return value;
  }
  if (typeof value === "string") {
    return guardText(value);
  }
  if (typeof value === "bigint") {
    return guardText(value.toString());
  }
  if (math.isMatrix(value)) {
    assertElementCount(productOfDimensions(value.size()));
    return guardText(math.format(value));
  }
  if (Array.isArray(value)) {
    assertElementCount(countValueElements(value, depth));
    return value.map((entry) => toJsonSafe(entry, depth + 1));
  }
  return guardText(math.format(value));
}

/**
 * Reads a message for the parent thread.
 *
 * @param error - Failure thrown while evaluating.
 * @returns A short message safe to show in the tool result.
 */
function errorText(error: unknown): string {
  if (error instanceof Error && error.message.trim().length > 0) {
    return error.message;
  }
  return "Calculation failed.";
}

/**
 * Parent request accepted by this worker.
 */
type IncomingMessage =
  | { type: "evaluate"; id: number; expression: string }
  | { type: "delay"; id: number; delayMs: number };

/**
 * Parses a parent message.
 *
 * @param data - Structured-cloned `postMessage` payload.
 * @returns The request, or `null` when the payload is not a calculation message.
 */
function readIncoming(data: unknown): IncomingMessage | null {
  if (typeof data !== "object" || data === null) {
    return null;
  }
  const record = data as Record<string, unknown>;
  const id = record["id"];
  if (typeof id !== "number" || !Number.isFinite(id)) {
    return null;
  }
  if (typeof record["delayMs"] === "number") {
    return { type: "delay", id, delayMs: record["delayMs"] };
  }
  if (typeof record["expression"] === "string") {
    return { type: "evaluate", id, expression: record["expression"] };
  }
  return null;
}

/**
 * Evaluates one parent request and posts the result.
 *
 * @param data - Message received from the parent thread.
 * @returns Nothing. The response is posted back to the parent.
 */
async function handleMessage(data: unknown): Promise<void> {
  const message = readIncoming(data);
  if (!message) {
    return;
  }
  try {
    if (message.type === "delay") {
      if (
        !Number.isFinite(message.delayMs) ||
        message.delayMs < 0 ||
        message.delayMs > MAX_TEST_DELAY_MS
      ) {
        postMessage({ id: message.id, ok: false, error: "Invalid calculate worker delay." });
        return;
      }
      nextDelayMs = message.delayMs;
      postMessage({ id: message.id, ok: true, result: null });
      return;
    }
    if (message.expression.length > MAX_EXPRESSION_LENGTH) {
      postMessage({ id: message.id, ok: false, error: EXPRESSION_LIMIT_MESSAGE });
      return;
    }
    const delayMs = nextDelayMs;
    nextDelayMs = 0;
    if (delayMs > 0) {
      await Bun.sleep(delayMs);
    }
    const raw: unknown = originalEvaluate(message.expression);
    postMessage({ id: message.id, ok: true, result: toJsonSafe(raw, 0) });
  } catch (error: unknown) {
    postMessage({ id: message.id, ok: false, error: errorText(error) });
  }
}

addEventListener("message", (event: MessageEvent) => {
  void handleMessage(event.data);
});

postMessage({ ready: true });
