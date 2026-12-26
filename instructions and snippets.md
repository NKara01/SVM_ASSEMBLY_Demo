# MIPS + RBF SVM: environment setup and compiler field guide

This file is a lab manual, not the solution. You write the SVM and the compiler; the
snippets below are tested starting points, ABI rules, and gotchas.

MARS 4.5 has already been downloaded to `tools/Mars.jar` and verified on this machine
(Apple Silicon macOS, Java 17).

---

## 0. Decide what "compiler" means before you start

There are three different projects people call "making a compiler":

1. **Assembler** (MIPS source -> machine code). MARS already does this. You do not
   need to write one to run assembly.

2. **Model compiler** (a model description/DSL -> MIPS assembly). This is the
   highest-leverage project for an SVM. Recommended first.

3. **General-purpose compiler** (a small language -> MIPS). A real but larger
   project: lexer, parser, type checker, IR, register allocation, codegen.
4. **Self-hosted compiler written in MIPS**. Do not start here.

Recommended path:

```
hand-written MIPS runtime  ->  model compiler  ->  small expression DSL  ->  optimizer
```

Also decide **inference vs training** now:

- **Training in Python, inference in MIPS** is the sane v1. Train with scikit-learn,
  export support vectors and coefficients, compile/assemble them, run predictions
  in MIPS.
- **Training in MIPS** (SMO) is roughly an order of magnitude harder than inference.
  Do it later, if at all. The math section below tells you what it requires.

Use **double precision** in MARS. MARS 4.5 supports `l.d`, `add.d`, `sqrt.d`,
`c.le.d`, `cvt.d.w`, `round.w.d`, etc. (verified). This matters for the exponential
and for the kernel sum.

---

## 1. Environment setup

### 1.1 Run MARS

GUI:

```sh
java -jar tools/Mars.jar
```

Command line:

```sh
# assemble and run, starting at the global label main
java -jar tools/Mars.jar nc sm asm/hello.asm

# assemble only; exit code 1 on assembly error
java -jar tools/Mars.jar a nc ae1 asm/hello.asm

# run; send MARS messages to stderr, exit 1 on simulation error
java -jar tools/Mars.jar nc me se1 sm asm/hello.asm

# also print the executed-instruction count (useful for benchmarking)
java -jar tools/Mars.jar nc me se1 ic sm asm/hello.asm
```

Useful flags: `nc` (no copyright), `sm` (start at `main`), `a` (assemble only),
`ae1`/`se1` (nonzero exit on assemble/simulation error), `me` (messages to stderr),
`ic` (instruction count), `dump` (write memory to a file), `db` (enable delayed
branching; leave it off unless you deliberately want it).

In the GUI: open the file, `F3` to assemble, `F5` to run. Check
`Settings > Delayed Branching` is off and pseudo-instructions are permitted.

macOS note: MARS is a legacy Java app. If the GUI is tiny or blurry, try:

```sh
java -Dsun.java2d.uiScale=1.5 -jar tools/Mars.jar
```

### 1.2 Suggested layout

```text
SVM_ASSEMBLY/
  tools/Mars.jar
  asm/            hand-written runtime and test programs
  compiler/       Python compiler
  model/          JSON model files, training/export scripts
  build/          generated .asm
  tests/          golden files and differential tests
  Makefile
```

### 1.3 Smoke test

Save as `asm/hello.asm`:

```asm
.data
.align 3
a:  .double 3.5
b:  .double 4.25
nl: .asciiz "\n"

.text
.globl main
main:
    l.d  $f0, a
    l.d  $f2, b
    add.d $f12, $f0, $f2
    li   $v0, 3
    syscall
    la   $a0, nl
    li   $v0, 4
    syscall
    li   $v0, 10
    syscall
```

```sh
java -jar tools/Mars.jar nc sm asm/hello.asm
# 7.75
```

If that prints `7.75`, the environment is ready.

### 1.4 Optional "real" toolchain

MARS is enough for this project. If you want to inspect a real ELF toolchain:

```sh
brew install mips-linux-gnu-binutils
mips-linux-gnu-as -mips32 -o prog.o prog.s
mips-linux-gnu-objdump -d prog.o
```

Caveat: this assembles to Linux/MIPS ELF; MARS runs its own assembly format, not
ELF. Running Linux MIPS binaries under QEMU on macOS is not a pleasant first
project. Use MARS for execution; use binutils only for inspection/learning.

---

## 2. MIPS survival guide for this SVM

### 2.1 Memory map (MARS defaults)

| Region | Typical address |
|---|---|
| `.text` | `0x00400000` |
| `.data` | `0x10010000` |
| stack (`$sp`) | starts near `0x7fffeffc`, grows down |

### 2.2 Registers

| Register | Conventional use |
|---|---|
| `$zero` | constant 0 |
| `$v0`, `$v1` | syscall number / return value |
| `$a0`-`$a3` | integer arguments |
| `$t0`-`$t9` | caller-saved temporaries |
| `$s0`-`$s7` | callee-saved; use for loop state across calls |
| `$sp` | stack pointer |
| `$ra` | return address |
| `$at` | assembler temporary; don't use |
| `$f0`-`$f31` | floating-point registers |

Floating point:

- `$f0`/`$f1` is a **double pair**; `$f2`/`$f3` is the next pair, etc.
- Use **even-numbered** registers for doubles.
- `$f12`/`$f13` is the first double argument and is what syscall 3 prints.
- `$f0`/`$f1` is the double return register.
- Our convention: `$f0`-`$f18` caller-saved, `$f20`-`$f30` (even) callee-saved.
- `$f12`, `$f14`, `$f16`, `$f18` are the double argument registers.

### 2.3 Data directives

```asm
.data
.align 3              # 2^3 = 8-byte alignment, required before .double
gamma:  .double 0.5
bias:   .double -1.25
n_sv:   .word 3
dim:    .word 2
sv:
    .double 1.0, 2.0
    .double 3.0, 4.0
coef:
    .double 0.7, -0.2
msg:    .asciiz "RESULT "
```

Indexing a `double` array: byte offset is `index * 8`. Row `i` of a
`dim`-dimensional support-vector array is at byte offset `i * dim * 8`.

### 2.4 Instructions you will actually use

```asm
# integer
li   $t0, 42
la   $t0, label
lw   $t0, 0($a0)
sw   $t0, 0($a0)
addiu $sp, $sp, -32
mul  $t2, $s2, $s1
sll  $t1, $t0, 3

# floating point
l.d   $f0, 0($a0)
s.d   $f0, 0($a0)
lwc1  $f0, 0($a0)       # single
swc1  $f0, 0($a0)       # single
mov.d $f2, $f0
neg.d $f2, $f0
abs.d $f2, $f0
add.d $f4, $f0, $f2
sub.d $f4, $f0, $f2
mul.d $f4, $f0, $f2
div.d $f4, $f0, $f2
sqrt.d $f4, $f0
cvt.d.w $f2, $f2        # integer in f2 -> double in f2
cvt.w.d $f2, $f0        # double -> int, truncates toward zero
round.w.d $f2, $f0      # double -> int, round to nearest
mfc1  $t0, $f2          # FP register low word -> GPR
mtc1  $t0, $f2          # GPR -> FP register low word

# comparisons: c.<cond>.d fs, ft then bc1t/bc1f
c.lt.d $f0, $f2
bc1t   label
c.le.d $f0, $f2
bc1f   label
```

**MARS trap:** `li.s` and `li.d` do **not** exist in MARS 4.5 (verified). Load
float/double constants from `.data` labels, or build them with `mtc1`/`cvt.d.w`.
For a constant pool, emit labels and use `l.d`.

### 2.5 Syscalls

| `$v0` | Service | Argument | Result |
|---|---|---|---|
| 1 | print int | `$a0` | |
| 2 | print float | `$f12` | |
| 3 | print double | `$f12`/`$f13` | |
| 4 | print string | `$a0` | |
| 5 | read int | | `$v0` |
| 6 | read float | | `$f0` |
| 7 | read double | | `$f0`/`$f1` |
| 8 | read string | `$a0` buffer, `$a1` length | |
| 9 | sbrk | `$a0` bytes | `$v0` address |
| 10 | exit | | |
| 11 | print char | `$a0` | |
| 12 | read char | | `$v0` |
| 13 | open | `$a0` path, `$a1` flags, `$a2` mode | `$v0` fd |
| 14 | read | `$a0` fd, `$a1` buf, `$a2` count | `$v0` count |
| 15 | write | `$a0` fd, `$a1` buf, `$a2` count | `$v0` count |
| 16 | close | `$a0` fd | |
| 17 | exit2 | `$a0` code | |

For test output, print a sentinel string then the double:

```asm
la  $a0, msg      # msg: .asciiz "RESULT "
li  $v0, 4
syscall
mov.d $f12, $f0
li  $v0, 3
syscall
```

### 2.6 ABI for this project

Keep it simple and consistent:

- Integer args: `$a0`-`$a3`; integer return: `$v0`.
- Double args: `$f12`, `$f14`, `$f16`, `$f18`; double return: `$f0`.
- Callee must preserve `$s0`-`$s7`, `$ra`, `$sp`, and any even `$f20`-`$f30`
  double registers it uses.
- `$t0`-`$t9` and `$f0`-`$f18` are clobbered by calls.
- Keep `$sp` 8-byte aligned at every call.

Function template:

```asm
# double f(double x, int n)
# $f12 = x, $a0 = n, returns $f0
f:
    addiu $sp, $sp, -40
    sw    $ra, 0($sp)
    sw    $s0, 8($sp)
    sw    $s1, 12($sp)
    s.d   $f20, 16($sp)      # if you use f20
    # ... body ...
    l.d   $f20, 16($sp)
    lw    $s1, 12($sp)
    lw    $s0, 8($sp)
    lw    $ra, 0($sp)
    addiu $sp, $sp, 40
    jr    $ra
```

Frame sizes and offsets must stay multiples of 8 for `.d` accesses.

**Stack alignment trap:** MARS starts `$sp` at `0x7fffeffc`, which is `4 mod 8`,
not 8-byte aligned. If you store a double at `8($sp)`, you get
`address not aligned on doubleword boundary`. Align once at the top of `main`:

```asm
main:
    li  $t0, -8
    and $sp, $sp, $t0       # round sp down to a multiple of 8
    addiu $sp, $sp, -64     # frame size stays a multiple of 8
```

Then every callee that uses an 8-multiple frame stays aligned. Do not use
`andi $sp, $sp, 0xfff8`; `andi` zero-extends and destroys the high address bits.

### 2.7 MARS gotchas checklist

- `li.s` / `li.d` are not recognized; use a constant pool.
- Doubles use even/odd register pairs; never use an odd register as a double base.
- `l.d`/`s.d` addresses must be 8-byte aligned. MARS starts `$sp` at
  `0x7fffeffc` (4 mod 8); align it in `main` before using stack doubles.
- `cvt.w.d` truncates; `round.w.d` rounds to nearest.
- Integer `beq`/`bne` do not compare doubles; use `c.*.d` + `bc1t`/`bc1f`.
- MARS delayed branching is off by default; don't write delay-slot code unless
  you enable it.
- `jal` overwrites `$ra`; save it in any function that calls another function.
- Syscalls may clobber caller-saved registers; don't rely on `$t`/`$f0`-`$f18`
  surviving a syscall if you care about them.
- `.float` is 4 bytes; `.double` is 8. Don't mix `lwc1` with `add.d`.
- MARS may not enforce the ABI for you; you must.
- Label names can collide with instruction names; use clear prefixes.

---

## 3. The math you are compiling

### 3.1 RBF SVM decision function

For a binary SVM with RBF kernel:

```
K(x, x_i) = exp(-gamma * ||x - x_i||^2)
f(x)      = b + sum_i alpha_i * y_i * K(x, x_i)
predict   = sign(f(x))
```

scikit-learn's `dual_coef_` already contains `alpha_i * y_i`, so export:

```
coef_i = clf.dual_coef_[0][i]
b      = clf.intercept_[0]
gamma  = the gamma you trained with
```

Then inference is:

```
f = b
for i in 0 .. n_sv-1:
    d2 = 0
    for j in 0 .. dim-1:
        diff = x[j] - sv[i*dim + j]
        d2 += diff * diff
    f += coef[i] * exp(-gamma * d2)
return sign(f)
```

### 3.2 Train and export in Python

Use an explicit `gamma` so the MIPS side is unambiguous. For binary labels, map
them to `-1`/`+1` (or remember `clf.classes_` order).

```python
import json
import numpy as np
from sklearn.svm import SVC

X = np.array([[0.0, 0.0], [1.0, 1.0], [1.0, 0.0], [0.0, 1.0]])
y = np.array([-1, +1, +1, -1])

clf = SVC(kernel="rbf", C=10.0, gamma=0.5).fit(X, y)

model = {
    "gamma": 0.5,
    "bias": float(clf.intercept_[0]),
    "dim": int(X.shape[1]),
    "sv": clf.support_vectors_.astype(float).tolist(),
    "coef": clf.dual_coef_[0].astype(float).tolist(),
}

with open("model/svm.json", "w") as f:
    json.dump(model, f, indent=2)

print("classes:", clf.classes_)
print("n_sv:", len(model["coef"]))
```

Verify in Python first:

```python
def predict(model, x):
    f = model["bias"]
    for sv, c in zip(model["sv"], model["coef"]):
        d2 = sum((a - b) ** 2 for a, b in zip(x, sv))
        f += c * np.exp(-model["gamma"] * d2)
    return f

assert np.allclose(
    [predict(model, x) for x in X],
    clf.decision_function(X),
    atol=1e-10,
)
```

If that assertion fails, fix it before writing any assembly.

### 3.3 Numeric policy

- Use doubles throughout.
- `d2 >= 0`, `gamma > 0`, so `z = -gamma * d2 <= 0`.
- Clamp `z < -700` to `exp(z) = 0`. `exp(-700)` is about
  `9.86e-305`, already negligible; below that you risk subnormals.
- Don't use FMA; MARS has no fused multiply-add. Do `mul.d` then `add.d`.
- If you standardize features in Python, export the mean/scale and apply the same
  transform in MIPS, or train on raw features. A mismatch here looks like a
  mysterious accuracy bug.
- Prediction near zero is unstable; test with a margin threshold, e.g. classify
  only if `|f| > 1e-9`, otherwise report "uncertain".

---

## 4. Hand-written MIPS runtime

Write these first, test each against Python before combining them.

### 4.1 `dist2`

```asm
# double dist2(const double* a, const double* b, int n)
# $a0 = a, $a1 = b, $a2 = n, returns $f0
dist2:
    l.d  $f0, zero
    li   $t0, 0
dloop:
    beq  $t0, $a2, ddone
    sll  $t1, $t0, 3
    addu $t2, $a0, $t1
    addu $t3, $a1, $t1
    l.d  $f2, 0($t2)
    l.d  $f4, 0($t3)
    sub.d $f2, $f2, $f4
    mul.d $f2, $f2, $f2
    add.d $f0, $f0, $f2
    addiu $t0, $t0, 1
    j    dloop
ddone:
    jr   $ra
```

`zero` is a `.double 0.0` in `.data`.

### 4.2 `exp` (tested reference)

Use this as a reference. Re-derive it yourself if you want the exercise; the key
is range reduction plus a polynomial plus exact scaling by a power of two.

Math:

```
u = x * log2(e)
n = round(u)                  # integer
r = x - n*ln(2)               # |r| <= ln(2)/2
exp(x) = 2^n * exp(r)
exp(r) ~ 1 + r + r^2/2! + ... + r^8/8!
2^n computed by binary exponentiation: square-and-multiply with base 2 or 0.5
```

Data:

```asm
.data
.align 3
one:    .double 1.0
two:    .double 2.0
half:   .double 0.5
zero:   .double 0.0
neg700: .double -700.0
log2e:  .double 1.4426950408889634
ln2:    .double 0.6931471805599453
c8:     .double 2.48015873015873e-5
c7:     .double 1.984126984126984e-4
c6:     .double 1.388888888888889e-3
c5:     .double 8.333333333333333e-3
c4:     .double 4.166666666666667e-2
c3:     .double 1.666666666666667e-1
c2:     .double 0.5
```

Code (`x <= 0`; returns 0 for `x < -700`):

```asm
# double exp(double x)
# $f12 = x (x <= 0), returns $f0
exp:
    l.d   $f2, neg700
    c.lt.d $f12, $f2
    bc1t  exp_zero

    l.d   $f4, log2e
    mul.d $f6, $f12, $f4        # u = x*log2(e)
    round.w.d $f8, $f6          # n = round(u)
    mfc1  $t0, $f8              # n as int

    mtc1  $t0, $f10
    cvt.d.w $f10, $f10          # n as double
    l.d   $f14, ln2
    mul.d $f10, $f10, $f14
    sub.d $f12, $f12, $f10      # r = x - n*ln2

    # Horner: exp(r) ~ (((...)*r + c3)*r + c2)*r + 1)*r + 1
    l.d   $f0, c8
    mul.d $f0, $f0, $f12
    l.d   $f2, c7
    add.d $f0, $f0, $f2
    mul.d $f0, $f0, $f12
    l.d   $f2, c6
    add.d $f0, $f0, $f2
    mul.d $f0, $f0, $f12
    l.d   $f2, c5
    add.d $f0, $f0, $f2
    mul.d $f0, $f0, $f12
    l.d   $f2, c4
    add.d $f0, $f0, $f2
    mul.d $f0, $f0, $f12
    l.d   $f2, c3
    add.d $f0, $f0, $f2
    mul.d $f0, $f0, $f12
    l.d   $f2, c2
    add.d $f0, $f0, $f2
    mul.d $f0, $f0, $f12
    l.d   $f2, one
    add.d $f0, $f0, $f2
    mul.d $f0, $f0, $f12
    l.d   $f2, one
    add.d $f0, $f0, $f2

    # scale = 2^n by square-and-multiply
    sra   $t3, $t0, 31
    xor   $t1, $t0, $t3
    subu  $t1, $t1, $t3          # t1 = abs(n)
    l.d   $f16, two
    bgez  $t0, scale_init
    l.d   $f16, half             # negative n: multiply by 0.5 repeatedly
scale_init:
    l.d   $f18, one
scale_loop:
    beqz  $t1, scale_done
    andi  $t2, $t1, 1
    beqz  $t2, no_mul
    mul.d $f18, $f18, $f16
no_mul:
    mul.d $f16, $f16, $f16
    srl   $t1, $t1, 1
    j     scale_loop
scale_done:
    mul.d $f0, $f0, $f18
    jr    $ra

exp_zero:
    l.d   $f0, zero
    jr    $ra
```

Test vectors (our output vs Python `math.exp`):

| x | MIPS result | Python |
|---|---|---|
| 0 | 1.0 | 1.0 |
| -0.5 | 0.6065306597121078 | 0.6065306597126334 |
| -1 | 0.36787944120368393 | 0.36787944117144233 |
| -5 | 0.006737946999086187 | 0.006737946999085467 |
| -10 | 4.5399929765328927e-5 | 4.5399929762484854e-5 |
| -100 | 3.7200759760241906e-44 | 3.720075976020836e-44 |
| -700 | 9.859676543759277e-305 | 9.85967654375977e-305 |

Worst relative error here is about `1e-10`. That is fine for classification.
If you need more accuracy, use a degree-10 polynomial or a minimax fit.

### 4.3 `predict` skeleton

Pseudocode:

```
f = bias
for i in 0 .. n_sv-1:
    d2 = dist2(x, sv + i*dim, dim)
    z  = -gamma * d2
    f += coef[i] * exp(z)
return f
```

Register plan:

| Register | Use |
|---|---|
| `$s0` | pointer to input `x` |
| `$s1` | `dim` |
| `$s2` | loop index `i` |
| `$s3` | `n_sv` |
| `$s4` | pointer to `sv` data |
| `$s5` | pointer to `coef` |
| `$f20` | accumulator `f` (callee-saved) |
| `$f0` | `d2`, then `exp` result |

Indexing snippet (inside the loop):

```asm
    # &coef[i]
    sll  $t0, $s2, 3
    addu $t1, $s5, $t0

    # &sv[i*dim]
    mul  $t2, $s2, $s1
    sll  $t2, $t2, 3
    addu $t3, $s4, $t2

    move $a0, $s0
    move $a1, $t3
    move $a2, $s1
    jal  dist2                  # f0 = d2

    l.d  $f6, gamma
    mul.d $f0, $f6, $f0         # gamma*d2
    neg.d $f12, $f0
    jal  exp                    # f0 = exp(-gamma*d2)

    # IMPORTANT: the calls clobber $t1 and $f6, so recompute and reload
    sll  $t0, $s2, 3
    addu $t1, $s5, $t0
    l.d  $f6, 0($t1)
    mul.d $f0, $f0, $f6
    add.d $f20, $f20, $f0

    addiu $s2, $s2, 1
```

Then classify with `c.le.d` / `bc1t` against `zero`, or print `f20`.

The `jal` clobber rule is the main source of bugs here. Any value in
`$t`/`$f0`-`$f18` is gone after a call. Keep loop state in `$s` registers and
reload coefficients from memory.

---

## 5. Building the compiler

### 5.1 What MARS already gives you

MARS assembles `.asm` to machine code and runs it. You do **not** need to write
an assembler to test SVM assembly. Write the compiler only for the higher-level
input you want.

### 5.2 Tier 1: model compiler (do this first)

Input: JSON model. Output: `.asm`. This is already a compiler, just a small one.

```json
{
  "gamma": 0.5,
  "bias": -1.25,
  "dim": 2,
  "sv": [[1.0, 2.0], [3.0, 4.0]],
  "coef": [0.7, -0.2]
}
```

Compiler steps:

1. Parse/validate JSON (check `len(sv[i]) == dim`, `len(coef) == len(sv)`).
2. Emit `.data`: `gamma`, `bias`, `n_sv`, `dim`, flattened `sv`, `coef`, messages.
3. Emit or append a hand-written `predict`/`main` runtime template.
4. Assemble with MARS and compare against the Python reference.

Data emission:

```python
def emit_data(m):
    lines = [".data", ".align 3"]
    lines.append(f"gamma: .double {float(m['gamma'])!r}")
    lines.append(f"bias:  .double {float(m['bias'])!r}")
    lines.append(f"n_sv:  .word {len(m['sv'])}")
    lines.append(f"dim:   .word {int(m['dim'])}")
    lines.append("sv:")
    for row in m["sv"]:
        vals = ", ".join(repr(float(v)) for v in row)
        lines.append(f"    .double {vals}")
    lines.append("coef:")
    for c in m["coef"]:
        lines.append(f"    .double {float(c)!r}")
    return "\n".join(lines) + "\n"
```

Start with **unrolled** codegen: emit a separate block for each support vector,
with unique labels. It is verbose but easy to debug. Once the unrolled version
matches Python, generate the loop version and require the same output.

A model compiler is just partial evaluation: turn the model data into constants
and emit the kernel arithmetic.

### 5.3 Tier 2: small expression compiler

Grammar (start here, add features only when tests pass):

```
program := stmt*
stmt    := "let" ID "=" expr ";"
         | "print" expr ";"
expr    := term (("+" | "-") term)*
term    := unary (("*" | "/") unary)*
unary   := "-" unary | primary
primary := NUMBER | ID | ID "(" args ")" | "(" expr ")"
args    := expr ("," expr)*
```

Examples to support:

```
let d2 = 4.0;
let k = exp(-0.5 * d2);
print k;
```

Lexer:

```python
import re

TOKEN_RE = re.compile(r"""
    \s*
    (?:
        (?P<NUM>(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?)
      | (?P<ID>[A-Za-z_]\w*)
      | (?P<OP>[-+*/(),;=])
    )
""", re.VERBOSE)

def lex(src):
    pos, out = 0, []
    while pos < len(src):
        m = TOKEN_RE.match(src, pos)
        if not m:
            if src[pos:].strip() == "":
                break
            raise SyntaxError(f"bad character at {pos}: {src[pos]!r}")
        pos = m.end()
        kind = m.lastgroup
        out.append((kind, m.group(kind)))
    out.append(("EOF", ""))
    return out
```

Parser (recursive descent; AST is just tuples):

```python
class Parser:
    def __init__(self, toks):
        self.toks, self.i = toks, 0

    def peek(self):
        return self.toks[self.i]

    def take(self, kind=None):
        tok = self.toks[self.i]
        if kind and tok[0] != kind:
            raise SyntaxError(f"expected {kind}, got {tok}")
        self.i += 1
        return tok

    def program(self):
        out = []
        while self.peek()[0] != "EOF":
            out.append(self.stmt())
        return out

    def stmt(self):
        kind, val = self.peek()
        if kind == "ID" and val == "let":
            self.take()
            name = self.take("ID")[1]
            self.take("OP")                 # =
            e = self.expr()
            self.take("OP")                 # ;
            return ("let", name, e)
        if kind == "ID" and val == "print":
            self.take()
            e = self.expr()
            self.take("OP")                 # ;
            return ("print", e)
        raise SyntaxError(f"bad statement {self.peek()}")

    def expr(self):
        node = self.term()
        while self.peek() in (("OP", "+"), ("OP", "-")):
            op = self.take()[1]
            node = ("bin", op, node, self.term())
        return node

    def term(self):
        node = self.unary()
        while self.peek() in (("OP", "*"), ("OP", "/")):
            op = self.take()[1]
            node = ("bin", op, node, self.unary())
        return node

    def unary(self):
        if self.peek() == ("OP", "-"):
            self.take()
            return ("neg", self.unary())
        return self.primary()

    def primary(self):
        kind, val = self.peek()
        if kind == "NUM":
            self.take()
            return ("num", float(val))
        if kind == "ID":
            self.take()
            if self.peek() == ("OP", "("):
                self.take()
                args = []
                if self.peek() != ("OP", ")"):
                    args.append(self.expr())
                    while self.peek() == ("OP", ","):
                        self.take()
                        args.append(self.expr())
                self.take("OP")             # )
                return ("call", val, args)
            return ("var", val)
        if self.peek() == ("OP", "("):
            self.take()
            e = self.expr()
            self.take("OP")
            return e
        raise SyntaxError(f"bad expression {self.peek()}")
```

IR (three-address code; virtual registers are strings):

```python
class IR:
    def __init__(self):
        self.code, self.n = [], 0

    def temp(self):
        self.n += 1
        return f"t{self.n}"

    def expr(self, e):
        tag = e[0]
        if tag == "num":
            d = self.temp()
            self.code.append(("const", d, e[1]))
            return d
        if tag == "var":
            d = self.temp()
            self.code.append(("load", d, e[1]))
            return d
        if tag == "neg":
            a = self.expr(e[1])
            d = self.temp()
            self.code.append(("neg", d, a))
            return d
        if tag == "bin":
            a = self.expr(e[2])
            b = self.expr(e[3])
            d = self.temp()
            self.code.append((e[1], d, a, b))
            return d
        if tag == "call":
            args = [self.expr(x) for x in e[2]]
            d = self.temp()
            self.code.append(("call", d, e[1], args))
            return d
        raise ValueError(e)

    def gen(self, ast):
        for s in ast:
            if s[0] == "let":
                src = self.expr(s[2])
                self.code.append(("store", s[1], src))
            elif s[0] == "print":
                src = self.expr(s[1])
                self.code.append(("print", src))
        return self.code
```

Codegen strategy: **stack slots for every virtual register**. This is correct
and easy to debug. Optimize later.

- Assign each temp an 8-byte slot: offset `8 + 8*i` from `$sp`.
- Reserve slot 0 for saved `$ra` (frame begins with `sw $ra, 0($sp)`).
- Frame size = `8 + 8*num_slots`, rounded up to a multiple of 8.
- Constants go in a `.data` pool; emit `C0: .double ...`.
- Source variables (`let` targets) are globals: emit `f: .double 0.0` for each.
- The skeleton treats every variable as a global label; reading an undeclared
  name is an assembly error. Add a symbol table or require declarations next.
- Each IR op: load operands into `$f0`/`$f2`, do the op, store result.
- Calls: load args into `$f12`, `$f14`, ...; `jal`; store `$f0` to the result slot.
- `print`: `mov.d $f12, slot; li $v0, 3; syscall` (add a newline separately).
- End of `main`: `li $v0, 10; syscall`.

Codegen skeleton:

```python
class CodeGen:
    def __init__(self):
        self.lines = []
        self.consts = {}       # value -> label
        self.slots = {}        # temp -> byte offset
        self.globals = set()   # let targets
        self.frame = 8

    def const_label(self, v):
        if v not in self.consts:
            self.consts[v] = f"C{len(self.consts)}"
        return self.consts[v]

    def slot(self, name):
        if name not in self.slots:
            self.slots[name] = self.frame
            self.frame += 8
        return self.slots[name]

    def alloc(self, code):
        for ins in code:
            for x in ins[1:]:
                if isinstance(x, str) and x.startswith("t"):
                    self.slot(x)
        # The skeleton uses t1, t2, ... for temps. Do not name source
        # variables t1, t2, ...; or switch to a distinct temp prefix.

    def gen(self, code):
        self.globals = {ins[1] for ins in code if ins[0] == "store"}
        self.alloc(code)
        self.lines += [".text", ".globl main", "main:",
                       "    li $t0, -8",
                       "    and $sp, $sp, $t0",
                       f"    addiu $sp, $sp, -{self.frame}",
                       "    sw $ra, 0($sp)"]
        for ins in code:
            op = ins[0]
            if op == "const":
                _, d, v = ins
                self.lines += [
                    f"    l.d $f0, {self.const_label(v)}",
                    f"    s.d $f0, {self.slot(d)}($sp)",
                ]
            elif op in ("+", "-", "*", "/"):
                _, d, a, b = ins
                mnemonic = {"+": "add", "-": "sub", "*": "mul", "/": "div"}[op]
                self.lines += [
                    f"    l.d $f0, {self.slot(a)}($sp)",
                    f"    l.d $f2, {self.slot(b)}($sp)",
                    f"    {mnemonic}.d $f0, $f0, $f2",
                    f"    s.d $f0, {self.slot(d)}($sp)",
                ]
            elif op == "neg":
                _, d, a = ins
                self.lines += [
                    f"    l.d $f0, {self.slot(a)}($sp)",
                    "    neg.d $f0, $f0",
                    f"    s.d $f0, {self.slot(d)}($sp)",
                ]
            elif op == "call":
                _, d, name, args = ins
                for reg, a in zip(("$f12", "$f14", "$f16", "$f18"), args):
                    self.lines.append(f"    l.d {reg}, {self.slot(a)}($sp)")
                self.lines += [
                    f"    jal {name}",
                    f"    s.d $f0, {self.slot(d)}($sp)",
                ]
            elif op == "load":
                _, d, name = ins
                self.lines += [
                    f"    l.d $f0, {name}",
                    f"    s.d $f0, {self.slot(d)}($sp)",
                ]
            elif op == "store":
                _, name, a = ins
                self.lines += [
                    f"    l.d $f0, {self.slot(a)}($sp)",
                    f"    s.d $f0, {name}",
                ]
            elif op == "print":
                _, a = ins
                self.lines += [
                    f"    l.d $f12, {self.slot(a)}($sp)",
                    "    li $v0, 3",
                    "    syscall",
                ]
        self.lines += [
            "    lw $ra, 0($sp)",
            f"    addiu $sp, $sp, {self.frame}",
            "    li $v0, 10",
            "    syscall",
        ]
        data = [".data", ".align 3"]
        data += [f"{label}: .double {v!r}" for v, label in self.consts.items()]
        data += [f"{name}: .double 0.0" for name in sorted(self.globals)]
        return "\n".join(data + self.lines) + "\n"
```

Then:

```python
def compile_source(src):
    ast = Parser(lex(src)).program()
    code = IR().gen(ast)
    return CodeGen().gen(code)
```

### 5.4 Worked micro-example

Source:

```
let f = b + c * exp(-g * d2);
```

IR:

```
t1 = neg g
t2 = t1 * d2
t3 = call exp(t2)
t4 = c * t3
t5 = b + t4
f  = t5
```

MIPS (constants and variables in `.data`):

```asm
    l.d   $f0, g
    neg.d $f0, $f0
    l.d   $f2, d2
    mul.d $f0, $f0, $f2
    mov.d $f12, $f0
    jal   exp
    l.d   $f2, c
    mul.d $f0, $f2, $f0
    l.d   $f2, b
    add.d $f0, $f2, $f0
    s.d   $f0, f
```

The `l.d $f2, c` after `jal exp` is deliberate: `exp` clobbers `$f2`.
If `g` is a literal, fold `-g` at compile time.

### 5.5 Optimizations, in order

1. Constant folding and `-(-x)` cleanup.
2. Peephole: remove redundant `l.d`/`s.d` pairs within a basic block.
3. Keep loop state in `$s` registers and hot values in `$f20`-`$f30`.
4. Common subexpression elimination (reuse `d2`, repeated `x[j]` loads).
5. Unroll the SVM loop by 2 or 4.
6. Precompute the kernel matrix for tiny data sets.
7. Linear-scan register allocation, keeping values across calls only in
   callee-saved registers or on the stack.

Do not start with register allocation. A stack-slot compiler that works is worth
more than a clever one that does not.

### 5.6 If you really meant "write an assembler"

A two-pass MIPS assembler is a separate, smaller project:

- **Pass 1:** scan lines, track the current address, record labels in a symbol
  table, expand pseudo-instructions into real ones, compute instruction sizes.
- **Pass 2:** encode each instruction. Resolve labels to addresses/offsets.
- Encoding formats:

```
R-type: opcode(6) rs(5) rt(5) rd(5) shamt(5) funct(6)
I-type: opcode(6) rs(5) rt(5) imm(16)
J-type: opcode(6) target(26)
```

- Emit 32-bit words; branch offsets are `(target - (pc + 4)) / 4`.
- Compare your encodings against `mips-linux-gnu-as`/`objdump`.
- MARS's pseudo-instruction expansion is a useful reference, not a spec.

This is a good learning project, but it will not help you finish the SVM sooner.

---

## 6. Milestones and acceptance tests

Do these in order. Do not move on until the acceptance test passes.

| Milestone | Deliverable | Acceptance test |
|---|---|---|
| M0 | `asm/hello.asm` | prints `7.75` |
| M1 | `dist2` | matches Python for 10 fixed vector pairs, error < 1e-12 |
| M2 | `exp` | max relative error < 1e-9 over `[-700, 0]` |
| M3 | hardcoded 3-SV inference | prints same decision values as Python, error < 1e-9 |
| M4 | loop over `n_sv` and arbitrary `dim` | matches Python for random models |
| M5 | JSON model compiler | generated `.asm` matches M4 output |
| M6 | expression DSL | compiles and runs `let`/`print`/arithmetic/`exp` |
| M7 | optimizer | same outputs, lower `ic` count |
| M8 (optional) | SMO training in MIPS | matches sklearn on tiny linearly separable data |

For M3/M4, test both signs and at least one point near the decision boundary.
For M7, record `java -jar tools/Mars.jar nc me se1 ic sm ...` before and after.

---

## 7. Test harness

`Makefile`:

```make
MARS_JAR := tools/Mars.jar
MARS     := java -jar $(MARS_JAR)
ASM      := build/predict.asm

all: build

build: $(ASM)
	$(MARS) a nc ae1 $(ASM)

run: build
	$(MARS) nc me se1 sm $(ASM)

$(ASM): compiler/compile.py model/svm.json
	mkdir -p build
	python3 compiler/compile.py model/svm.json -o $(ASM)

clean:
	rm -rf build
```

Differential test in Python:

```python
import re
import subprocess

def run_mars(path):
    p = subprocess.run(
        ["java", "-jar", "tools/Mars.jar", "nc", "me", "se1", "sm", path],
        capture_output=True, text=True, timeout=10,
    )
    if p.returncode != 0:
        raise RuntimeError(p.stderr)
    return p.stdout

def parse_results(out):
    return [float(x) for x in re.findall(r"RESULT\s+([-+0-9.eE]+)", out)]
```

Have the assembly print one `RESULT <value>` line per test vector, then compare
with the Python reference using `math.isclose(..., rel_tol=1e-9, abs_tol=1e-9)`.
For classification, compare signs and only require agreement when the margin is
above your threshold.

Useful tests:

- `exp` sweep over `[-700, 0]`.
- `dist2` with `dim = 1, 2, 8, 64`.
- SVM models with 1, 2, 10, 100 support vectors.
- Features with large magnitude, tiny magnitude, and mixed scales.
- A point exactly on the boundary; make sure both implementations agree on
  "uncertain" vs a class.

---

## 8. Debugging checklist

When output is wrong, check in this order:

1. Did the program assemble? Run with `a nc ae1` and read the line number.
2. Is the value a double? Check for `.float`/`lwc1` mixed with `.d` ops.
3. Is the double register even and the address 8-byte aligned?
4. Did a `jal` clobber a value you kept in `$t` or `$f0`-`$f18`?
5. Did you save/restore `$ra` in every non-leaf function?
6. Is `$sp` 8-byte aligned at calls?
7. Is the coefficient reloaded after `exp`?
8. Is `z = -gamma*d2` actually negative? Check `gamma > 0`.
9. Does the Python reference use the same gamma, bias, feature scaling, and class
   order?
10. Is the sign convention flipped? `dual_coef_` includes `y_i`; `f > 0` means
    `classes_[1]`, not necessarily label `+1`.

For numerical mismatches, dump intermediates. Print `d2`, `z`, `exp(z)`,
`coef[i]*exp(z)`, and the running `f` for one support vector, then compare each
against Python. Fix the first value that diverges.

---

## 9. Resources

- MARS home and download: https://dpetersanderson.github.io/
- MARS source: https://github.com/dpetersanderson/MARS
- MARS help: `Help > Help` in the GUI; this is the authoritative syscall and
  instruction reference.
- Patterson and Hennessy, *Computer Organization and Design* (MIPS edition):
  calling convention, memory layout, instruction formats.
- The MIPS "green sheet": quick instruction/register reference (search for
  "MIPS Green Sheet").
- Crafting Interpreters: https://craftinginterpreters.com/ (lexer/parser/
  tree-walking interpreter; good front-end practice).
- scikit-learn SVC: https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVC.html
- Compiler Explorer: https://godbolt.org/ (select a MIPS compiler to see how C
  expressions lower to MIPS).
- *Engineering a Compiler* or the Dragon Book for IR, register allocation, and
  optimization.

---

## 10. The shortest useful path

If you only do five things:

1. Run the `7.75` smoke test.
2. Write and test `dist2`.
3. Type in the `exp` reference and test it against `math.exp`.
4. Write a hardcoded 3-support-vector predictor and match Python.
5. Write the JSON model compiler that emits the data section and appends your
   hand-written predictor.

That gives you a real RBF SVM running in MIPS assembly, and a real (small)
compiler, without turning the project into a programming-language thesis.
