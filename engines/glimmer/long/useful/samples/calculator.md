# calculator

**Task**

This task has nothing to do with the documents.

Write a function evaluate(expression: str) -> float that computes arithmetic expressions without using eval, exec or ast. It supports decimal numbers (such as 3, 2.5, .5), + - * / and ** (right-associative, binding tighter than unary minus on its left, so -2**2 is -4), unary plus and minus, parentheses, any whitespace, and the functions sqrt(x), abs(x), min(a, b, ...), max(a, b, ...). Division by zero raises ZeroDivisionError; anything malformed (unbalanced parentheses, unknown names, trailing garbage, empty input) raises ValueError.

Reply with one complete Python 3 file in a single ```python code block (standard library only), then at most three sentences of explanation.

**Answer** (1402 tokens, started after 324.0 s, complete after 633.6 s, ended by itself)

```python
import math
import re


def evaluate(expression: str) -> float:
    if not isinstance(expression, str):
        raise ValueError("expression must be a string")

    tokens = _tokenize(expression)
    if not tokens:
        raise ValueError("empty expression")

    parser = _Parser(tokens)
    value = parser.parse_expression()
    if parser.pos != len(tokens):
        raise ValueError("trailing garbage")
    return float(value)


def _tokenize(expression: str):
    tokens = []
    i = 0
    n = len(expression)
    while i < n:
        ch = expression[i]
        if ch.isspace():
            i += 1
            continue
        if ch.isdigit() or (ch == "." and i + 1 < n and expression[i + 1].isdigit()):
            m = re.match(r"\d+\.\d*|\.\d+|\d+", expression[i:])
            if not m:
                raise ValueError(f"invalid number at position {i}")
            tokens.append(("NUMBER", float(m.group(0))))
            i += len(m.group(0))
            continue
        if ch.isalpha() or ch == "_":
            m = re.match(r"[A-Za-z_][A-Za-z0-9_]*", expression[i:])
            tokens.append(("NAME", m.group(0)))
            i += len(m.group(0))
            continue
        if expression.startswith("**", i):
            tokens.append(("OP", "**"))
            i += 2
            continue
        if ch in "+-*/(),":
            tokens.append(("OP", ch))
            i += 1
            continue
        raise ValueError(f"unexpected character {ch!r}")
    return tokens


class _Parser:
    def __init__(self, tokens):
        self.tokens = tokens
        self.pos = 0

    def _peek(self):
        if self.pos < len(self.tokens):
            return self.tokens[self.pos]
        return None

    def _consume(self, kind=None, value=None):
        tok = self._peek()
        if tok is None:
            raise ValueError("unexpected end of expression")
        if kind is not None and tok[0] != kind:
            raise ValueError(f"expected {kind}, got {tok!r}")
        if value is not None and tok[1] != value:
            raise ValueError(f"expected {value!r}, got {tok!r}")
        self.pos += 1
        return tok

    def _match_op(self, op):
        tok = self._peek()
        if tok is not None and tok[0] == "OP" and tok[1] == op:
            self.pos += 1
            return True
        return False

    def parse_expression(self):
        return self._parse_add()

    def _parse_add(self):
        value = self._parse_mul()
        while True:
            if self._match_op("+"):
                value = value + self._parse_mul()
            elif self._match_op("-"):
                value = value - self._parse_mul()
            else:
                return value

    def _parse_mul(self):
        value = self._parse_unary()
        while True:
            if self._match_op("*"):
                rhs = self._parse_unary()
                value = value * rhs
            elif self._match_op("/"):
                rhs = self._parse_unary()
                if rhs == 0:
                    raise ZeroDivisionError("division by zero")
                value = value / rhs
            else:
                return value

    def _parse_unary(self):
        if self._match_op("+"):
            return self._parse_unary()
        if self._match_op("-"):
            return -self._parse_unary()
        return self._parse_power()

    def _parse_power(self):
        base = self._parse_primary()
        if self._match_op("**"):
            exponent = self._parse_unary()
            try:
                result = base ** exponent
            except ZeroDivisionError:
                raise
            except OverflowError:
                raise ValueError("power result out of range") from None
            if isinstance(result, complex):
                raise ValueError("power result is not real")
            return result
        return base

    def _parse_primary(self):
        tok = self._peek()
        if tok is None:
            raise ValueError("unexpected end of expression")

        if tok[0] == "NUMBER":
            self.pos += 1
            return tok[1]

        if tok[0] == "OP" and tok[1] == "(":
            self.pos += 1
            value = self.parse_expression()
            if not self._match_op(")"):
                raise ValueError("unbalanced parentheses")
            return value

        if tok[0] == "NAME":
            name = tok[1]
            self.pos += 1
            if name not in ("sqrt", "abs", "min", "max"):
                raise ValueError(f"unknown name {name!r}")
            if not self._match_op("("):
                raise ValueError(f"expected '(' after function {name!r}")
            args = []
            if not (self._peek() is not None and self._peek() == ("OP", ")")):
                args.append(self.parse_expression())
                while self._match_op(","):
                    args.append(self.parse_expression())
            if not self._match_op(")"):
                raise ValueError("unbalanced parentheses")
            return self._apply_function(name, args)

        raise ValueError(f"unexpected token {tok!r}")

    def _apply_function(self, name, args):
        if name == "sqrt":
            if len(args) != 1:
                raise ValueError("sqrt requires exactly one argument")
            if args[0] < 0:
                raise ValueError("sqrt of negative number")
            return math.sqrt(args[0])
        if name == "abs":
            if len(args) != 1:
                raise ValueError("abs requires exactly one argument")
            return abs(args[0])
        if name == "min":
            if not args:
                raise ValueError("min requires at least one argument")
            return min(args)
        if name == "max":
            if not args:
                raise ValueError("max requires at least one argument")
            return max(args)
        raise ValueError(f"unknown function {name!r}")
```

The parser uses a hand-written tokenizer and recursive-descent grammar, with `**` handled in a power rule whose exponent is a unary expression, giving right-associativity and `-2**2 == -4`. Malformed input raises `ValueError`, while division by zero raises `ZeroDivisionError`.

<details><summary>Thinking (649 tokens)</summary>

Write function evaluate(expression: str) -> float ... no eval exec ast. Supports decimal numbers, + - * / and ** right-assoc, binding tighter than unary minus on its left, so -2**2 is -4, unary plus/minus, parentheses, whitespace, functions sqrt, abs, min, max. Division by zero raises ZeroDivisionError; malformed raises ValueError.

Need parser. Implement tokenizer and recursive descent.

Grammar: expression := term? Actually power handling.

Standard: parse_expr -> parse_add
parse_add: parse_mul ( (+|-) parse_mul)*
parse_mul: parse_unary ( (*|/) parse_unary)* ??? But ** binding tighter than unary minus on left. So unary should parse power? Need: -2**2 = -(2**2). So unary minus applies to power expression. And 2**-2 ? exponent can be unary? Typically power: primary (** unary?) Right associative.

Define:
parse_add -> parse_mul
parse_mul -> parse_unary ((*|/) parse_unary)*
parse_unary -> if + / - then operand = parse_unary? But need -2**2: if unary minus, parse power? Let's define parse_unary: if sign, return sign * parse_unary ??? That would parse -2**2 as -(2**2) if parse_unary recursively goes to parse_power. And parse_power: base = parse_primary, if ** then exponent = parse_unary (to allow - exponent and right assoc). That works: parse_unary calls parse_power when no sign. parse_power exponent calls parse_unary which calls parse_power again.

But need 2**3**2 right assoc: exponent parse_unary -> parse_power -> sees ** again.

Primary: number, '(' expr ')', function call.

Functions: sqrt 1 arg, abs 1, min/max >=1? Probably at least 1? Spec min(a,b,...) implies at least 1? Require >=1, else ValueError. sqrt negative? math domain -> ? Probably ValueError? Not specified. Use math.sqrt raises ValueError naturally. Good.

Division by zero: check divisor ==0 raise ZeroDivisionError. Also ** ? 0**-1 raises ZeroDivisionError in Python; let propagate? Might be okay. Negative base fractional power raises? Python gives complex? Actually (-2)**0.5 gives complex in Python? float ** returns complex? In Python, (-2.0)**0.5 returns complex? It returns complex? Check mental: float ** float returns complex if negative base fractional? Actually Python returns complex. Need return float. So if result is complex, raise ValueError. Also overflow? Let propagate? Probably ValueError? Keep OverflowError? Safer convert? Not specified. Leave.

Tokenizer: numbers regex: \d+\.\d* | \.\d+ | \d+ . Also names [a-zA-Z_][a-zA-Z0-9_]* . Operators **, +, -, *, /, (, ), comma.

Empty input ValueError. Trailing garbage ValueError.

Implement class Parser with pos.

Return float.

Provide file.

<|eom|><|start|>assistant to=user

</details>
