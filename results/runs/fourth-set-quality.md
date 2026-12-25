# Tests and distances of the fourth 3-bit set

Output of the measuring programs, December 2026. `KL` is the divergence of the next token from Meta's BF16 original, x 1,000 where the numbers are above 1. Smaller is nearer. `first`, `third`, `fourth`: 3-bit sets of this project, `int4`: Meta's. `published`: numbers of others for STQ 3.50, NVFP4 and STQ 3.00.

## Eight coding tasks, programs against hidden tests: as usual

```
cli-parser        code  think  347 tok, answer  331 tok | answer starts   30.1 s, complete   49.0 s | ended | 14 of 14 checks pass
trimmed-mean      code  think  342 tok, answer  410 tok | answer starts   32.5 s, complete   54.2 s | ended | 18 of 18 checks pass
ttl-cache         code  think  810 tok, answer  759 tok | answer starts   93.0 s, complete  122.2 s | ended | 11 of 11 checks pass
log-report        code  think  531 tok, answer  636 tok | answer starts   37.3 s, complete   60.3 s | ended | 13 of 13 checks pass
calculator        code  think  557 tok, answer 1096 tok | answer starts   58.7 s, complete  105.0 s | ended | 40 of 40 checks pass
fix-bugs          code  think  305 tok, answer  387 tok | answer starts   35.0 s, complete   48.1 s | ended | 21 of 21 checks pass
sqlite-orders     code  think  395 tok, answer  599 tok | answer starts   30.9 s, complete   53.5 s | ended | 14 of 14 checks pass
dependency-order  code  think  341 tok, answer  447 tok | answer starts   36.8 s, complete   61.8 s | ended | 13 of 13 checks pass
```

## Eight programs, answered at once (9 tokens of every reply are the beginning that it was given)

```
cli-parser        code  think    8 tok, answer  348 tok | answer starts    3.1 s, complete   18.5 s | ended | 14 of 14 checks pass
trimmed-mean      code  think    8 tok, answer  494 tok | answer starts    2.9 s, complete   29.3 s | ended | 18 of 18 checks pass
ttl-cache         code  think    8 tok, answer  933 tok | answer starts    4.0 s, complete   56.9 s | ended | 0 of ? checks pass FAIL timeout | 120 s
log-report        code  think    8 tok, answer  563 tok | answer starts    4.0 s, complete   28.7 s | ended | 13 of 13 checks pass
calculator        code  think    8 tok, answer 1289 tok | answer starts    3.0 s, complete   44.3 s | ended | 40 of 40 checks pass
fix-bugs          code  think    8 tok, answer  388 tok | answer starts    5.7 s, complete   19.1 s | ended | 21 of 21 checks pass
sqlite-orders     code  think    8 tok, answer  614 tok | answer starts    3.6 s, complete   21.1 s | ended | 14 of 14 checks pass
dependency-order  code  think    8 tok, answer  687 tok | answer starts    3.0 s, complete   36.3 s | ended | 12 of 13 checks pass FAIL cycle 3 | AssertionError ['a', 'c', 'b', 'a']
```

## Eight programs, after an empty thought (9 tokens of every reply are its given beginning)

```
cli-parser        code  think    8 tok, answer  369 tok | answer starts    2.9 s, complete   19.7 s | ended | 14 of 14 checks pass
trimmed-mean      code  think    8 tok, answer  442 tok | answer starts    3.3 s, complete   23.5 s | ended | 18 of 18 checks pass
ttl-cache         code  think    8 tok, answer  753 tok | answer starts    3.5 s, complete   41.3 s | ended | 0 of ? checks pass FAIL timeout | 120 s
log-report        code  think    8 tok, answer  607 tok | answer starts    4.9 s, complete   34.1 s | ended | 13 of 13 checks pass
calculator        code  think    8 tok, answer 1294 tok | answer starts    3.3 s, complete   48.2 s | ended | 40 of 40 checks pass
fix-bugs          code  think    8 tok, answer  388 tok | answer starts    7.3 s, complete   21.9 s | ended | 21 of 21 checks pass
sqlite-orders     code  think    8 tok, answer  605 tok | answer starts    4.1 s, complete   24.0 s | ended | 14 of 14 checks pass
dependency-order  code  think    8 tok, answer  696 tok | answer starts    3.4 s, complete   40.8 s | ended | 13 of 13 checks pass
```

## Reading the document with this set

```
 124800 positions,   89.8 tokens/s since the last save; attention 35% of the pass time
 131619 positions,   83.5 tokens/s since the last save; attention 36% of the pass time
131619 tokens in 1447 s
```

## Distance from Meta's original on 60 public conversations (KL divergence; smaller is nearer)

```
60 conversations; published for all 417: STQ 3.50 (12.8 GB text), NVFP4 (15.7), STQ 3.00 (11.2)
chat    | int4 0.0816 +- 0.0059 same 0.9036 ppl x 1.1138 (25502 rows, 21 conv.) | first 0.1120 +- 0.0085 same 0.8924 ppl x 1.1240 (25502 rows, 21 conv.) | third 0.0951 +- 0.0073 same 0.9015 ppl x 1.1024 (25502 rows, 21 conv.) | fourth 0.0787 +- 0.0064 same 0.9092 ppl x 1.0830 (25502 rows, 21 conv.) | published 0.0438 0.0584 0.0797
code    | int4 0.0329 +- 0.0033 same 0.9598 ppl x 1.0441 (6759 rows, 12 conv.) | first 0.0486 +- 0.0063 same 0.9493 ppl x 1.0489 (6759 rows, 12 conv.) | third 0.0485 +- 0.0060 same 0.9506 ppl x 1.0494 (6759 rows, 12 conv.) | fourth 0.0361 +- 0.0045 same 0.9583 ppl x 1.0359 (6759 rows, 12 conv.) | published 0.0182 0.0271 0.0325
long    | int4 0.0564 +- nan same 0.9231 ppl x 1.0810 (754 rows, 1 conv.) | first 0.0696 +- nan same 0.9231 ppl x 1.0751 (754 rows, 1 conv.) | third 0.0781 +- nan same 0.9257 ppl x 1.0935 (754 rows, 1 conv.) | fourth 0.0582 +- nan same 0.9231 ppl x 1.0762 (754 rows, 1 conv.) | published 0.0270 0.0458 0.0450
multi   | int4 0.1052 +- 0.0100 same 0.8875 ppl x 1.1498 (7500 rows, 10 conv.) | first 0.1243 +- 0.0114 same 0.8812 ppl x 1.1377 (7500 rows, 10 conv.) | third 0.1218 +- 0.0104 same 0.8840 ppl x 1.1343 (7500 rows, 10 conv.) | fourth 0.0990 +- 0.0099 same 0.8908 ppl x 1.1111 (7500 rows, 10 conv.) | published 0.0404 0.0604 0.0721
reason  | int4 0.0121 +- 0.0007 same 0.9768 ppl x 1.0170 (2840 rows, 9 conv.) | first 0.0184 +- 0.0019 same 0.9718 ppl x 1.0160 (2840 rows, 9 conv.) | third 0.0142 +- 0.0012 same 0.9750 ppl x 1.0111 (2840 rows, 9 conv.) | fourth 0.0107 +- 0.0010 same 0.9782 ppl x 1.0083 (2840 rows, 9 conv.) | published 0.0054 0.0114 0.0107
tools   | int4 0.0188 +- 0.0037 same 0.9665 ppl x 1.0243 (926 rows, 7 conv.) | first 0.0333 +- 0.0086 same 0.9600 ppl x 1.0232 (926 rows, 7 conv.) | third 0.0265 +- 0.0075 same 0.9536 ppl x 1.0265 (926 rows, 7 conv.) | fourth 0.0215 +- 0.0064 same 0.9590 ppl x 1.0260 (926 rows, 7 conv.) | published 0.0076 0.0108 0.0142
weighted as in all 417: {'int4': 0.071, 'first': 0.0948, 'third': 0.0848, 'fourth': 0.069} published .0353 .0491 .0638
first - int4: +0.0241 +- 0.0029 over rows
third - int4: +0.0136 +- 0.0026 over rows
fourth - int4: -0.0022 +- 0.0027 over rows
```

## Distance from the original on bare text (8,704 places)

```
8704 positions; KL from the original in units of 1e-3
first            57.30   against first  +0.00 +- 0.00   by text prose 49.4 code 88.2 langs 45.2
fourth           50.60   against first  -6.70 +- 2.02   by text prose 47.1 code 72.6 langs 38.7
first 57.30, int4 67.79: -10.49 +- 1.98; by text prose -7.9 code -3.7 langs -20.0
first 57.30, int4, finer inputs 66.40: -9.10 +- 2.01; by text prose -8.1 code -2.9 langs -15.7
fourth 50.60, int4 67.79: -17.19 +- 1.97; by text prose -10.3 code -19.4 langs -26.5
fourth 50.60, int4, finer inputs 66.40: -15.80 +- 1.97; by text prose -10.4 code -18.6 langs -22.2
```

## Distance from the original on the model's own replies

```
intervals                396  entropy 0.31 | original: ppl 1.19 | fourth: ppl 1.22 KL 21.6 same 0.957
distance                 449  entropy 0.28 | original: ppl 1.18 | fourth: ppl 1.21 KL 29.9 same 0.947
cache                    416  entropy 0.17 | original: ppl 1.10 | fourth: ppl 1.10 KL 8.9 same 0.976
fix-report               449  entropy 0.33 | original: ppl 1.21 | fourth: ppl 1.24 KL 25.4 same 0.944
second-language-explain           449  entropy 0.38 | original: ppl 1.29 | fourth: ppl 1.34 KL 48.5 same 0.931
translate-second-language             372  entropy 0.22 | original: ppl 1.14 | fourth: ppl 1.14 KL 13.0 same 0.968
math-0                   239  entropy 0.24 | original: ppl 1.13 | fourth: ppl 1.14 KL 12.0 same 0.971
math-582                 363  entropy 0.26 | original: ppl 1.16 | fourth: ppl 1.19 KL 27.0 same 0.961
all replies             5827  entropy 0.38 | original: ppl 1.25 | fourth: ppl 1.28 KL 32.8 same 0.945
all their questions     3021  entropy 1.98 | original: ppl 549.15 | fourth: ppl 513.98 KL 29.5 same 0.921
```

## With the set's own output matrix

```
all         8704  fourth 53.44 same 0.9130 | fourth_original 50.60 (-2.84 +- 0.27) same 0.9159
prose       4096  fourth 49.51 same 0.9165 | fourth_original 47.07 (-2.44 +- 0.39) same 0.9175
code        2048  fourth 74.43 same 0.9370 | fourth_original 72.56 (-1.86 +- 0.75) same 0.9404
langs       2560  fourth 42.95 same 0.8883 | fourth_original 38.69 (-4.27 +- 0.29) same 0.8938
all        11261  fourth 74.85 same 0.9191 | fourth_original 74.23 (-0.63 +- 0.22) same 0.9196
frame       3169  fourth 30.08 same 0.9230 | fourth_original 29.37 (-0.71 +- 0.11) same 0.9211
document    2265  fourth 243.45 same 0.8477 | fourth_original 243.52 (+0.07 +- 0.97) same 0.8517
reply       5827  fourth 33.67 same 0.9447 | fourth_original 32.81 (-0.85 +- 0.17) same 0.9453
```

## Attention by a sample against all slots (lots; the reference has 65,536)

```
all     6000 places 0: KL x 1000 0.58, same first word 0.9932, text +0.44, states 1.6e-03 | 1024: KL x 1000 0.94, same first word 0.9922, text -1.32, states 2.8e-03 | 2048: KL x 1000 0.74, same first word 0.9930, text -0.88, states 2.3e-03
code     750 places 0: KL x 1000 0.61, same first word 0.9973, text -1.13, states 1.1e-03 | 1024: KL x 1000 0.89, same first word 0.9933, text -1.87, states 2.3e-03 | 2048: KL x 1000 0.65, same first word 0.9973, text -1.44, states 1.7e-03
edit     300 places 0: KL x 1000 0.88, same first word 0.9800, text +2.31, states 2.2e-03 | 1024: KL x 1000 1.11, same first word 0.9900, text -2.05, states 2.7e-03 | 2048: KL x 1000 1.33, same first word 0.9800, text +1.04, states 2.4e-03
json     300 places 0: KL x 1000 0.29, same first word 1.0000, text +0.28, states 3.1e-03 | 1024: KL x 1000 0.49, same first word 0.9900, text +0.32, states 5.1e-03 | 2048: KL x 1000 0.36, same first word 0.9967, text -0.66, states 4.0e-03
math    1500 places 0: KL x 1000 0.22, same first word 0.9980, text -0.54, states 1.3e-03 | 1024: KL x 1000 0.42, same first word 0.9947, text -0.39, states 2.4e-03 | 2048: KL x 1000 0.28, same first word 0.9953, text -0.34, states 2.0e-03
text    3150 places 0: KL x 1000 0.74, same first word 0.9905, text +1.11, states 1.7e-03 | 1024: KL x 1000 1.22, same first word 0.9911, text -1.73, states 2.9e-03 | 2048: KL x 1000 0.97, same first word 0.9917, text -1.21, states 2.4e-03
1024 - 0: KL x 1000 +0.36 +- 0.05 over 40 replies
2048 - 0: KL x 1000 +0.17 +- 0.04 over 40 replies
2048 - 1024: KL x 1000 -0.19 +- 0.04 over 40 replies
```

