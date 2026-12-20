# prereg-v3 score (docs/prereg_v3.md, tag prereg-v3)

Seeds 1-7, exact sign-flip test at one-sided alpha = 0.025. Excluded: none. Readings R1-R18: research/analysis/prereg_v3.py.

## Family A

| ID | Result | Part | Mean | 95% bootstrap | t interval or p | Note |
|---|---|---|---|---|---|---|
| P1 | pass | P1: pass | +0.00044 | [-0.0008741290228708414, 0.0013621159962246157] | [-0.00102469926899988, 0.0019055809872266837] |  |
| P5 | pass | P5: pass | +0.14798 | [0.11416621889386865, 0.18047354698181142] | 0.0078125 | stand-ins: 0 seeds, 0 cells |

| Part | s1 | s2 | s3 | s4 | s5 | s6 | s7 |
|---|---|---|---|---|---|---|---|
| P1 | +0.00174 | +0.00037 | +0.00167 | +0.00198 | +0.00074 | -0.00141 | -0.00200 |
| P5 | +0.19231 | +0.11119 | +0.15836 | +0.07995 | +0.17920 | +0.10568 | +0.20920 |
| B0, c = 1, step 1000 | +0.00164 | +0.00004 | +0.00241 | +0.00328 | +0.00089 | +0.00042 | -0.00120 |
| Px1, c = 1, step 1000 | +0.00164 | +0.00004 | +0.00241 | +0.00328 | +0.00089 | +0.00042 | -0.00120 |
| B0, c = 1, step 1800 | +0.00185 | +0.00069 | +0.00092 | +0.00068 | +0.00058 | -0.00323 | -0.00280 |
| Px1, c = 1, step 1800 | +0.00185 | +0.00069 | +0.00092 | +0.00068 | +0.00058 | -0.00323 | -0.00280 |

## Family B

| ID | Result | Part | Mean | 95% bootstrap | t interval or p | Note |
|---|---|---|---|---|---|---|
| P2 | pass | P2: pass | +0.01896 | [0.015138530166090835, 0.022735825947352812] | 0.0078125 | stand-ins: 0 seeds, 0 cells |
| P3 | pass | P3a: pass | +0.30439 | [0.25123893002928793, 0.32671691596008784] | 0.0078125 |  |
| P3 | pass | P3b: pass | +0.08357 | [0.06054529287670813, 0.09882293298590679] | 0.0078125 |  |
| P4 | pass | P4a: pass | +2.08233 | [2.00983132329124, 2.1533373685555395] | [1.9837196658891258, 2.1809373610106855] |  |
| P4 | pass | P4b: pass | +0.21264 | [0.025069167227102177, 0.31632033867975334] | 0.0234375 |  |

| Part | s1 | s2 | s3 | s4 | s5 | s6 | s7 |
|---|---|---|---|---|---|---|---|
| P2 | +0.01773 | +0.01907 | +0.02100 | +0.01160 | +0.02415 | +0.01238 | +0.02678 |
| P3a | +0.30645 | +0.30068 | +0.33544 | +0.30902 | +0.33169 | +0.20232 | +0.34514 |
| P3b | +0.03614 | +0.06199 | +0.09187 | +0.08042 | +0.11573 | +0.09869 | +0.10014 |
| P4a | +2.05643 | +2.24478 | +2.02385 | +2.13738 | +2.05613 | +2.14780 | +1.90992 |
| P4b | +0.11937 | +0.27562 | +0.35636 | +0.25512 | +0.43619 | -0.18109 | +0.22693 |

## Secondary (no pass/fail)

- S2, beta1 order of the seed-mean pi(c = 10, step 1800), low to high: [0.95, 0.9, 0.8] (means {0.8: 0.8931724253504806, 0.9: 0.8771062105736717, 0.95: 0.8615024281241391}; seeds behind each mean {0.8: 3, 0.9: 3, 0.95: 3}). On the seeds all three share, [1, 2, 3]: [0.95, 0.9, 0.8]
- S3, Y(Bspam_reset) - Y(Bspam_clip) at step 1998: mean +0.02313, 95% bootstrap [0.020357201439993627, 0.02599566732134135], sign-flip p 0.0078125 (no claim); per seed {1: 0.028627939224243004, 2: 0.022415943145752237, 3: 0.023628053665161186, 4: 0.01965908050537113, 5: 0.02781667709350577, 6: 0.017379455566405966, 7: 0.022349433898925852}

## S1: not testable (0 of 27 pairs tested)

Holds if the seed-mean pi differs by less than 0.15 at a matched x_bar (within a factor of 2, every seed) and every two beta2 values have a tested pair.

| Pair | Result | Mean pi difference | 95% bootstrap | x_bar ratio per seed | pi difference per seed |
|---|---|---|---|---|---|
| beta2 0.95 c = 1 vs 0.99 c = 1 (same row) | not testable | None | - | {1: 16.883780462986874, 2: 16.6631091018636, 3: 6.3557508740529025} | {1: 'undefined', 2: 'undefined', 3: 'undefined'} |
| beta2 0.95 c = 1 vs 0.99 c = 22.4 | not testable | +0.69831 | [0.5697377026596235, 0.8268772602972526] | {1: 22788.15684659355, 2: 6167.303764725396, 3: 8363.7400397563} | {1: 0.8268772602972526, 2: 0.5697377026596235, 3: 'undefined'} |
| beta2 0.95 c = 1 vs 0.99 c = 67.1 | not testable | +0.70309 | [0.5609519599042087, 0.8452255369903761] | {1: 147436.52852697525, 2: 41018.248127454666, 3: 54591.636074418224} | {1: 0.8452255369903761, 2: 0.5609519599042087, 3: 'undefined'} |
| beta2 0.95 c = 10 vs 0.99 c = 1 | not testable | None | - | {1: 5.144556722010806, 2: 5.0894763106887, 3: 13.892457651519953} | {1: 'undefined', 2: 'undefined', 3: 'undefined'} |
| beta2 0.95 c = 10 vs 0.99 c = 22.4 (same row) | not testable | +0.03436 | [0.02033774600584959, 0.048719467317038134] | {1: 262.356327854053, 2: 72.72206534644837, 3: 94.72281111346643} | {1: 0.02033774600584959, 2: 0.03401757602045408, 3: 0.048719467317038134} |
| beta2 0.95 c = 10 vs 0.99 c = 67.1 | not testable | +0.03384 | [0.025231833265039194, 0.03832468239086806] | {1: 1697.4126725685016, 2: 483.668688055032, 3: 618.2728310148303} | {1: 0.03868602269897303, 2: 0.025231833265039194, 3: 0.03760200177465811} |
| beta2 0.95 c = 30 vs 0.99 c = 1 | not testable | None | - | {1: 42.217995745515005, 2: 42.42543016569607, 3: 112.14691984076164} | {1: 'undefined', 2: 'undefined', 3: 'undefined'} |
| beta2 0.95 c = 30 vs 0.99 c = 22.4 | not testable | +0.02656 | [0.007945180195901402, 0.04587403511855426] | {1: 31.969945190186444, 2: 8.723947580486062, 3: 11.734006104628286} | {1: 0.007945180195901402, 2: 0.04587403511855426, 3: 0.025857285691044396} |
| beta2 0.95 c = 30 vs 0.99 c = 67.1 (same row) | not testable | +0.02604 | [0.014739820148664373, 0.037088292363139375] | {1: 206.84155229269254, 2: 58.022283344303254, 3: 76.5899690705277} | {1: 0.026293456889024847, 2: 0.037088292363139375, 3: 0.014739820148664373} |
| beta2 0.95 c = 1 vs 0.999 c = 1 (same row) | not testable | None | - | {1: 4944.641437356648, 2: 21051.630041174998, 3: 9661.102264332101} | {1: 'undefined', 2: 'undefined', 3: 'undefined'} |
| beta2 0.95 c = 1 vs 0.999 c = 70.7 | not testable | +0.69347 | [0.5628263315190813, 0.8241123786543213] | {1: 1.2560391649159783, 2: 2.999741936502616, 3: 1.2040071340440068} | {1: 0.8241123786543213, 2: 0.5628263315190813, 3: 'undefined'} |
| beta2 0.95 c = 1 vs 0.999 c = 212 | not testable | +0.66185 | [0.5288455975697124, 0.7948468225619756] | {1: 4.903155003888022, 2: 2.0975350966363004, 3: 7.438946592322944} | {1: 0.7948468225619756, 2: 0.5288455975697124, 3: 'undefined'} |
| beta2 0.95 c = 10 vs 0.999 c = 1 | not testable | None | - | {1: 429489.4106283259, 2: 1785315.0428006314, 3: 853046.3452946146} | {1: 'undefined', 2: 'undefined', 3: 'undefined'} |
| beta2 0.95 c = 10 vs 0.999 c = 70.7 (same row) | not testable | +0.02026 | [0.016598600711403694, 0.027106204879911888] | {1: 109.09901708752523, 2: 254.39761164732593, 3: 73.33594408599542} | {1: 0.017572864362918272, 2: 0.027106204879911888, 3: 0.016111468885646407} |
| beta2 0.95 c = 10 vs 0.999 c = 212 | not testable | -0.01408 | [-0.023681454340165442, -0.008480583289447194] | {1: 17.715035768793232, 2: 40.43150418429493, 3: 11.869556901042161} | {1: -0.01169269172942744, 2: -0.006874529069457069, 3: -0.023681454340165442} |
| beta2 0.95 c = 30 vs 0.999 c = 1 | not testable | None | - | {1: 3524537.3100995272, 2: 14882230.32162134, 3: 6886220.02714855} | {1: 'undefined', 2: 'undefined', 3: 'undefined'} |
| beta2 0.95 c = 30 vs 0.999 c = 70.7 | not testable | +0.01246 | [-0.002773708975908192, 0.03896266397801207] | {1: 895.3039276512683, 2: 2120.636279335194, 3: 592.0047013394269} | {1: 0.005180298552970086, 2: 0.03896266397801207, 3: -0.006750712740347331} |
| beta2 0.95 c = 30 vs 0.999 c = 212 (same row) | not testable | -0.02188 | [-0.039057509823897996, 0.004981930028643111] | {1: 145.37565530548503, 2: 337.0334888213161, 3: 95.81704545854038} | {1: -0.024085257539375626, 2: 0.004981930028643111, 3: -0.04654363596615918} |
| beta2 0.99 c = 1 vs 0.999 c = 1 (same row) | not testable | None | - | {1: 83484.2404965175, 2: 350785.60814816825, 3: 61403.55916084323} | {1: 'undefined', 2: 'undefined', 3: 'undefined'} |
| beta2 0.99 c = 1 vs 0.999 c = 70.7 | not testable | None | - | {1: 21.206689513354746, 2: 49.98502716537868, 3: 5.278831573618066} | {1: 'undefined', 2: 'undefined', 3: 'undefined'} |
| beta2 0.99 c = 1 vs 0.999 c = 212 | not testable | None | - | {1: 3.4434523178644474, 2: 7.944138397772363, 3: 1.1704276551637895} | {1: 'undefined', 2: 'undefined', 3: 'undefined'} |
| beta2 0.99 c = 22.4 vs 0.999 c = 1 | not testable | None | - | {1: 112679264.62464905, 2: 129831797.20654479, 3: 80802947.83637466} | {1: 'undefined', 2: 'undefined', 3: 'undefined'} |
| beta2 0.99 c = 22.4 vs 0.999 c = 70.7 (same row) | not testable | -0.01409 | [-0.03260799843139173, -0.004147044808801607] | {1: 28622.817495569696, 2: 18500.31973819723, 3: 6946.58677948548} | {1: -0.002764881642931316, 2: -0.0069113711405421885, 3: -0.03260799843139173} |
| beta2 0.99 c = 22.4 vs 0.999 c = 212 | not testable | -0.04844 | [-0.07240092165720358, -0.0349843268534884] | {1: 4647.651732103794, 2: 2940.2624893454968, 3: 1124.3177963379587} | {1: -0.03203043773527703, 2: -0.040892105089911146, 3: -0.07240092165720358} |
| beta2 0.99 c = 67.1 vs 0.999 c = 1 | not testable | None | - | {1: 729020768.3344973, 2: 863500984.5162947, 3: 527415378.8921559} | {1: 'undefined', 2: 'undefined', 3: 'undefined'} |
| beta2 0.99 c = 67.1 vs 0.999 c = 70.7 | not testable | -0.01358 | [-0.02136474137135939, 0.001874371614872694] | {1: 185186.05416913284, 2: 123044.15906979567, 3: 45341.6217651937} | {1: -0.02111315833605476, 2: 0.001874371614872694, 3: -0.021490532889011704} |
| beta2 0.99 c = 67.1 vs 0.999 c = 212 (same row) | not testable | -0.04792 | [-0.057648542219349196, -0.03210636233449626] | {1: 30069.726208953925, 2: 19555.452584909464, 3: 7338.624548098955} | {1: -0.05037871442840047, 2: -0.03210636233449626, 3: -0.061283456114823553} |
| beta2 0.95 c = 1 vs 0.99 c = 1 (ten memories, not counted) | not testable | None | - | {1: 16.211144377303388, 2: 76.18753605598918, 3: 18.204805051569743} | {1: 'undefined', 2: 'undefined', 3: 'undefined'} |
| beta2 0.95 c = 10 vs 0.99 c = 22.4 (ten memories, not counted) | not testable | -0.01903 | [-0.07025992221989807, 0.025497823978259282] | {1: 5.346821276785368, 2: 7.727219511780713, 3: 1.3777916955735396} | {1: -0.07025992221989807, 2: 0.025497823978259282, 3: -0.012315792546042537} |
| beta2 0.95 c = 30 vs 0.99 c = 67.1 (ten memories, not counted) | not testable | -0.01194 | [-0.014669927609130847, -0.006555898678591743] | {1: 6.655464423571972, 2: 10.257564266827641, 3: 1.7953919553828301} | {1: -0.006555898678591743, 2: -0.01473734647974867, 3: -0.014535089867895201} |

## v2's hypotheses, seeds 1-4

| ID | Summary | Per seed |
|---|---|---|
| H-A | holds in 4 of 4 seeds | s1: holds, c_star {1000: 1, 1800: 1}; s2: holds, c_star {1000: 1, 1800: 1}; s3: holds, c_star {1000: 1, 1800: 1}; s4: holds, c_star {1000: 1, 1800: 1} |
| H-A2 | holds in 2 of 3 seeds | s1: holds, d [125970.67127017533, 322892.65133965976], sigma [5.6864562706478695e-08, 1.7612571030915137e-08], Y_order fails; s2: fails, d [933009.4644709944, 358893.3023389027], sigma [1.2421323533061759e-08, 2.0979286702094526e-08], Y_order fails; s3: holds, d [406261.30134199467, 411934.0038290844], sigma [2.4678667625992584e-08, 2.586751327625112e-08], Y_order holds |
| H-B | holds in 1 of 4 seeds | s1: fails; s2: holds; s3: fails; s4: fails |
| H-C | holds in 2 of 4 seeds | s1: fails; s2: holds; s3: holds; s4: fails |
| H-D | selective in 4 of 4 seeds | s1: selective; s2: selective; s3: selective; s4: selective |
| H-E | holds in 0 of 4 seeds | s1: fails, closes {1000: {'RML@3': -2.8350208145316174, 'RML-cool@3': -2.5674012401379565, 'RML-sel@3': 0.6404937265290067, 'Bskipstep_det': -4.8343396116552}, 1800: {'RML@3': -1.1717387040497127, 'RML-cool@3': -2.3473949892126154, 'RML-sel@3': -1.7885641729724684, 'Bskipstep_det': -1.2379762777302155}}; s2: fails, closes {1000: {'RML@3': 16.4074251497064, 'RML-cool@3': 40.78946107784342, 'RML-sel@3': -97.46994011976315, 'Bskipstep_det': 9.155688622754491}, 1800: {'RML@3': -0.2281945589449259, 'RML-cool@3': -3.5433086012654, 'RML-sel@3': -0.19554822753549672, 'Bskipstep_det': 0.7302555647157425}}; s3: fails, closes {1000: {'RML@3': 0.5880128306668714, 'RML-cool@3': 0.9289363218754265, 'RML-sel@3': -1.7928322509105983, 'Bskipstep_det': 1.0442776809757832}, 1800: {'RML@3': 0.8803387942060539, 'RML-cool@3': -9.183045846569609, 'RML-sel@3': 0.4204287541783265, 'Bskipstep_det': -4.667447282629688}}; s4: fails, closes {1000: {'RML@3': -0.4216149118880266, 'RML-cool@3': -0.41613225812084753, 'RML-sel@3': 0.6238248341540726, 'Bskipstep_det': -0.21050076454818445}, 1800: {'RML@3': 0.7347652278078907, 'RML-cool@3': -4.209170810523253, 'RML-sel@3': 1.5286309250204477, 'Bskipstep_det': -4.403618737201426}} |
| H-F | holds in 0 of 4 seeds | s1: fails; s2: fails; s3: fails; s4: fails |

## v2's labels, end of the run

An arm "within chaos" (|d| < 2) is never interpreted. Values are in score.json.

| Instance | sigma_chaos (K, from) | Practical size | Below practical size | Within chaos | Other |
|---|---|---|---|---|---|
| s1_b1_0.8 | 5.6864562706478695e-08 (K = 8, s1_b1_0.8) | Px10\|U_v@0, Px10\|cool@0, Px30, Px30\|U_v@0, Px30\|cool@0 | B0, U_mv@0, U_m@0, U_v@0, P+, P-, Px1, Px1\|U_m@0, Px1\|U_v@0, Px1\|U_mv@0, Px1\|cool@0, Px10, Px10\|U_m@0, Px10\|U_mv@0, Px30\|U_m@0, Px30\|U_mv@0 | - | - |
| s1_b1_0.95 | 1.7612571030915137e-08 (K = 8, s1_b1_0.95) | Px10\|U_v@0, Px10\|cool@0, Px30, Px30\|U_v@0, Px30\|cool@0 | B0, U_mv@0, U_m@0, U_v@0, P+, P-, Px1, Px1\|U_m@0, Px1\|U_v@0, Px1\|U_mv@0, Px1\|cool@0, Px10, Px10\|U_m@0, Px10\|U_mv@0, Px30\|U_m@0, Px30\|U_mv@0 | - | - |
| s1_b2_0.95_inj1980 | 9.451210120273746e-09 (K = 8, s1_b2_0.95_inj1980) | Px10, Px10\|U_m@0, Px10\|U_v@0, Px10\|cool@0, Px30, Px30\|U_m@0, Px30\|U_v@0, Px30\|cool@0 | B0, U_mv@0, U_m@0, U_v@0, P+, P-, Px1, Px1\|U_m@0, Px1\|U_v@0, Px1\|U_mv@0, Px1\|cool@0, Px10\|U_mv@0, Px30\|U_mv@0 | - | - |
| s1_b2_0.999_inj1000 | 2.276152796526127e-08 (K = 8, s1_b2_0.999_inj1000) | Px70.7, Px70.7\|U_m@0, Px70.7\|U_v@0, Px70.7\|cool@0, Px212, Px212\|U_m@0, Px212\|U_v@0, Px212\|cool@0 | B0, U_mv@0, U_m@0, U_v@0, P+, P-, Px1, Px1\|U_m@0, Px1\|U_v@0, Px1\|U_mv@0, Px1\|cool@0, Px70.7\|U_mv@0, Px212\|U_mv@0 | - | - |
| s1_b2_0.999_repair | 2.276152796526127e-08 (K = 8, s1_b2_0.999_inj1000) | Bg, Bs, Bvreset, Bspam, Bspam_reset, Badagc | B0, Bskipstep_det, Brollback, Brollback_k, Bskipstep, Bspam_clip, Bzclip, RML@3, RML-cool@3, RML-sel@3, RML2, RML2@win | - | - |
| s1_b2_0.99_inj1000 | 2.203202930278963e-07 (K = 8, s1_b2_0.99_inj1000) | Px1\|cool@0, Px22.4, Px22.4\|U_m@0, Px22.4\|U_v@0, Px22.4\|cool@0, Px67.1, Px67.1\|U_m@0, Px67.1\|U_v@0, Px67.1\|cool@0 | B0, U_mv@0, U_m@0, U_v@0, P+, P-, Px1, Px1\|U_m@0, Px1\|U_v@0, Px1\|U_mv@0, Px22.4\|U_mv@0, Px67.1\|U_mv@0 | - | - |
| s1_b2_0.99_inj1900 | 3.055906031196386e-08 (K = 8, s1_b2_0.99_inj1900) | U_m@0, Px1\|U_m@0, Px22.4, Px22.4\|U_m@0, Px22.4\|U_v@0, Px22.4\|cool@0, Px67.1, Px67.1\|U_m@0, Px67.1\|U_v@0, Px67.1\|cool@0 | B0, U_mv@0, U_v@0, P+, P-, Px1, Px1\|U_v@0, Px1\|U_mv@0, Px1\|cool@0, Px22.4\|U_mv@0, Px67.1\|U_mv@0 | - | - |
| s1_inj1000 | 1.925389510227649e-06 (K = 8, s1_inj1000) | Px10, Px10\|U_m@0, Px10\|U_v@0, Px10\|cool@0, Px30, Px30\|U_m@0, Px30\|U_v@0, Px30\|cool@0 | B0, U_mv@0, U_m@0, U_v@0, P+, P-, Px1, Px1\|U_m@0, Px1\|U_v@0, Px1\|U_mv@0, Px1\|cool@0, Px10\|U_mv@0, Px30\|U_mv@0 | - | - |
| s1_inj1800 | 3.995607611994951e-08 (K = 8, s1_inj1800) | Px10, Px10\|U_m@0, Px10\|U_v@0, Px10\|cool@0, Px30, Px30\|U_m@0, Px30\|U_v@0, Px30\|cool@0 | B0, U_mv@0, U_m@0, U_v@0, P+, P-, Px1, Px1\|U_m@0, Px1\|U_v@0, Px1\|U_mv@0, Px1\|cool@0, Px10\|U_mv@0, Px30\|U_mv@0 | - | - |
| s1_repair_inj1000 | 1.925389510227649e-06 (K = 8, s1_inj1000) | Brollback_k, Bvreset, Bspam, Bspam_reset, Badagc, RML2 | B0, Bg, Bs, Bskipstep_det, Brollback, Bskipstep, Bspam_clip, Bzclip, RML@3, RML-cool@3, RML-sel@3, RML2@win | - | - |
| s1_repair_inj1800 | 3.995607611994951e-08 (K = 8, s1_inj1800) | Bg, Bvreset, Badagc | B0, Bs, Bskipstep_det, Brollback, Brollback_k, Bskipstep, Bspam, Bspam_clip, Bspam_reset, Bzclip, RML@3, RML-cool@3, RML-sel@3, RML2, RML2@win | - | - |
| s2_b1_0.8 | 1.2421323533061759e-08 (K = 8, s2_b1_0.8) | Px10, Px10\|U_v@0, Px10\|cool@0, Px30, Px30\|U_m@0, Px30\|U_v@0, Px30\|cool@0 | B0, U_mv@0, U_m@0, U_v@0, P+, P-, Px1, Px1\|U_m@0, Px1\|U_v@0, Px1\|U_mv@0, Px1\|cool@0, Px10\|U_m@0, Px10\|U_mv@0, Px30\|U_mv@0 | - | - |
| s2_b1_0.95 | 2.0979286702094526e-08 (K = 8, s2_b1_0.95) | Px10\|U_v@0, Px10\|cool@0, Px30, Px30\|U_v@0, Px30\|cool@0 | B0, U_mv@0, U_m@0, U_v@0, P+, P-, Px1, Px1\|U_m@0, Px1\|U_v@0, Px1\|U_mv@0, Px1\|cool@0, Px10, Px10\|U_m@0, Px10\|U_mv@0, Px30\|U_m@0, Px30\|U_mv@0 | - | - |
| s2_b2_0.95_inj1980 | 1.4807200493671073e-08 (K = 8, s2_b2_0.95_inj1980) | Px1\|cool@0, Px10, Px10\|U_m@0, Px10\|U_v@0, Px10\|cool@0, Px30, Px30\|U_m@0, Px30\|U_v@0, Px30\|cool@0 | B0, U_mv@0, U_m@0, U_v@0, P+, P-, Px1, Px1\|U_m@0, Px1\|U_v@0, Px1\|U_mv@0, Px10\|U_mv@0, Px30\|U_mv@0 | - | - |
| s2_b2_0.999_inj1000 | 1.1109969619647234e-08 (K = 8, s2_b2_0.999_inj1000) | Px70.7, Px70.7\|U_m@0, Px70.7\|U_v@0, Px70.7\|cool@0, Px212, Px212\|U_m@0, Px212\|U_v@0, Px212\|cool@0 | B0, U_mv@0, U_m@0, U_v@0, P+, P-, Px1, Px1\|U_m@0, Px1\|U_v@0, Px1\|U_mv@0, Px1\|cool@0, Px70.7\|U_mv@0, Px212\|U_mv@0 | - | - |
| s2_b2_0.999_repair | 1.1109969619647234e-08 (K = 8, s2_b2_0.999_inj1000) | Bg, Bs, Bvreset, Bspam, Bspam_reset, Badagc | B0, Bskipstep_det, Brollback, Brollback_k, Bskipstep, Bspam_clip, Bzclip, RML@3, RML-cool@3, RML-sel@3, RML2, RML2@win | - | - |
| s2_b2_0.99_inj1000 | 1.3243962764912535e-07 (K = 8, s2_b2_0.99_inj1000) | Px22.4, Px22.4\|U_m@0, Px22.4\|U_v@0, Px22.4\|cool@0, Px67.1, Px67.1\|U_m@0, Px67.1\|U_v@0, Px67.1\|cool@0 | B0, U_mv@0, U_m@0, U_v@0, P+, P-, Px1, Px1\|U_m@0, Px1\|U_v@0, Px1\|U_mv@0, Px1\|cool@0, Px22.4\|U_mv@0, Px67.1\|U_mv@0 | - | - |
| s2_b2_0.99_inj1900 | 2.71839004211111e-08 (K = 8, s2_b2_0.99_inj1900) | Px22.4, Px22.4\|U_m@0, Px22.4\|U_v@0, Px22.4\|cool@0, Px67.1, Px67.1\|U_m@0, Px67.1\|U_v@0, Px67.1\|cool@0 | B0, U_mv@0, U_m@0, U_v@0, P+, P-, Px1, Px1\|U_m@0, Px1\|U_v@0, Px1\|U_mv@0, Px1\|cool@0, Px22.4\|U_mv@0, Px67.1\|U_mv@0 | - | - |
| s2_inj1000 | 1.011524367820333e-08 (K = 8, s2_inj1000) | Px10\|U_v@0, Px10\|cool@0, Px30, Px30\|U_m@0, Px30\|U_v@0, Px30\|cool@0 | B0, U_mv@0, U_m@0, U_v@0, P+, P-, Px1, Px1\|U_m@0, Px1\|U_v@0, Px1\|U_mv@0, Px1\|cool@0, Px10, Px10\|U_m@0, Px10\|U_mv@0, Px30\|U_mv@0 | - | - |
| s2_inj1800 | 2.387589344992738e-08 (K = 8, s2_inj1800) | Px10, Px10\|U_v@0, Px10\|cool@0, Px30, Px30\|U_v@0, Px30\|cool@0 | B0, U_mv@0, U_m@0, U_v@0, P+, P-, Px1, Px1\|U_m@0, Px1\|U_v@0, Px1\|U_mv@0, Px1\|cool@0, Px10\|U_m@0, Px10\|U_mv@0, Px30\|U_m@0, Px30\|U_mv@0 | - | - |
| s2_repair_inj1000 | 1.011524367820333e-08 (K = 8, s2_inj1000) | Bvreset, Bspam, Bspam_reset, RML2 | B0, Bg, Bs, Bskipstep_det, Brollback, Brollback_k, Bskipstep, Bspam_clip, Bzclip, Badagc, RML@3, RML-cool@3, RML-sel@3, RML2@win | - | - |
| s2_repair_inj1800 | 2.387589344992738e-08 (K = 8, s2_inj1800) | Bvreset | B0, Bg, Bs, Bskipstep_det, Brollback, Brollback_k, Bskipstep, Bspam, Bspam_clip, Bspam_reset, Bzclip, Badagc, RML@3, RML-cool@3, RML-sel@3, RML2, RML2@win | - | - |
| s3_b1_0.8 | 2.4678667625992584e-08 (K = 8, s3_b1_0.8) | Px10, Px10\|U_v@0, Px10\|cool@0, Px30, Px30\|U_m@0, Px30\|U_v@0, Px30\|cool@0 | B0, U_mv@0, U_m@0, U_v@0, P+, P-, Px1, Px1\|U_m@0, Px1\|U_v@0, Px1\|U_mv@0, Px1\|cool@0, Px10\|U_m@0, Px10\|U_mv@0, Px30\|U_mv@0 | - | - |
| s3_b1_0.95 | 2.586751327625112e-08 (K = 8, s3_b1_0.95) | Px10, Px10\|U_v@0, Px10\|cool@0, Px30, Px30\|U_v@0, Px30\|cool@0 | B0, U_mv@0, U_m@0, U_v@0, P+, P-, Px1, Px1\|U_m@0, Px1\|U_v@0, Px1\|U_mv@0, Px1\|cool@0, Px10\|U_m@0, Px10\|U_mv@0, Px30\|U_m@0, Px30\|U_mv@0 | - | - |
| s3_b2_0.95_inj1980 | 1.9742934005181458e-08 (K = 8, s3_b2_0.95_inj1980) | Px10, Px10\|U_m@0, Px10\|U_v@0, Px10\|cool@0, Px30, Px30\|U_m@0, Px30\|U_v@0, Px30\|cool@0 | B0, U_mv@0, U_m@0, U_v@0, P+, P-, Px1, Px1\|U_m@0, Px1\|U_v@0, Px1\|U_mv@0, Px1\|cool@0, Px10\|U_mv@0, Px30\|U_mv@0 | - | - |
| s3_b2_0.999_inj1000 | 1.1327123129105275e-08 (K = 8, s3_b2_0.999_inj1000) | Px70.7, Px70.7\|U_m@0, Px70.7\|U_v@0, Px70.7\|cool@0, Px212, Px212\|U_m@0, Px212\|U_v@0, Px212\|cool@0 | B0, U_mv@0, U_m@0, U_v@0, P+, P-, Px1, Px1\|U_m@0, Px1\|U_v@0, Px1\|U_mv@0, Px1\|cool@0, Px70.7\|U_mv@0, Px212\|U_mv@0 | - | - |
| s3_b2_0.999_repair | 1.1327123129105275e-08 (K = 8, s3_b2_0.999_inj1000) | Bg, Bs, Bvreset, Bspam, Bspam_reset, Badagc | B0, Bskipstep_det, Brollback, Brollback_k, Bskipstep, Bspam_clip, Bzclip, RML@3, RML-cool@3, RML-sel@3, RML2, RML2@win | - | - |
| s3_b2_0.99_inj1000 | 3.077091071709621e-08 (K = 8, s3_b2_0.99_inj1000) | Px22.4, Px22.4\|U_m@0, Px22.4\|U_v@0, Px22.4\|cool@0, Px67.1, Px67.1\|U_m@0, Px67.1\|U_v@0, Px67.1\|cool@0 | B0, U_mv@0, U_m@0, U_v@0, P+, P-, Px1, Px1\|U_m@0, Px1\|U_v@0, Px1\|U_mv@0, Px1\|cool@0, Px22.4\|U_mv@0, Px67.1\|U_mv@0 | - | - |
| s3_b2_0.99_inj1900 | 2.218336315411846e-08 (K = 8, s3_b2_0.99_inj1900) | U_m@0, Px1\|U_m@0, Px22.4, Px22.4\|U_m@0, Px22.4\|U_v@0, Px22.4\|cool@0, Px67.1, Px67.1\|U_m@0, Px67.1\|U_v@0, Px67.1\|cool@0 | B0, U_mv@0, U_v@0, P+, P-, Px1, Px1\|U_v@0, Px1\|U_mv@0, Px1\|cool@0, Px22.4\|U_mv@0, Px67.1\|U_mv@0 | - | - |
| s3_inj1000 | 1.974293409711666e-08 (K = 8, s3_inj1000) | Px10, Px10\|U_v@0, Px10\|cool@0, Px30, Px30\|U_m@0, Px30\|U_v@0, Px30\|cool@0 | B0, U_mv@0, U_m@0, U_v@0, P+, P-, Px1, Px1\|U_m@0, Px1\|U_v@0, Px1\|U_mv@0, Px1\|cool@0, Px10\|U_m@0, Px10\|U_mv@0, Px30\|U_mv@0 | - | - |
| s3_inj1800 | 1.7473704934281238e-08 (K = 8, s3_inj1800) | Px10, Px10\|U_m@0, Px10\|U_v@0, Px10\|cool@0, Px30, Px30\|U_m@0, Px30\|U_v@0, Px30\|cool@0 | B0, U_mv@0, U_m@0, U_v@0, P+, P-, Px1, Px1\|U_m@0, Px1\|U_v@0, Px1\|U_mv@0, Px1\|cool@0, Px10\|U_mv@0, Px30\|U_mv@0 | - | - |
| s3_repair_inj1000 | 1.974293409711666e-08 (K = 8, s3_inj1000) | Bvreset, Bspam, Bspam_reset, RML2 | B0, Bg, Bs, Bskipstep_det, Brollback, Brollback_k, Bskipstep, Bspam_clip, Bzclip, Badagc, RML@3, RML-cool@3, RML-sel@3, RML2@win | - | - |
| s3_repair_inj1800 | 1.7473704934281238e-08 (K = 8, s3_inj1800) | Bg, Brollback_k, Bvreset, RML2 | B0, Bs, Bskipstep_det, Brollback, Bskipstep, Bspam, Bspam_clip, Bspam_reset, Bzclip, Badagc, RML@3, RML-cool@3, RML-sel@3, RML2@win | - | - |
| s4_inj1000 | 2.940649322851628e-05 (K = 8, s4_inj1000) | Px10, Px10\|U_v@0, Px10\|cool@0, Px30, Px30\|U_m@0, Px30\|U_v@0, Px30\|cool@0 | B0, U_mv@0, U_m@0, U_v@0, P+, P-, Px1, Px1\|U_m@0, Px1\|U_v@0, Px1\|U_mv@0, Px1\|cool@0, Px10\|U_m@0, Px10\|U_mv@0, Px30\|U_mv@0 | - | - |
| s4_inj1800 | 2.2761528141360208e-08 (K = 8, s4_inj1800) | Px10\|U_v@0, Px10\|cool@0, Px30, Px30\|U_v@0, Px30\|cool@0 | B0, U_mv@0, U_m@0, U_v@0, P+, P-, Px1, Px1\|U_m@0, Px1\|U_v@0, Px1\|U_mv@0, Px1\|cool@0, Px10, Px10\|U_m@0, Px10\|U_mv@0, Px30\|U_m@0, Px30\|U_mv@0 | - | - |
| s4_repair_inj1000 | 2.940649322851628e-05 (K = 8, s4_inj1000) | Brollback_k, Bvreset, Bspam, Bspam_reset, Badagc, RML2 | B0, Bg, Bs, Bskipstep_det, Brollback, Bskipstep, Bspam_clip, Bzclip, RML@3, RML-cool@3, RML-sel@3, RML2@win | - | - |
| s4_repair_inj1800 | 2.2761528141360208e-08 (K = 8, s4_inj1800) | Bvreset | B0, Bg, Bs, Bskipstep_det, Brollback, Brollback_k, Bskipstep, Bspam, Bspam_clip, Bspam_reset, Bzclip, Badagc, RML@3, RML-cool@3, RML-sel@3, RML2, RML2@win | - | - |
| s5_inj1000 | 2.37736406819029e-08 (K = 8, s5_inj1000) | Px10, Px10\|U_v@0, Px10\|cool@0, Px30, Px30\|U_m@0, Px30\|U_v@0, Px30\|cool@0 | B0, U_mv@0, U_m@0, U_v@0, P+, P-, Px1, Px1\|U_m@0, Px1\|U_v@0, Px1\|U_mv@0, Px1\|cool@0, Px10\|U_m@0, Px10\|U_mv@0, Px30\|U_mv@0 | - | - |
| s5_inj1800 | 1.3902072698653379e-08 (K = 8, s5_inj1800) | Px10, Px10\|U_v@0, Px10\|cool@0, Px30, Px30\|U_v@0, Px30\|cool@0 | B0, U_mv@0, U_m@0, U_v@0, P+, P-, Px1, Px1\|U_m@0, Px1\|U_v@0, Px1\|U_mv@0, Px1\|cool@0, Px10\|U_m@0, Px10\|U_mv@0, Px30\|U_m@0, Px30\|U_mv@0 | - | - |
| s5_repair_inj1000 | 2.37736406819029e-08 (K = 8, s5_inj1000) | Bvreset, Bspam, Bspam_reset, RML2 | B0, Bg, Bs, Bskipstep_det, Brollback, Brollback_k, Bskipstep, Bspam_clip, Bzclip, Badagc, RML@3, RML-cool@3, RML-sel@3, RML2@win | - | - |
| s5_repair_inj1800 | 1.3902072698653379e-08 (K = 8, s5_inj1800) | Bvreset | B0, Bg, Bs, Bskipstep_det, Brollback, Brollback_k, Bskipstep, Bspam, Bspam_clip, Bspam_reset, Bzclip, Badagc, RML@3, RML-cool@3, RML-sel@3, RML2, RML2@win | - | - |
| s6_inj1000 | 8.312963149445801e-08 (K = 8, s6_inj1000) | Px10\|U_v@0, Px10\|cool@0, Px30, Px30\|U_v@0, Px30\|cool@0 | B0, U_mv@0, U_m@0, U_v@0, P+, P-, Px1, Px1\|U_m@0, Px1\|U_v@0, Px1\|U_mv@0, Px1\|cool@0, Px10, Px10\|U_m@0, Px10\|U_mv@0, Px30\|U_m@0, Px30\|U_mv@0 | - | - |
| s6_inj1800 | 1.6713611281876218e-08 (K = 8, s6_inj1800) | Px10\|U_v@0, Px10\|cool@0, Px30, Px30\|U_v@0, Px30\|cool@0 | B0, U_mv@0, U_m@0, U_v@0, P+, P-, Px1, Px1\|U_m@0, Px1\|U_v@0, Px1\|U_mv@0, Px1\|cool@0, Px10, Px10\|U_m@0, Px10\|U_mv@0, Px30\|U_m@0, Px30\|U_mv@0 | - | - |
| s6_repair_inj1000 | 8.312963149445801e-08 (K = 8, s6_inj1000) | Bvreset, Bspam, Bspam_reset, RML2 | B0, Bg, Bs, Bskipstep_det, Brollback, Brollback_k, Bskipstep, Bspam_clip, Bzclip, Badagc, RML@3, RML-cool@3, RML-sel@3, RML2@win | - | - |
| s6_repair_inj1800 | 1.6713611281876218e-08 (K = 8, s6_inj1800) | Bvreset | B0, Bg, Bs, Bskipstep_det, Brollback, Brollback_k, Bskipstep, Bspam, Bspam_clip, Bspam_reset, Bzclip, Badagc, RML@3, RML-cool@3, RML-sel@3, RML2, RML2@win | - | - |
| s7_inj1000 | 3.673724505385414e-08 (K = 8, s7_inj1000) | Px10\|U_v@0, Px10\|cool@0, Px30, Px30\|U_m@0, Px30\|U_v@0, Px30\|cool@0 | B0, U_mv@0, U_m@0, U_v@0, P+, P-, Px1, Px1\|U_m@0, Px1\|U_v@0, Px1\|U_mv@0, Px1\|cool@0, Px10, Px10\|U_m@0, Px10\|U_mv@0, Px30\|U_mv@0 | - | - |
| s7_inj1800 | 1.011524367820333e-08 (K = 8, s7_inj1800) | Px10\|U_v@0, Px10\|cool@0, Px30, Px30\|U_v@0, Px30\|cool@0 | B0, U_mv@0, U_m@0, U_v@0, P+, P-, Px1, Px1\|U_m@0, Px1\|U_v@0, Px1\|U_mv@0, Px1\|cool@0, Px10, Px10\|U_m@0, Px10\|U_mv@0, Px30\|U_m@0, Px30\|U_mv@0 | - | - |
| s7_repair_inj1000 | 3.673724505385414e-08 (K = 8, s7_inj1000) | Bvreset, Bspam, Bspam_reset, RML2 | B0, Bg, Bs, Bskipstep_det, Brollback, Brollback_k, Bskipstep, Bspam_clip, Bzclip, Badagc, RML@3, RML-cool@3, RML-sel@3, RML2@win | - | - |
| s7_repair_inj1800 | 1.011524367820333e-08 (K = 8, s7_inj1800) | Bvreset | B0, Bg, Bs, Bskipstep_det, Brollback, Brollback_k, Bskipstep, Bspam, Bspam_clip, Bspam_reset, Bzclip, Badagc, RML@3, RML-cool@3, RML-sel@3, RML2, RML2@win | - | - |

- Non-survivors: none
- Instances read as missing (R16): none
- Scored as the worst score, 10.8258 nats (R8), by arm and probe: none
- Instances with no Pl_0, or a probe without a value, so Delta==0 is not fully checked (R18): none
