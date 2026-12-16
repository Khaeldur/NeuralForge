# Vienas ANE iškvietimas abiem FFN svorių gradientams

2026-12-15 · „Apple M3 Ultra“ · macOS 26.2 · „NeuralForge“ `859c77f`

**Sujungus `dW1` ir `dW3` ir perdavus pradines matricas be CPU transponavimo, vidutinė visos FFN eigos trukmė sumažėjo nuo 7,868 iki 6,990 ms.** Sutaupyta 0,878 ms (11,15 %) vienai įvesčiai. Visų šešių gradientų rezultatai sutapo bitų tikslumu tarp variantų. 0,5 % santykinės L2 paklaidos ribą prieš FP32 išlaikė visi 192 atvejai.

## Kas sutaupė laiko

Abiem gradientams reikia tos pačios normalizuotos įvesties. [Sujungta programa](ffn_dw13.h) sudeda `dh1` ir `dh3` vieną po kita ir skaičiuoja vieną sandaugą kiekvienai gradiento grupei.

```text
[ dh1 ]             [ dW1 ]
[ dh3 ] × normᵀ  =  [ dW3 ]
4096 × 256          4096 × 768
```

Pirmos 2 048 rezultato eilutės priklauso `dW1`, likusios 2 048 – `dW3`. CPU grąžina kiekvienos grupės pradinį mastelį ir prideda rezultatus FP32 tikslumu. `dW2` skaičiavimo būdas liko toks pats.

| Variantas | Abu dW su duomenų perdavimu | Iš jų ANE kvietimai | Visi gradientai | Visa FFN eiga | Sutaupyta visai eigai |
| --- | ---: | ---: | ---: | ---: | ---: |
| Atskiri kvietimai (`separate`) | 1,990 ms | 0,979 ms | 6,412 ms | 7,868 ms | – |
| Vienas kvietimas, ankstesnis išdėstymas (`stacked`) | 1,446 ms | 0,578 ms | 5,906 ms | 7,361 ms | 6,44 % |
| Vienas kvietimas, pradinės matricos (`direct`) | 1,019 ms | 0,555 ms | 5,527 ms | 6,990 ms | 11,15 % |

Pats sujungimas, išlaikant ankstesnį transponuotą išdėstymą, sutaupė 0,506 ms visai eigai. Leidus ANE atlikti dešiniojo operando transponavimą per `matmul`, papildomai sutaupyta 0,371 ms. Lyginant sparčiausią ir pradinį variantus, dviejų sandaugų trukmė su duomenų perdavimu sumažėjo **48,79 %**, visų gradientų – **13,80 %**. Iš 1 152 tų pačių įvesčių ir kartojimų porų `direct` buvo greitesnis 1 140 kartų.

## Trukmė pagal faktinį grupių skaičių

Visiems trims variantams taikyta ta pati [stabilumo taisyklė](ffn-stability.md), leidžianti iki keturių grupių. Lentelėje lyginami tos pačios eilutės variantai. Skirtingos eilutės apima skirtingas įvestis.

| Grupės | Įvestys × kartojimai | Visi ANE kvietimai vienai įvesčiai | Atskira FFN eiga | Sujungta `direct` | Sutaupyta |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 96 × 6 | 5 → 4 | 5,400 ms | 4,844 ms | 0,557 ms (10,31 %) |
| 2 | 84 × 6 | 9 → 7 | 9,341 ms | 8,266 ms | 1,075 ms (11,50 %) |
| 4 | 12 × 6 | 17 → 13 | 17,293 ms | 15,227 ms | 2,066 ms (11,95 %) |

Per 1 152 vykdymus `dW1` ir `dW3` kvietimų suma sumažėjo nuo 3 744 iki 1 872, visų ANE kvietimų – nuo 8 640 iki 6 768. Bendros FFN trukmių sumos buvo 9 063,39 ms, 8 480,04 ms ir 8 052,43 ms. Lyginant atskirą ir `direct` variantus, 95-asis procentilis sumažėjo nuo 16,570 iki 14,480 ms.

| Vidutinis laikas vienai įvesčiai | Atskiri | Sujungti `stacked` | Sujungti `direct` |
| --- | ---: | ---: | ---: |
| Tiesioginė eiga su RMSNorm ir perdavimu | 1,456 ms | 1,455 ms | 1,463 ms |
| Grupių ir mastelio paruošimas | 0,218 ms | 0,216 ms | 0,217 ms |
| Sinchroniniai ANE gradientų kvietimai | 3,001 ms | 2,610 ms | 2,621 ms |
| Gradientų duomenų perdavimas ir kitos sąnaudos | 2,197 ms | 2,072 ms | 1,685 ms |
| Mastelio grąžinimas ir FP32 sumavimas | 0,996 ms | 1,008 ms | 1,004 ms |

CSV stulpeliai `dw13_ms` ir `dw13_ane_ms` išskiria dviejų sandaugų laiką iš bendrų sąnaudų. Pirmas apima įvesčių paruošimą sandaugoms, kvietimus ir nuskaitymą, antras – vien sinchroninius ANE kvietimus. FP32 sumavimas matuotas atskirai. Vidurkiai ir skirtumai suapvalinti iš nesuapvalintų duomenų.

## Tikslumas ir patikros

[Palyginime](ffn_stability_time.h) panaudotos visos šešios vykdymo eilės tvarkos kiekvienai įvesčiai. Visiems trims variantams buvo bendri svoriai, įvestys, grupių ribos ir masteliai. Kiekvienas iš [3 456 matavimų](ffn-dw13-2026-12-15.csv) po laiko matavimo patikrintas su nepriklausomu CPU FP32 etalonu. Kiekvieno trejeto pirmojo varianto rezultatai tiesiogiai palyginti su likusiais dviem. [Visi 2 304 palyginimai](ffn-dw13-2026-12-15.txt) sutapo bitų tikslumu. Tai rodo variantų tarpusavio atitiktį. Paklaidos prieš FP32 pateiktos lentelėje.

| Gradientas | Blogiausia viso tenzoriaus santykinė L2 paklaida |
| --- | ---: |
| `dx_ffn` | 0,1003 % |
| `dh1` | 0,0800 % |
| `dh3` | 0,0937 % |
| `dW1` | 0,0853 % |
| `dW2` | 0,1002 % |
| `dW3` | 0,0983 % |

Didžiausia atskirai tikrintos srities paklaida siekė 0,1038 %. Rezultatai buvo baigtiniai, visi struktūriniai nuliai tikslūs. [Atskiras `direct` paleidimas](ffn-dw13-direct-2026-12-15.csv) su keturiomis ANE programomis atkartojo visas [ankstesnio stabilumo bandymo](ffn-stability-bands-2026-12-15.csv) tikslumo metrikas.

## Matavimo ribos ir pakartojimas

Trukmė skaičiuota nuo RMSNorm pradžios iki šešių gradientų gavimo CPU. Visi variantai matuoti tame pačiame procese. Šešių palyginimui reikalingų ANE programų paruošimas užtruko 2 270,15 ms, svorių įrašymas 24,22 ms, apšilimas 97,30 ms, išteklių atlaisvinimas 35,06 ms. Šios bendros sąnaudos ir tikslumo patikros į vienos įvesties trukmę neįskaičiuotos. Visas procesas truko 63,38 s. Papildomų kompiliavimų pakeitus svorius nebuvo.

Tai vienas FFN sluoksnis su sintetinėmis įvestimis. Tikro mokymo sparta dar neišmatuota. Mokymo kodas nepakeistas. Iš projekto šaknies kompiuteryje su ANE prieiga galima atskirai tikrinti greičiausią variantą arba pakartoti visą palyginimą.

```sh
make -C benchmarks run-ane-dw13-direct
./benchmarks/build/ffn_backward --time-dw13 > dw13.csv 2> dw13.log
python3 benchmarks/ffn_stability_summary.py dw13.csv
```
