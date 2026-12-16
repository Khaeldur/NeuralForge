# FFN svorių keitimas per „Apple Neural Engine“

2026-12-15 · „Apple M3 Ultra“ · macOS 26.2 · Apple Clang 17.0.0 · „NeuralForge“ `859c77f`

**W1, W2 ir W3 galima pakeisti neperkompiliuojant ANE programos.** Pirmasis skaičiavimas su naujais svoriais jau atitiko naują FP32 etaloną. Tikslumo kriterijų pavyko pasiekti bandymo metu pakeitus sigmoidės skaičiavimo būdą. Mokymo failai liko nepakeisti.

## Kiek laiko sutaupyta

Lentelėje kiekvienam režimui susumuoti trys atskiri paleidimai. Kiekviename buvo 6 poros po 2 svorių rinkinius, po 10 skirtingų įvesčių rinkiniui. Tai sudaro 360 vieno FFN sluoksnio vykdymų kiekvienam variantui kiekvienoje eilutėje. Abu variantai naudojo tą pačią sigmoidės formulę su `tanh`. Dinaminio varianto W1 ir W3 matricas transponavo CPU per „Accelerate“ `vDSP_mtrans`.

| Dinaminės programos naudojimas | Statinio varianto kompiliavimai | Dinaminio varianto kompiliavimai | Visa statinio trukmė | Visa dinaminio trukmė | Trukmių santykis |
| --- | ---: | ---: | ---: | ---: | ---: |
| Viena programa dviem rinkiniams | 36 | 18 | 11 910,17 ms | 5 535,41 ms | 2,15× |
| Viena programa visiems 12 rinkinių per paleidimą | 36 | 3 | 9 035,24 ms | 1 031,30 ms | 8,76× |

**Kompiliavimo trukmė svyravo.** Pirmo režimo atskirų paleidimų santykiai buvo 2,18×, 2,37× ir 1,91×. Antro režimo – 6,10×, 11,81× ir 7,77×. Kiekvienas santykis lygina to paties paleidimo statinį ir dinaminį variantus. Skirtingų eilučių statinio varianto laikai taip pat skiriasi.

| Viena programa 12 rinkinių, trijų paleidimų suma | Statinis | Dinaminis |
| --- | ---: | ---: |
| MIL teksto ir svorių paruošimas | 18,07 ms | 55,41 ms |
| Kompiliavimas, įkėlimas, „IOSurface“ ir užklausos sukūrimas | 8 610,14 ms | 642,71 ms |
| Jau įkeltų programų vykdymas su CPU darbu ir kopijavimu | 287,36 ms | 323,28 ms |
| Iš jų sinchroniniai ANE iškvietimai | 222,85 ms | 226,36 ms |
| Programų iškėlimas ir laikinosios vietos atlaisvinimas | 119,50 ms | 9,89 ms |

Jau įkeltų programų vykdymas užtruko **0,798 ms statiniam ir 0,898 ms dinaminiam** variantui vidutiniškai. Spartą lėmė sumažėjęs kompiliavimų skaičius. Bendra trukmė matuota nuo paruošimo pradžios iki išteklių atlaisvinimo, įskaitant nedideles lentelėje atskirai neišskirtas sąnaudas. Į ją neįtraukti bendrų duomenų generavimas, FP32 etalonas ir rezultatų tikrinimas. Visos programos laiką su patikromis rodo `program_ms`.

## Tikslumo patikra

Iš anksto pasirinkta **0,5 % santykinės L2 paklaidos riba** kiekvienai tikrinamai matricai ir išvesties pokyčiui. [Pirmame bandyme](ffn-weights-original-2026-12-15.txt) jos neįveikė nė vienas variantas. Pradinio kodo dviejų paleidimų trukmių santykiai skyrėsi net kryptimi – 0,39× ir 3,27×. Abu paleidimai pažymėti `FAIL`.

Kad nustatyčiau, kur atsiranda paklaida, „SwiGLU“ reikšmes perskaičiavau CPU iš tų pačių ANE grąžintų h1 ir h3. Dinaminio varianto vietinė paklaida siekė 0,819 %. Bandymo atmintyje abiejų MIL programų `sigmoid(x)` pakeičiau matematiškai lygiaverte `0.5 + 0.5 * tanh(0.5 * x)` išraiška. Vietinė paklaida sumažėjo iki 0,0763 %. Atskirame paleidime su šia formule ir įprastu transponavimu tikslumo patikra taip pat pavyko.

| Blogiausia paklaida prieš FP32 | Pradinis statinis | Pradinis dinaminis | Statinis su tanh | Dinaminis su tanh |
| --- | ---: | ---: | ---: | ---: |
| Galutinės išvesties santykinė L2 | 0,593 % | 0,591 % | 0,0931 % | 0,0782 % |
| FFN šakos be liekamosios jungties santykinė L2 | 0,828 % | 0,825 % | 0,1296 % | 0,1087 % |
| Išvesties pokyčio B − A santykinė L2 | 0,825 % | 0,822 % | 0,1293 % | 0,1064 % |
| Galutinės išvesties didžiausia absoliučioji | 0,02663 | 0,02626 | 0,00604 | 0,00377 |

Paklaidos tikrintos kiekvienam iš 10 įvedinių atskirai su abiem svorių rinkiniais. Tikrinami visi galutinės išvesties, normalizuotos įvesties, h1, h3 ir „SwiGLU“ elementai. FFN šakos paklaida skaičiuojama iš abiejų išvesčių atėmus pradinę įvestį. Taip pat lyginamas to paties įvedinio rezultato pokytis su FP32 pokyčiu. Kiekvieno rinkinio B papildomų kompiliavimų skaičius dinaminiame variante buvo 0. Skaičiuoti tiesioginiai sėkmingi programos kvietimai kompiliuoti ir įkelti per projekto sąsają. Vidinė sistemos talpykla nekontroliuota.

## Kaip pakartoti

Iš projekto šakninio katalogo kompiuteryje su prieiga prie ANE galima vykdyti šias komandas.

```sh
make -C benchmarks run-ane-weights
make -C benchmarks run-ane-weights-reuse
make -C benchmarks run-ane-weights-original
```

Trečioji komanda palieka pradines MIL programas. Šiame kompiuteryje ji baigėsi nenuliniu kodu dėl tikslumo ribos. Vien sigmoidės pakeitimo poveikį galima tikrinti su `./benchmarks/build/ffn_weights --tanh`.

[Matavimo programa](ffn_weights.m) naudoja [CLI statinį generatorių](../vendor/ANE/training/stories_mil.h#L75) per [atskirą kompiliavimo vienetą](ffn_static.m) ir [dinaminį generatorių](../vendor/ANE/training/training_dynamic/mil_dynamic.h#L261). Abiem atvejais „Stories 110M“ matmenys yra 768 × 2048, sekos ilgis 256. Duomenys sintetiniai, `xorshift32` sėklos 42–47. Vienoje poroje įvestys ir normalizacijos svoriai sutampa, keičiasi W1, W2 ir W3. ANE skaičiuoja FP16, CPU etalonas naudoja FP32. Statiniame variante ANE atlieka RMSNorm, CPU prideda liekamąją jungtį. Dinaminiame variante šie darbai sukeisti. Variantų vykdymo eilė kaitaliojama kas porą.

[Visi aštuoni paleidimai su papildoma „SwiGLU“ patikra](ffn-weights-2026-12-15.txt) pateikti chronologine tvarka. Pirmosios lentelės pirmą eilutę atitinka `tanh=1 reuse_across_pairs=0 vdsp=1`, antrą – `tanh=1 reuse_across_pairs=1 vdsp=1`. Išmatuota tik vieno FFN sluoksnio tiesioginė eiga. Prieš sprendžiant dėl integravimo verta tokiu pačiu būdu patikrinti atgalinės eigos gradientus su pasikeitusiais svoriais.
