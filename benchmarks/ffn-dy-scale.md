# dy mastelio taikymas ir vertimas į FP16 vienu žingsniu

2026-12-16 · „Apple M3 Ultra“ · „NeuralForge“ `859c77f` · vienas sintetinis FFN sluoksnis

**Sujungus operacijas, `dy` paruošimo sutaupymo mediana buvo 11,96 µs.** Santykinio sutaupymo mediana siekė 36,94 %. Visos FFN eigos pokytis mažas ir priklausė nuo serijos. Visų šešių gradientų FP32 sumos sutapo bitų tikslumu.

## Visos šešios serijos

Abu variantus lyginome poromis su ta pačia įvestimi tame pačiame procese. Kiekvienai porai skaičiuotas laiko skirtumas ir atskirai jo santykis su `dyshared16` trukme. Lentelėje pateiktos šių dviejų dydžių medianos.

| Etapas | Sutaupyta laiko | Santykinis sutaupymas | Greitesnių porų iš 6 912 |
| --- | ---: | ---: | ---: |
| Mastelio taikymas ir įvesties paruošimas | 11,96 µs | 36,94 % | 6 815 |
| Visų šešių gradientų skaičiavimas | 11,1 µs | 0,33 % | 3 593 |
| Visa FFN eiga | 11,06 µs | 0,22 % | 3 544 |

| Serija | `dy` paruošimo vidurkis, µs, senas → naujas | FFN vidurkis su `dyshared16` | Su `dyscale16` | FFN sutaupymas | Visas procesas |
| --- | ---: | ---: | ---: | ---: | ---: |
| [1](ffn-dy-scale-2026-12-16.csv) | 37,59 → 23,71 | 5,1282 ms | 5,1213 ms | 0,14 % | [38,00 s](ffn-dy-scale-2026-12-16.txt) |
| [2](ffn-dy-scale-repeat-2026-12-16.csv) | 36,73 → 23,57 | 4,8030 ms | 4,8136 ms | −0,22 % | [36,96 s](ffn-dy-scale-repeat-2026-12-16.txt) |
| [3](ffn-dy-scale-3-2026-12-16.csv) | 86,67 → 100,80 | 10,2997 ms | 10,0170 ms | 2,74 % | [66,91 s](ffn-dy-scale-3-2026-12-16.txt) |
| [4](ffn-dy-scale-4-2026-12-16.csv) | 38,08 → 24,12 | 4,8317 ms | 4,8418 ms | −0,21 % | [37,21 s](ffn-dy-scale-4-2026-12-16.txt) |
| [5](ffn-dy-scale-5-2026-12-16.csv) | 37,19 → 23,64 | 5,2549 ms | 5,2368 ms | 0,34 % | [38,04 s](ffn-dy-scale-5-2026-12-16.txt) |
| [6](ffn-dy-scale-6-2026-12-16.csv) | 38,13 → 23,97 | 5,5083 ms | 5,4905 ms | 0,32 % | [37,85 s](ffn-dy-scale-6-2026-12-16.txt) |

Visų matuotų FFN eigų trukmių sumos buvo 41,271 s ir 40,920 s. Vidurkiai 5,9710 ir 5,9201 ms rodo 0,85 % skirtumą, tačiau jį smarkiai veikė trečioji serija. Joje vienas vykdymas užtruko 415,47 ms. Tuo metu taip pat vykdžiau kompiliatoriaus išvesties patikrą. Tiksli svyravimų priežastis nenustatyta. Visi matavimai palikti. Vien jautrumui įvertinti, likusių penkių serijų FFN vidurkiai yra 5,1052 ir 5,1008 ms (0,09 % skirtumas).

## Du papildomi paleidimai be kitų matavimo komandų

Penktoje ir šeštoje serijose bandymo metu kitų darbų nepaleidau. Abiejų serijų vidurkiai rodo, kokia maža viso sluoksnio laiko dalis tenka šiam veiksmui.

| Etapas | `dyshared16` | `dyscale16` | Sutaupymas |
| --- | ---: | ---: | ---: |
| Mastelio taikymas ir įvesties paruošimas | 37,66 µs | 23,81 µs | 36,78 % |
| Visi šeši gradientai | 3,9755 ms | 3,9569 ms | 0,47 % |
| **Visa FFN eiga** | **5,3816 ms** | **5,3636 ms** | **0,33 %** |

| Grupės | Porų | `dy` paruošimas, µs, senas → naujas | Visa FFN eiga, ms, sena → nauja | FFN sutaupymas |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 1 152 | 23,8 → 15,3 | 3,8008 → 3,7895 | 0,30 % |
| 2 | 1 008 | 45,8 → 29,0 | 6,3195 → 6,3050 | 0,23 % |
| 4 | 144 | 90,9 → 55,6 | 11,4625 → 11,3673 | 0,83 % |

## Kas pasikeitė

[Ankstesnis dyshared16](ffn-dy.md) kiekvienai grupei naudojo `vDSP_vsmul` ir perrašė `dy` matricą mastelį pritaikius FP32 tikslumu. `cvt_f32_f16` dar kartą perskaitė matricą ir užpildė bendrą ANE įvestį.

Naujasis [dyscale16](ffn_chain.h) skaito po aštuonias FP32 reikšmes. CPU NEON registruose jas padaugina iš FP32 mastelio, suapvalina sandaugas į FP16 ir iškart įrašo į `[dy, gate]` pradžią. Atgalinės eigos ir `dW2` programos toliau skaito tą patį `IOSurface`. Mastelį svarbu išlaikyti FP32 formatu. 156 iš 312 grupių naudojo daugiklį 65 536, viršijantį didžiausią baigtinę FP16 reikšmę.

Vienai grupei nebereikia tarpinio 768 KiB įrašymo ir vėlesnio tiek pat duomenų nuskaitymo (768 × 256 FP32). Lieka 384 KiB FP16 įrašas. Pradinės FP32 įvesties kopijavimas, skaidymas į grupes ir mastelio parinkimas nepakeisti. Tai programos duomenų kiekiai. Fizinio atminties srauto nematavome.

## Matavimo metodas

[Porinis matavimas](ffn_stability_time.h) abiem variantams naudoja tas pačias keturias ANE programas, paviršius, svorius ir FP32 duomenis. Kiekviename procese 12 svorių rinkinių derinta su 16 įvesčių tipų, įskaitant išskirtis, nulius ir dalinai užmaskuotas įvestis. Kiekvienam atvejui naudotos abi vykdymo tvarkos po tris kartus. Keičiant svorius perkompiliavimo nebuvo.

- [Bendras intervalas](ffn_stability.h) `dy_scale_input_ms` prasideda parinkus mastelį, baigiasi užpildžius ir atrakinus bendrą įvestį, prieš ANE kvietimą. `dy_scale_ms` rodo tik atskirą `vDSP_vsmul` veiksmą. Naujame variante daugyba įeina į `back_input_ms`. Šie laikai jau įtraukti į bendrą intervalą.
- Visų šešių gradientų trukmė yra `total_ms − forward_ms`. Visa FFN eiga trunka nuo RMSNorm pradžios iki galutinių FP32 sumų. Į ją įeina ir grupių sudarymas bei mastelio parinkimas.
- Visas procesas papildomai apima programų kompiliavimą, svorių įrašymą, apšilimą, FP32 etalono skaičiavimą, tikslumo patikras ir išteklių atlaisvinimą. Skaičiai suapvalinti atskirai.

## Tikslumas

[Atskira patikra](ffn-dy-scale-dyscale16-2026-12-16.csv) išlaikė visus 192 atvejus. Prieš ANE kvietimus patikros kodas po vieną eilutę atkūrė ankstesnį `vDSP_vsmul` ir `cvt_f32_f16` rezultatą. [Visos 61 341 696 FP16 reikšmės iš 312 grupių](ffn-dy-scale-dyscale16-2026-12-16.txt) sutapo bitų tikslumu. Ši patikra nevykdyta matuojant laiką. Patikrinti 262 978 560 tikėtinų nulių. Nė vieno neatitikimo, NaN ar begalybės rezultatuose.

Kiekvienam variantui per šešias serijas teko 6 912 vykdymų, 11 232 grupės ir 40 608 ANE kvietimai. Visi 6 912 porinių galutinių FP32 sumų palyginimų sutapo bitų tikslumu. Visų 13 824 matavimų paklaidos, masteliai ir nulių patikros sutapo su [ankstesniu dyshared16 failu](ffn-dy-dyshared16-2026-12-16.csv).

| Gradientas | Didžiausia viso tenzoriaus santykinė L2 paklaida prieš „Accelerate“ FP32 |
| --- | ---: |
| `dx_ffn` | 0,1003 % |
| `dh1` | 0,0800 % |
| `dh3` | 0,0937 % |
| `dW1` | 0,0853 % |
| `dW2` | 0,1002 % |
| `dW3` | 0,0983 % |

Didžiausia tikrintos srities paklaida 0,1038 % (`dW2` išskirties eilutė). Visos paklaidos mažesnės už 0,5 % ribą. Mokymo failai nepakeisti, modelis nemokytas. Vieno FFN sluoksnio matavimas neparodo viso modelio mokymo trukmės ar atsakymų kokybės.

## Kaip pakartoti

Iš projekto šaknies „Mac“ kompiuteryje su ANE prieiga. Pirmos dvi komandos paleidžia atskirą patikrą ir vieną porinę seriją. Toliau tikrinami visų serijų ir atskirai paskutinių dviejų išsaugoti matavimai.

```sh
make -C benchmarks run-ane-dy-scale-check
make -C benchmarks run-ane-dy-scale
python3 benchmarks/ffn_stability_summary.py benchmarks/ffn-dy-scale-2026-12-16.csv benchmarks/ffn-dy-scale-repeat-2026-12-16.csv benchmarks/ffn-dy-scale-3-2026-12-16.csv benchmarks/ffn-dy-scale-4-2026-12-16.csv benchmarks/ffn-dy-scale-5-2026-12-16.csv benchmarks/ffn-dy-scale-6-2026-12-16.csv
python3 benchmarks/ffn_stability_summary.py benchmarks/ffn-dy-scale-5-2026-12-16.csv benchmarks/ffn-dy-scale-6-2026-12-16.csv
```
