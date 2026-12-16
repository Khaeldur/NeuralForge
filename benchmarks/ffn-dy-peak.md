# Viena dy maksimumo paieška kiekvienai ANE FFN gradientų grupei

2026-12-16 · „Apple M3 Ultra“ · „NeuralForge“ `859c77f` · vienas sintetinis FFN sluoksnis

**Panaudojus jau rastą maksimumą, `dy` paruošimo vidurkis sumažėjo 11,71 %.** Visos FFN eigos pagreitėjimas nepasitvirtino. Per keturias serijas vidutinė trukmė išaugo 3,61 %, nors porinio sutaupymo mediana buvo 8,85 µs. Visi palyginti maksimumai, masteliai ir šeši gradientai sutapo bitų tikslumu.

## Kaip parenkamas mastelis

[Ankstesnis dyscale16](ffn-dy-scale.md) pirmą kartą kvietė `vDSP_maxmgv` prieš skaidant `dy` ir antrą kartą po skaidymo, kad parinktų grupės mastelį. [Naujasis dypeak16](ffn_stability.h) pirmą maksimumą perduoda tiesiai [mastelio skaičiavimo funkcijai](ffn_chain.h).

Jei didžiausia absoliuti reikšmė yra M, atskiriant grupę joje paliekami visi elementai, kurių modulis bent M/16. Taigi didžiausio modulio elementas visada lieka toje grupėje. Jei skaidyti nereikia, reikšmės nesikeičia. Kai M lygus nuliui, mastelis lieka 1. Kiekvienoje kitoje grupėje maksimumas skaičiuojamas iš naujo iš likučio.

Kontrolė atliko 14 976 maksimumo paieškas, `dypeak16` – 7 488. Vienai grupei išvengta vieno 768 KiB FP32 matricos nuskaitymo (768 × 256 reikšmės). Fizinis atminties srautas nematuotas. Abu variantai tebetaiko mastelį FP32 registruose, verčia į FP16 ir įrašo į bendrą atgalinės eigos bei `dW2` buferį.

## Keturių serijų trukmė

Vienos įvesties vidurkiai. Porinio sutaupymo mediana skaičiuota iš tos pačios įvesties gretimų vykdymų skirtumų. Teigiamas sutaupymas reiškia trumpesnę naujo varianto trukmę. Skaičiai suapvalinti atskirai.

| Etapas | `dyscale16` | `dypeak16` | Vidutinis sutaupymas | Porinio sutaupymo mediana |
| --- | ---: | ---: | ---: | ---: |
| Mastelio parinkimas po skaidymo | 14,57 µs | 0,25 µs | 14,32 µs | 14,29 µs |
| Visas `dy` paruošimas su įrašymu | 166,78 µs | 147,25 µs | 19,53 µs | 11,46 µs |
| Visų šešių gradientų skaičiavimas | 4,1358 ms | 4,3139 ms | −0,1781 ms | 0,0148 ms |
| Visa FFN eiga | 5,5719 ms | 5,7728 ms | −0,2009 ms | 0,0089 ms |

`dy` paruošimas sutrumpėjo 4 013 iš 4 608 porų. Santykinio sutaupymo mediana 12,28 %. Visa FFN eiga sutrumpėjo 2 354 iš 4 608 porų. Santykinio sutaupymo mediana 0,17 %. Suminė matuotų FFN eigų trukmė padidėjo nuo 25,675 s iki 26,601 s.

| Serija | `dy` paruošimas, µs, senas → naujas | FFN su `dyscale16` | FFN su `dypeak16` | FFN sutaupymas | Visas procesas |
| --- | ---: | ---: | ---: | ---: | ---: |
| [1](ffn-dy-peak-2026-12-16.csv) | 114,47 → 100,71 | 5,2378 ms | 5,2040 ms | 0,65 % | [37,40 s](ffn-dy-peak-2026-12-16.txt) |
| [2](ffn-dy-peak-2-2026-12-16.csv) | 114,96 → 101,20 | 4,8486 ms | 4,8363 ms | 0,25 % | [36,63 s](ffn-dy-peak-2-2026-12-16.txt) |
| [3](ffn-dy-peak-3-2026-12-16.csv) | 319,75 → 280,96 | 7,4458 ms | 8,2936 ms | −11,39 % | [53,87 s](ffn-dy-peak-3-2026-12-16.txt) |
| [4](ffn-dy-peak-4-2026-12-16.csv) | 117,93 → 106,13 | 4,7552 ms | 4,7573 ms | −0,04 % | [36,28 s](ffn-dy-peak-4-2026-12-16.txt) |

**Trečioje serijoje trukmės labai svyravo.** Ilgiau kaip 40 ms užtruko 20 kontrolės ir 30 naujo varianto vykdymų. Ilgiausias truko 330,60 ms. Kitose serijose tokių vykdymų nebuvo. Trečioje serijoje didžiausias skirtumas teko gradientų kaupimui (1,5202 → 2,1290 ms), nors jo kodas abiem variantams vienodas. Svyravimų priežastis nenustatyta. Visi matavimai palikti. Vien jautrumui įvertinti pirmos, antros ir ketvirtos serijų FFN vidurkiai buvo 4,9472 ir 4,9325 ms (0,30 % trumpiau).

| Faktinės grupės | Porų | `dy` paruošimo porinio sutaupymo mediana | Visos FFN eigos porinio sutaupymo mediana |
| ---: | ---: | ---: | ---: |
| 1 | 2 304 | 7,96 µs | −2,94 µs |
| 2 | 2 016 | 16,92 µs | 34,35 µs |
| 4 | 288 | 33,17 µs | −19,67 µs |

## Matavimo metodas ir tikslumas

[Matavimo programa](ffn_stability_time.h) kiekviename procese naudojo tas pačias keturias ANE programas, paviršius ir FP32 duomenis abiem variantams. Tarp svorių rinkinių perkompiliavimo nebuvo. Kiekvienas iš 12 svorių rinkinių tikrintas su 16 įvesčių tipų, įskaitant išskirtis, nulius ir dalinai užmaskuotas įvestis. Kiekvienai įvesčiai abi vykdymo tvarkos naudotos po tris kartus. Kiekvienam variantui teko po 4 608 vykdymus, 7 488 grupes ir 27 072 ANE kvietimus.

- `dy_select_ms` matuoja mastelio ir jo atvirkštinės reikšmės parinkimą po skaidymo. Kontrolėje į jį įeina ir antroji maksimumo paieška. Naujo varianto intervalas toks trumpas, kad jam įtakos turi pats laiko matavimas.
- `dy_prep_input_ms` apima kopijavimą, pirmąją maksimumo paiešką, grupavimą, mastelio parinkimą, jo taikymą ir FP16 įvedimą iki bendro paviršiaus atrakinimo. Sudėti visų tos įvesties grupių intervalai.
- Visų gradientų trukmė yra `total_ms − forward_ms`. Visa eiga trunka nuo RMSNorm pradžios iki galutinių FP32 sumų. Tik viso proceso laikas papildomai apima kompiliavimą, svorių įrašymą, apšilimą, FP32 etalono skaičiavimą, patikras ir išteklių atlaisvinimą.

Visų 7 488 poromis lygintų grupių maksimumai ir masteliai sutapo bitų tikslumu. Sutapo visi 4 608 šešių galutinių gradientų palyginimai. Visi 9 216 vykdymų išlaikė 0,5 % santykinės L2 paklaidos ribą prieš „Accelerate“ FP32 etaloną.

| Gradientas | Didžiausia viso tenzoriaus santykinė L2 paklaida |
| --- | ---: |
| `dx_ffn` | 0,1003 % |
| `dh1` | 0,0800 % |
| `dh3` | 0,0937 % |
| `dW1` | 0,0853 % |
| `dW2` | 0,1002 % |
| `dW3` | 0,0983 % |

Didžiausia tikrintos srities paklaida 0,1038 % (`dW2` išskirties eilutė). [Atskira patikra](ffn-dy-peak-dypeak16-2026-12-16.csv) išlaikė visus 192 atvejus. [Visos 61 341 696 FP16 įvesties reikšmės](ffn-dy-peak-dypeak16-2026-12-16.txt) sutapo su dviejų žingsnių mastelio taikymo ir konvertavimo rezultatu. Patikrinta 262 978 560 tikėtinų nulių. Nė vieno nukrypimo nuo nulio, NaN ar begalybės rezultatuose. Užregistruoti masteliai, paklaidos ir nulių patikros sutapo su [ankstesniu dyscale16 failu](ffn-dy-scale-dyscale16-2026-12-16.csv).

Mokymo kodas nepakeistas, modelis nemokytas. Vieno sintetinio FFN sluoksnio matavimas neparodo viso modelio mokymo trukmės ar atsakymų kokybės.

## Kaip pakartoti

Iš projekto šaknies „Mac“ kompiuteryje su ANE prieiga. Pirmos dvi komandos paleidžia atskirą patikrą ir vieną porinę seriją. Paskutinė komanda tikrina visas keturias išsaugotas serijas.

```sh
make -C benchmarks run-ane-dy-peak-check
make -C benchmarks run-ane-dy-peak
python3 benchmarks/ffn_stability_summary.py benchmarks/ffn-dy-peak-2026-12-16.csv benchmarks/ffn-dy-peak-2-2026-12-16.csv benchmarks/ffn-dy-peak-3-2026-12-16.csv benchmarks/ffn-dy-peak-4-2026-12-16.csv
```
