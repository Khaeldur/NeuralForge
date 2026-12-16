# FP16 aktyvacijos iš tiesioginės į atgalinę ANE eigą

2026-12-16 · „Apple M3 Ultra“ · macOS 26.2 (25C56) · „NeuralForge“ `859c77f`

**Tiesiogiai susiejus ANE programas, visa FFN eiga sutrumpėjo nuo 7,498 iki 6,952 ms.** Vidutiniškai sutaupyta 0,5455 ms (7,28 %, 1,078 karto greičiau). Po vieną FP16 kopiją kiekvienai įvesčiai darantis variantas sutaupė 4,41 %. Visų šešių gradientų rezultatai sutapo bitų tikslumu.

## Kas pasikeitė

[Tiesioginės eigos programa](../vendor/ANE/training/training_dynamic/mil_dynamic.h#L260-L261) įrašo `[x_next, h1, h3, gate]` į vieną FP16 `IOSurface`. Abiejų aktyvacijų matmenys 2 048 × 256, kartu jos užima 2 MiB. Visuose variantuose išlaikytas [bendras dh1 ir dh3 buferis](ffn-dh.md), FP16 `gate` kopija į `dW2` ir tas pats dinaminis skirstymas iki keturių grupių.

- `shared16` yra iš naujo išmatuotas ankstesnis variantas. CPU kiekvienai įvesčiai perskaito abi aktyvacijas į FP32. Kiekvienai grupei CPU vėl konvertuoja jas į FP16, įrašydamas kartu su `dy`.
- `hcopy16` [nukopijuoja FP16 eilutes](ffn_chain.h) kartą kiekvienai įvesčiai, išlaikydamas ankstesnį atgalinės eigos išdėstymą. Visos grupės naudoja tą pačią aktyvacijų kopiją.
- `hshared16` naudoja [dviejų įvesčių ANE programą](ffn_backward_mil.h). Pirmoje įvestyje yra grupės `dy` ir iš anksto įrašyti svoriai. [Antroji įvestis](ffn_chain.h) susieta su tiesioginės eigos išvestimi. ANE skaito `h1` nuo 768-ojo kanalo ir `h3` nuo 2 816-ojo, skaičiuojant nuo nulio. Abi programos vykdomos nuosekliai. Išvestis išlieka iki paskutinės grupės.

Per 2 304 įvesties vykdymus `shared16` atliko 6 341 787 648 tarpinius aktyvacijų reikšmių konvertavimus, `hcopy16` nukopijavo 4,5 GiB. Su `hshared16` abu programos skaitikliai lygūs nuliui. Skaitikliai apima CPU kodo veiksmus. Vidinis tvarkyklės duomenų judėjimas nematuotas.

## Trukmė

Vidurkiai vienai įvesčiai per du procesus. Kiekvienas variantas apėmė 3 744 grupes ir 13 536 ANE kvietimus. Visa trukmė matuota nuo RMSNorm pradžios iki visų šešių gradientų sukaupimo FP32. Įtrauktos visos įvestys, įskaitant išskirtis ir nulius.

| Etapas | `shared16` | `hcopy16` | `hshared16` |
| --- | ---: | ---: | ---: |
| Vienkartinis h1 ir h3 nuskaitymas arba kopija CPU | 0,0768 ms | 0,2852 ms | nėra |
| Atgalinės eigos įvesties įrašymas visoms grupėms | 0,5651 ms | 0,0813 ms | 0,1034 ms |
| Abu įvesčių paruošimo etapai kartu | 0,6419 ms | 0,3666 ms | 0,1034 ms |
| Atgalinės eigos ANE kvietimai be svorių gradientų | 2,0963 ms | 2,0542 ms | 2,1112 ms |
| Įvesčių paruošimas su šiais kvietimais | 2,7381 ms | 2,4208 ms | 2,2146 ms |
| **Visa FFN eiga** | **7,4979 ms** | **7,1672 ms** | **6,9524 ms** |

Kontroliniame variante `h1`, `h3` ir `dy` įrašomi tame pačiame cikle. Todėl `h_stage_ms + back_input_ms` visuose variantuose apima ir `dy` paruošimą įrašymui į buferį bei buferių užrakinimą. Šis laikas sumažėjo 83,89 %. Pats atgalinės eigos ANE kvietimų laikas padidėjo 0,0150 ms (0,71 %). Skaičiuojant kartu su įvestimis sutaupyta 19,12 %. Visai eigai bendras buferis papildomai sutaupė 0,2148 ms (3,00 %) prieš vienkartinę FP16 kopiją. Lentelės eilutės persidengia, skaičiai suapvalinti atskirai.

| Faktinės grupės | Kartojimų variantui | Visa eiga su `shared16` | Su `hcopy16` | Su `hshared16` | Sutaupė `hshared16` prieš `shared16` |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1 152 | 5,1796 ms | 5,0503 ms | 4,8336 ms | 6,68 % |
| 2 | 1 008 | 8,8750 ms | 8,4586 ms | 8,2406 ms | 7,15 % |
| 4 | 144 | 16,4051 ms | 15,0617 ms | 14,8853 ms | 9,26 % |

## Pakartojamumas ir tikslumas

| Paleidimas | `shared16` | `hcopy16` | `hshared16` | Sutaupyta prieš `shared16` | Visas procesas |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Pirmas](ffn-h-2026-12-16.csv) | 7,6772 ms | 7,3421 ms | 7,1492 ms | 6,88 % | [64,90 s](ffn-h-2026-12-16.txt) |
| [Antras](ffn-h-repeat-2026-12-16.csv) | 7,3187 ms | 6,9922 ms | 6,7556 ms | 7,69 % | [63,71 s](ffn-h-repeat-2026-12-16.txt) |

Kiekvienam iš 192 atvejų [matavimo programa](ffn_stability_time.h) panaudojo visas šešias trijų variantų vykdymo tvarkas. Lyginant tos pačios įvesties to paties kartojimo poras, `hshared16` aplenkė `shared16` 2 122 iš 2 304 kartų. Sutaupyto laiko mediana 0,4681 ms, santykinio sutaupymo mediana 7,33 %. Procesų trukmės papildomai apima programų kompiliavimą, svorių įrašymą, apšilimą, FP32 etaloną, patikras ir išteklių atlaisvinimą. Palyginimui sukompiliuotos penkios ANE programos, atskiram variantui keturios. Keičiant svorius perkompiliavimo nebuvo.

Visi 6 912 matavimų išlaikė 0,5 % ribą prieš „Accelerate“ FP32 etaloną. 4 608 iš 4 608 šešių galutinių FP32 gradientų palyginimų tarp variantų sutapo bitų tikslumu.

| Gradientas | Didžiausia viso tenzoriaus santykinė L2 paklaida |
| --- | ---: |
| `dx_ffn` | 0,1003 % |
| `dh1` | 0,0800 % |
| `dh3` | 0,0937 % |
| `dW1` | 0,0853 % |
| `dW2` | 0,1002 % |
| `dW3` | 0,0983 % |

Didžiausia atskiros srities paklaida 0,1038 % (`dW2` išskirties eilutė). Visi numatyti nuliai išliko tikslūs, nebuvo NaN ar begalybių. Atskiri [FP16 kopijos](ffn-h-hcopy16-2026-12-16.csv) ir [bendros įvesties](ffn-h-hshared16-2026-12-16.csv) paleidimai išlaikė po 192 iš 192 atvejų. Visų matuotų atvejų masteliai ir paklaidos sutapo su [ankstesne patikra](ffn-dh-shared16-2026-12-15.csv).

Matuotas vienas FFN sluoksnis su sintetinėmis įvestimis. Kelių sluoksnių mokymui reikėtų išlaikyti kiekvieno sluoksnio aktyvacijas iki atitinkamos atgalinės eigos arba jas perskaičiuoti. Mokymas nepaleistas, mokymo failai nepakeisti.

## Kaip pakartoti

Iš projekto šaknies „Mac“ kompiuteryje su ANE prieiga galima atskirai patikrinti abu variantus ir pakartoti palyginimą. Paskutinė komanda tikrina išsaugotus matavimus.

```sh
make -C benchmarks run-ane-h-shared
make -C benchmarks run-ane-h-copy
./benchmarks/build/ffn_backward --time-h > h.csv 2> h.log
python3 benchmarks/ffn_stability_summary.py benchmarks/ffn-h-2026-12-16.csv benchmarks/ffn-h-repeat-2026-12-16.csv
```
