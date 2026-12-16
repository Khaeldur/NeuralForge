# Tiesioginis dW1, dW2 ir dW3 kaupimas iš ANE FP16 į FP32

2026-12-16 · „Apple M3 Ultra“ · macOS 26.2 · „NeuralForge“ `859c77f`

**Pašalinus tarpines FP32 matricas, visa FFN eiga sutrumpėjo 10,60 %.** Kai pirmos grupės rezultatai iškart užpildė galutines sumas, bendras sutaupymas pasiekė **13,55 %** (8,2680 → 7,1475 ms). Visos šešios išvestys tarp variantų sutapo bitų tikslumu.

## Kas pasikeitė

Visi variantai naudoja [ankstesnį gpacked16 išdėstymą](ffn-gate.md). Viena ANE programa grąžina dvi iš eilės einančias FP16 matricas `[dW1, dW3]`, kita grąžina `dW2`. Kiekvienoje yra 1 572 864 reikšmės. [Kaupimo kodas](ffn_stability.h) atkuria kiekvienos grupės mastelį ir prideda jos gradientus prie galutinių FP32 sumų.

- `gpacked16` yra kontrolė. CPU išplečia visą ANE išvestį į laikiną FP32 buferį. Po to `vDSP_vsma` grąžina mastelį ir prideda reikšmes prie sumos. Tas pats 12 MiB buferis naudojamas ir 6 MiB dydžio `dW2` rezultatui.
- `sum16` užrakina ANE išvestį skaitymui ir po aštuonias FP16 reikšmes išplečia NEON registruose. Dvi FP32 daugybos su sudėtimi instrukcijos prideda jas prie sumų. `dW1` ir `dW3` perskaitomi vienu užrakinimu, `dW2` atskirai. Kaip ir kontrolėje, sumos prieš pirmą grupę nunulinamos.
- `first16` pirmoje grupėje naudoja nulį registre vietoje ankstesnės sumos. Taip iš karto užpildo visas tris matricas, išlaikydamas tą pačią operacijų tvarką ir nulio ženklą. Likusios grupės kaupiamos kaip `sum16`.

Abu tiesioginiai variantai atskirame paleidime [nebeskiria 12 MiB laikino buferio](ffn_chain.h). Palyginimo procese šis buferis lieka tik kontrolei. Vienai grupei išvengiama 18 MiB tarpinių FP32 įrašų ir vėlesnio jų skaitymo. `first16` papildomai išvengia vieno 18 MiB nunulinimo kiekvienai įvesčiai. Tai programos duomenų kiekiai. Fizinio atminties srauto nematavome. Galutinės sumos ir FP32 etalonas išlieka.

## Trukmė

Dviejų paleidimų vidurkiai vienai įvesčiai. Sutaupymas apskaičiuotas nuo tame pačiame bandyme matuoto `gpacked16`. Rodikliai suapvalinti atskirai.

| Etapas | `gpacked16` | `sum16` | `first16` | Kiek sutaupė `first16` |
| --- | ---: | ---: | ---: | ---: |
| Pradinis svorių gradientų sumų nunulinimas | 0,1019 ms | 0,1023 ms | nėra | 100 % |
| `dW1` ir `dW3` nuskaitymas bei kaupimas | 1,0415 ms | 0,5287 ms | 0,4413 ms | 57,63 % |
| `dW2` nuskaitymas bei kaupimas | 0,5248 ms | 0,2686 ms | 0,2206 ms | 57,97 % |
| Visų trijų nuskaitymas bei kaupimas | 1,5663 ms | 0,7973 ms | 0,6619 ms | 57,74 % |
| **Visų trijų kaupimas su nunulinimu** | **1,6683 ms** | **0,8996 ms** | **0,6619 ms** | **60,32 %** |
| Visi šeši gradientai | 6,8341 ms | 5,9594 ms | 5,7158 ms | 16,36 % |
| **Visa FFN eiga** | **8,2680 ms** | **7,3912 ms** | **7,1475 ms** | **13,55 %** |

`first16` sutaupė vidutiniškai 1,1205 ms visai eigai. Iš jų 1,0064 ms tenka svorių gradientų sumų paruošimui, nuskaitymui ir kaupimui. Likusį skirtumą sudarė kiti etapai, įskaitant ANE kvietimų trukmės svyravimą. Pereinant nuo `sum16` prie `first16` papildomai sutaupyta 0,2437 ms (3,30 %).

Nuskaitymas ir kaupimas matuoti nuo sinchroninio ANE kvietimo pabaigos iki paskutinio atitinkamos grupės svorių gradientų įrašymo į FP32 sumas. Įtrauktas buferių užrakinimas ir atrakinimas. CSV laukai `dw13_sum_ms` ir `dw2_sum_ms` apima ir kontrolės laikinų matricų užpildymą (`dw_stage_ms`, vidutiniškai 0,5761 ms). Pridedant `dw_zero_ms` gaunama trukmė su pradiniu nunulinimu. `accumulate_ms` taip pat apima `dx_ffn`, `dh1` ir `dh3` kaupimą, o atskiras kontrolės nuskaitymas į laikiną buferį priskirtas `io_other_ms`.

Visų gradientų trukmė apskaičiuota kaip `total_ms − forward_ms`. Visa eiga matuota nuo RMSNorm pradžios iki galutinių FP32 rezultatų. ANE skaičiuoja sandaugas, CPU atkuria mastelį ir kaupia sumas.

| Faktinės grupės | Kartojimų variantui | Visa eiga su `gpacked16` | Su `sum16` | Su `first16` | Sutaupė `first16` |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1 152 | 5,6350 ms | 5,1311 ms | 4,8590 ms | 13,77 % |
| 2 | 1 008 | 9,8692 ms | 8,7490 ms | 8,5379 ms | 13,49 % |
| 4 | 144 | 18,1234 ms | 15,9669 ms | 15,7233 ms | 13,24 % |

## Pakartojamumas ir tikslumas

| Paleidimas | `gpacked16` | `sum16` | `first16` | Sutaupė `first16` | Visas procesas |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Pirmas](ffn-sum-2026-12-16.csv) | 8,2516 ms | 7,3898 ms | 7,1708 ms | 13,10 % | [66,03 s](ffn-sum-2026-12-16.txt) |
| [Antras](ffn-sum-repeat-2026-12-16.csv) | 8,2844 ms | 7,3926 ms | 7,1242 ms | 14,00 % | [66,43 s](ffn-sum-repeat-2026-12-16.txt) |

Kiekviename procese visiems trims variantams naudotos tos pačios keturios ANE programos. Keičiant svorius perkompiliavimo nebuvo. Kiekvienam iš 192 atvejų [matavimo programa](ffn_stability_time.h) panaudojo visas šešias variantų vykdymo tvarkas. Vienam variantui teko 2 304 vykdymai, 3 744 grupės ir 13 536 ANE kvietimai. Įtraukti visi matavimai. Kompiliavimas, svorių įrašymas, apšilimas, FP32 etalonas, patikros ir išteklių atlaisvinimas įtraukti tik į viso proceso trukmę.

`first16` aplenkė kontrolę 2 275 iš 2 304 porų. Porinio sutaupymo mediana 0,9870 ms (santykinio sutaupymo mediana 12,91 %). Suvidurkinus kiekvienos įvesties 12 kartojimų, pagerėjo 190 iš 192 atvejų.

Visi 6 912 matavimų išlaikė 0,5 % santykinės L2 paklaidos ribą prieš „Accelerate“ FP32 etaloną. Kiekviename trejete abu vėlesni rezultatai lyginti su pirmuoju po mastelio atkūrimo. Sutapo visi 4 608 šešių gradientų palyginimai bitų tikslumu.

| Gradientas | Didžiausia viso tenzoriaus santykinė L2 paklaida |
| --- | ---: |
| `dx_ffn` | 0,1003 % |
| `dh1` | 0,0800 % |
| `dh3` | 0,0937 % |
| `dW1` | 0,0853 % |
| `dW2` | 0,1002 % |
| `dW3` | 0,0983 % |

Didžiausia atskiros srities paklaida 0,1038 % (`dW2` išskirties eilutė). Visi numatyti nuliai išliko tikslūs, nebuvo NaN ar begalybių. Atskiri [sum16](ffn-sum-sum16-2026-12-16.csv) ir [first16](ffn-sum-first16-2026-12-16.csv) paleidimai išlaikė po 192 iš 192 atvejų. Atskirame `first16` bandyme prieš kiekvieną įvestį sumos užpildytos NaN, kad išryškėtų netyčinis ankstesnių sumų skaitymas. Visų matuotų atvejų masteliai, paklaidos ir nulių patikros sutapo su [ankstesniu gpacked16 failu](ffn-gate-gpacked16-2026-12-16.csv).

Matuotas vienas FFN sluoksnis su sintetiniais duomenimis. Mokymas nepaleistas, mokymo failai nepakeisti.

## Kaip pakartoti

Iš projekto šaknies „Mac“ kompiuteryje su ANE prieiga galima atskirai patikrinti abu variantus ir pakartoti palyginimą. Paskutinė komanda tikrina išsaugotus matavimus.

```sh
make -C benchmarks run-ane-sum-direct
make -C benchmarks run-ane-sum-first
make -C benchmarks run-ane-sum
python3 benchmarks/ffn_stability_summary.py benchmarks/ffn-sum-2026-12-16.csv benchmarks/ffn-sum-repeat-2026-12-16.csv
```
