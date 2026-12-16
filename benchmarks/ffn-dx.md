# ANE FFN gradientai be tarpinio dx_ffn ir išankstinio sumų nunulinimo

2026-12-16 · „Apple M3 Ultra“ · macOS 26.2 · „NeuralForge“ `859c77f`

**Visa vieno FFN sluoksnio eiga sutrumpėjo nuo 7,1828 iki 7,0258 ms** (0,1570 ms, 2,19 %, 1,022×). Trijų aktyvacijų gradientų nuskaitymas ir kaupimas su sumų paruošimu sutrumpėjo 35,79 %. Abiejose serijose visi šeši gradientai tarp variantų sutapo bitų tikslumu.

## Kas pasikeitė

Visi variantai naudoja [tiesioginį svorių gradientų kaupimą](ffn-sum.md). [Atgalinės eigos ANE programa](ffn_backward.m) grąžina vieną FP16 paviršių su `[dx_ffn, dh1, dh3]`. [Kaupimo kodas](ffn_stability.h) atkuria kiekvienos grupės mastelį ir kaupia galutinius rezultatus FP32 formatu CPU pusėje.

- `first16` yra kartu matuota kontrolė. Iš pradžių nunulinamos visos trys sumos. CPU išplečia `dx_ffn` į laikiną FP32 matricą, o po `dW1` ir `dW3` skaičiavimo prideda ją prie sumos per `vDSP_vsma`.
- `dx16` iškart skaito `dx_ffn` iš ANE išvesties, išplečia po aštuonias reikšmes NEON registruose ir įrašo sumą. Tai atliekama prieš [įrašant norm į tą pačią vietą](ffn_dw13.h). Likusi FP16 išvestis su `dh1` ir `dh3` lieka nepaliesta, kol ją perskaito bendra `dW1` ir `dW3` programa. Tada CPU sukaupia ir šias dvi sumas.
- `dxfirst16` dar pašalina visų trijų sumų nunulinimą. Pirma grupė atlikdama daugybą su sudėtimi registre naudoja +0 ir užpildo visus elementus. Kitos grupės prideda prie ankstesnės sumos. Išlaikoma ir nulio ženklo elgsena.

Vienai grupei išvengiama 768 KiB laikinos `dx_ffn` matricos įrašymo ir vėlesnio nuskaitymo (768 × 256 FP32). Atskirai paleisti nauji variantai neskiria viso ankstesnio 4,75 MiB laikino `Grad` buferio, kuriame kontrolė naudojo tik `dx_ffn`. Lyginamajame procese buferis paliktas kontrolei. `dxfirst16` papildomai išvengia 4,75 MiB galutinių sumų nunulinimo kiekvienai įvesčiai. Tai programos operacijų apimtis. Fizinio atminties srauto nematavome.

## Trukmė

Dviejų serijų vidurkiai vienai įvesčiai. Skirtumai skaičiuoti prieš suapvalinant.

| Etapas | `first16` | `dx16` | `dxfirst16` | Sutaupė `dxfirst16` prieš `first16` |
| --- | ---: | ---: | ---: | ---: |
| Pradinis trijų sumų nunulinimas | 0,0272 ms | 0,0274 ms | nėra | 100 % |
| `dx_ffn` nuskaitymas ir kaupimas | 0,0706 ms | 0,0372 ms | 0,0325 ms | 53,92 % |
| `dh1` ir `dh3` nuskaitymas ir kaupimas | 0,1970 ms | 0,1843 ms | 0,1567 ms | 20,43 % |
| **Trijų sumų paruošimas ir kaupimas** | **0,2947 ms** | **0,2489 ms** | **0,1892 ms** | **35,79 %** |
| Visų šešių gradientų skaičiavimas | 5,7443 ms | 5,6471 ms | 5,5887 ms | 2,71 % |
| **Visa FFN eiga** | **7,1828 ms** | **7,0872 ms** | **7,0258 ms** | **2,19 %** |

Pašalinus tarpinę matricą, visa eiga sutrumpėjo 0,0956 ms (1,33 %). Perėjus nuo `dx16` prie `dxfirst16`, sutaupyta dar 0,0614 ms (0,87 %). Iš bendro 0,1570 ms skirtumo tiesiogiai išmatuotas sumų paruošimo ir kaupimo pokytis sudarė 0,1055 ms. Tų pačių ANE gradientų programų kvietimų vidurkis irgi skyrėsi (4,4889 → 4,4349 ms), tad viso skirtumo vien CPU kodo pakeitimui priskirti negalima.

Į `dx_stage_ms + dx_sum_ms` įtrauktas išvesties užrakinimas, skaitymas, atrakinimas ir mastelio atkūrimas kaupiant. Kontrolėje `dx_stage_ms` yra laikinos matricos užpildymo laikas, kituose variantuose viskas įeina į `dx_sum_ms`. Pridėjus `dh_final_ms` ir `act_zero_ms`, gaunamas visų trijų sumų paruošimo bei kaupimo laikas. Gradientų skaičiavimas trunka `total_ms − forward_ms`. Visa eiga trunka nuo RMSNorm pradžios iki galutinių FP32 sumų.

| Faktinės grupės | Kartojimų variantui | `first16` | `dx16` | `dxfirst16` | Sutaupė `dxfirst16` |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1 152 | 4,8896 ms | 4,8212 ms | 4,7205 ms | 3,46 % |
| 2 | 1 008 | 8,5414 ms | 8,4456 ms | 8,4266 ms | 1,34 % |
| 4 | 144 | 16,0178 ms | 15,7058 ms | 15,6621 ms | 2,22 % |

## Pakartojamumas

| Serija | `first16` | `dx16` | `dxfirst16` | Sutaupė `dxfirst16` | Visas procesas |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Pirma](ffn-dx-2026-12-16.csv) | 7,1769 ms | 7,0670 ms | 7,0215 ms | 2,17 % | [64,72 s](ffn-dx-2026-12-16.txt) |
| [Antra](ffn-dx-repeat-2026-12-16.csv) | 7,1886 ms | 7,1074 ms | 7,0300 ms | 2,21 % | [65,22 s](ffn-dx-repeat-2026-12-16.txt) |

Abiejuose procesuose [matavimo programa](ffn_stability_time.h) po kartą sukompiliavo keturias bendras ANE programas. Kiekvienai iš 192 sintetinių įvesčių panaudotos visos šešios variantų eilės tvarkos. Vienam variantui teko 2 304 vykdymai, 3 744 grupės ir 13 536 ANE kvietimai. Visų matuotų FFN eigų trukmės sumos atitinkamai 16,549 s, 16,329 s ir 16,187 s. Tik viso proceso laikas apima ir paruošimą, kompiliavimą, svorių įrašymą, apšilimą, etalono skaičiavimą, patikras bei išteklių atlaisvinimą.

`dxfirst16` aplenkė `first16` 1 609 iš 2 304 porų. Porinio sutaupymo mediana 0,1455 ms, santykinio sutaupymo mediana 2,25 %. Suvidurkinus kiekvienos įvesties 12 kartojimų, pagerėjo 171 iš 192 atvejų. Įtraukti visi matavimai.

## Tikslumas

Visi 6 912 matavimų išlaikė 0,5 % santykinės L2 paklaidos ribą prieš „Accelerate“ FP32 etaloną. Kiekvieno trejeto antras ir trečias rezultatai palyginti su pirmu po mastelio atkūrimo. Visi 4 608 šešių gradientų palyginimai sutapo bitų tikslumu.

| Gradientas | Didžiausia viso tenzoriaus santykinė L2 paklaida |
| --- | ---: |
| `dx_ffn` | 0,1003 % |
| `dh1` | 0,0800 % |
| `dh3` | 0,0937 % |
| `dW1` | 0,0853 % |
| `dW2` | 0,1002 % |
| `dW3` | 0,0983 % |

Didžiausia atskiros srities paklaida 0,1038 % (`dW2` išskirties eilutė). Atskiruose [dx16](ffn-dx-dx16-2026-12-16.csv) ir [dxfirst16](ffn-dx-dxfirst16-2026-12-16.csv) paleidimuose išlaikyta po 192/192 atvejų. Kiekvienas jų patikrino 262 978 560 numatytų nulių. Nė vieno klaidingo nulio, NaN ar begalybės rezultatuose. Atskirame `dxfirst16` bandyme prieš kiekvieną įvestį visos šešios sumos iš anksto užpildytos NaN. Visų matavimų masteliai, paklaidos ir nulių patikros sutapo su [ankstesniu first16 rezultatu](ffn-sum-first16-2026-12-16.csv).

Mokymo kodas nepakeistas, modelis nemokytas. Vieno FFN sluoksnio matavimas neparodo teksto generavimo greičio ar kokybės. [Atsakymų kokybės vertinimo plane](atsakymu-kokybe.md) aprašyta, kaip palyginti modelius po vienodo mokymo žetonų skaičiaus.

## Kaip pakartoti

Iš projekto šaknies „Mac“ kompiuteryje su ANE prieiga. Paskutinė komanda tikrina išsaugotus matavimus.

```sh
make -C benchmarks run-ane-dx-direct
make -C benchmarks run-ane-dx-first
make -C benchmarks run-ane-dx
python3 benchmarks/ffn_stability_summary.py benchmarks/ffn-dx-2026-12-16.csv benchmarks/ffn-dx-repeat-2026-12-16.csv
```
