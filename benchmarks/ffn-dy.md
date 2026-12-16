# Vienas dy vertimas į FP16 atgalinei ANE eigai ir dW2

2026-12-16 · „Apple M3 Ultra“ · „NeuralForge“ `859c77f` · vienas sintetinis FFN sluoksnis

**Greičiausias variantas – `dyshared16`.** Vieną kartą per grupę įrašius `dy` į abiejų ANE programų skaitomą `IOSurface`, įvesčių paruošimas sutrumpėjo 77,89 %, o visa eiga – 2,99 % (0,1464 ms, 1,031×). Visi šeši gradientai sutapo su `dxfirst16` bitų tikslumu.

## Bendro buferio matavimas

Dviejų serijų vidurkiai vienai įvesčiai. Kontrolė matuota kartu. Ankstesnėje [dxfirst16 ataskaitoje](ffn-dx.md) tas pats kontrolinis variantas užtruko 7,0258 ms. Absoliučių trukmių tarp skirtingų bandymų skirtumo šiam pakeitimui nepriskiriame.

| Etapas | `dxfirst16` | `dyshared16` | Sutaupymas |
| --- | ---: | ---: | ---: |
| `dy` paruošimas abiem programoms | 0,1161 ms | 0,0257 ms | 77,89 % |
| ANE kvietimai gradientams | 2,5149 ms | 2,4640 ms | 2,02 % |
| Visų šešių gradientų skaičiavimas | 3,5027 ms | 3,3632 ms | 3,98 % |
| **Visa FFN eiga** | **4,9000 ms** | **4,7536 ms** | **2,99 %** |

`dy` paruošimas sutrumpėjo visose 2 304 porose. Tiesiogiai šiame etape sutaupyta 0,0904 ms. Bendram skirtumui įtakos turėjo ir pakeista atgalinės eigos programa bei kitų ANE kvietimų trukmės svyravimai. Visa FFN eiga sutrumpėjo 1 308 iš 2 304 porų. Porinio sutaupymo mediana 0,0854 ms, santykinio sutaupymo mediana 1,82 %. Suvidurkinus 12 kiekvienos įvesties kartojimų pagerėjo 151 iš 192 atvejų.

| Faktinės grupės | Kartojimų variantui | Visa eiga su `dxfirst16` | Su `dyshared16` | Sutaupymas |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 1 152 | 3,5446 ms | 3,4642 ms | 2,27 % |
| 2 | 1 008 | 5,7242 ms | 5,5166 ms | 3,63 % |
| 4 | 144 | 9,9737 ms | 9,7281 ms | 2,46 % |

| Serija | `dxfirst16` | `dyshared16` | Sutaupymas | Visas procesas |
| --- | ---: | ---: | ---: | ---: |
| [Pirma](ffn-dy-shared-2026-12-16.csv) | 4,8890 ms | 4,7605 ms | 2,63 % | [37,58 s](ffn-dy-shared-2026-12-16.txt) |
| [Antra](ffn-dy-shared-repeat-2026-12-16.csv) | 4,9110 ms | 4,7467 ms | 3,34 % | [37,40 s](ffn-dy-shared-repeat-2026-12-16.txt) |

Per abi serijas kontrolės FFN eigų trukmė iš viso sudarė 11,290 s, naujo varianto – 10,952 s. Kiekvienas variantas atskirai naudoja keturias ANE programas. Poriniame matavime sukompiliuotos penkios, nes skiriasi tik atgalinės eigos programa. Keičiant svorius perkompiliavimo nebuvo. Kiekvienai įvesčiai po tris kartus naudotos abi vykdymo tvarkos.

## Kaip perduodamas dy

Kiekvienoje grupėje CPU atskiria tos grupės `dy` ir pritaiko mastelį FP32 formatu. Tik tada 768 × 256 reikšmės verčiamos į FP16. Vienos grupės rezultatas kitai grupei netinka, nes jos turi skirtingas reikšmes ir gali turėti skirtingus mastelius.

- [Ankstesnis dxfirst16](ffn-dx.md) užpildo po 96 FP16 reikšmes kiekvienos iš 2 048 atgalinės eigos svorių eilučių pradžioje. Po to tas pačias 196 608 reikšmes dar kartą verčia į vientisą `dW2` įvesties pradžią prieš `gate`.
- `dycopy16` iškart paruošia vientisą `dW2` įvestį ir iš jos nukopijuoja 384 KiB per grupę į svorių eilučių pradžias.
- `dydual16` konvertuoja po aštuonias reikšmes NEON registruose ir tą patį vektorių iškart įrašo į abi vietas.
- `dyshared16` [prijungia dW2 įvestį](ffn_chain.h) kaip trečią [atgalinės eigos ANE programos](ffn_backward_mil.h) įvestį. Pirmoje lieka tik svoriai, antroje – tiesioginės eigos aktyvacijos. Abi programos skaito tą pačią `[dy, gate]` paviršiaus pradžią. CPU įrašo 384 KiB vieną kartą per grupę. Tada šias reikšmes perskaito atgalinė eiga ir vėliau `dW2`. `gate` ir svoriai tarp grupių neliečiami. ANE vidinio atminties srauto nematavome.

## Ką parodė du atskiri įrašai

Pirmiausia palikome tas pačias keturias ANE programas ir pakeitėme tik įvesčių paruošimą. Abiejose serijose kiekvienai įvesčiai panaudotos visos šešios variantų eilės tvarkos.

| Variantas | `dy` paruošimas | Visa FFN eiga | Trukmės pokytis prieš kontrolę |
| --- | ---: | ---: | ---: |
| `dxfirst16` | 0,1161 ms | 4,8541 ms | – |
| `dycopy16` | 0,1160 ms | 4,8856 ms | +0,65 % |
| `dydual16` | 0,1504 ms | 4,9045 ms | +1,04 % |

Kopijuojant įvesčių paruošimo laikas beveik nesikeitė. Viso sluoksnio vidurkis pirmoje serijoje padidėjo, antroje šiek tiek sumažėjo. Įrašymas į abi vietas iš registro abiejose serijose užtruko ilgiau už kontrolę.

| Serija | `dxfirst16` | `dycopy16` | `dydual16` | Visas procesas |
| --- | ---: | ---: | ---: | ---: |
| [Pirma](ffn-dy-2026-12-16.csv) | 4,8567 ms | 4,9237 ms | 4,8904 ms | [54,62 s](ffn-dy-2026-12-16.txt) |
| [Antra](ffn-dy-repeat-2026-12-16.csv) | 4,8514 ms | 4,8475 ms | 4,9185 ms | [54,74 s](ffn-dy-repeat-2026-12-16.txt) |

## Matavimo ribos ir tikslumas

[Matavimo programa](ffn_stability_time.h) kiekviename palyginime naudojo 12 svorių rinkinių ir po 16 atvejų su tomis pačiomis FP32 įvestimis, išskirtimis, nuliais ir masteliais. Per dvi serijas kiekvienam variantui teko po 2 304 matavimus, 3 744 grupes ir 13 536 ANE kvietimus. Išsaugoti visi matavimai. FP16 vertimų skaičius vienai grupei sumažėjo nuo 393 216 iki 196 608 reikšmių.

`dy_input_ms` yra `back_input_ms + dw2_input_ms`, įskaitant paviršių užrakinimą ir atrakinimą. Kai abi įvestys paruoštos prieš atgalinę eigą, `dw2_input_ms` yra nulis. Grupavimas ir mastelio taikymas įtraukti į `prep_ms`. Visų gradientų trukmė yra `total_ms − forward_ms`. Visa eiga trunka nuo RMSNorm pradžios iki galutinių FP32 sumų. Tik viso proceso laikas apima kompiliavimą, svorių įrašymą, apšilimą, FP32 etaloną, patikras ir išteklių atlaisvinimą. Skaičiai suapvalinti atskirai.

Abiejuose palyginimuose visi 11 520 matavimų išlaikė 0,5 % santykinės L2 paklaidos ribą prieš „Accelerate“ FP32 etaloną. Lyginant galutines FP32 sumas po mastelio atkūrimo, sutapo visi 6 912 šešių gradientų palyginimų, iš jų 2 304 tiesiogiai tarp `dyshared16` ir `dxfirst16`.

| Gradientas | Didžiausia viso tenzoriaus santykinė L2 paklaida |
| --- | ---: |
| `dx_ffn` | 0,1003 % |
| `dh1` | 0,0800 % |
| `dh3` | 0,0937 % |
| `dW1` | 0,0853 % |
| `dW2` | 0,1002 % |
| `dW3` | 0,0983 % |

Didžiausia tikrintos srities paklaida 0,1038 % (`dW2` išskirties eilutė). Atskiros [dycopy16](ffn-dy-dycopy16-2026-12-16.csv), [dydual16](ffn-dy-dydual16-2026-12-16.csv) ir [dyshared16](ffn-dy-dyshared16-2026-12-16.csv) patikros išlaikė po 192/192 atvejų. Kiekvienoje patikrinta 262 978 560 numatytų nulių. Nė vieno nukrypimo nuo nulio, NaN ar begalybės rezultatuose. Visos užregistruotos paklaidos, masteliai ir nulių patikros sutapo su [ankstesniu dxfirst16 failu](ffn-dx-dxfirst16-2026-12-16.csv).

Atskirose patikrose, kai naudoti du įrašai, kiekvienoje grupėje prieš kvietimus palygintos visos 2 048 įrašytos dalys bitų tikslumu. `dyshared16` atveju [tikrinama](ffn_stability.h), ar abi programos susietos su tuo pačiu paviršiumi. Mokymas nepaleistas, mokymo failai nepakeisti. Šis matavimas nevertina modelio atsakymų kokybės.

## Kaip pakartoti

Iš projekto šaknies „Mac“ kompiuteryje su ANE prieiga. Paskutinės dvi komandos tikrina išsaugotus matavimus.

```sh
make -C benchmarks run-ane-dy-copy
make -C benchmarks run-ane-dy-dual
make -C benchmarks run-ane-dy-shared-check
make -C benchmarks run-ane-dy
make -C benchmarks run-ane-dy-shared
python3 benchmarks/ffn_stability_summary.py benchmarks/ffn-dy-2026-12-16.csv benchmarks/ffn-dy-repeat-2026-12-16.csv
python3 benchmarks/ffn_stability_summary.py benchmarks/ffn-dy-shared-2026-12-16.csv benchmarks/ffn-dy-shared-repeat-2026-12-16.csv
```
