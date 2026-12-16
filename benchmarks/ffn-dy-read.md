# Tiesioginis dy ir likučio skaitymas skaidant gradientus į grupes

2026-12-16 · „Apple M3 Ultra“ · „NeuralForge“ `859c77f` · vienas sintetinis FFN sluoksnis

**Pašalinus abi kopijas, `dy` paruošimas iki įrašymo į bendrą ANE įvestį sutrumpėjo vidutiniškai 19,55 %.** Visa FFN eiga sutrumpėjo nuo 5,4476 iki 5,4065 ms (41,1 µs, 0,75 %). Visų šešių gradientų FP32 sumos sutapo bitų tikslumu. Keturių grupių atveju visos eigos vidurkis padidėjo 0,66 %.

## Kaip skaitomi duomenys

[Kontrolinis dypeak16](ffn-dy-peak.md) prieš pirmą grupę nukopijuoja pradinę `dy` į darbinę FP32 matricą. Prieš kiekvieną vėlesnę grupę jis ten pat nukopijuoja likutį. [Naujasis dyread16](ffn_stability.h) pirmoje grupėje tiesiogiai skaito pradinę įvestį, o vėlesnėse – likutį. Maksimumas ir vidutinė kvadratinė reikšmė skaičiuojami iš pasirinkto šaltinio.

Jei skaidymo nereikia, [mastelio taikymas ir FP16 konvertavimas](ffn_chain.h) taip pat skaito iš to paties šaltinio. Skaidant kiekviena reikšmė perskaitoma prieš atnaujinant atitinkamą likučio elementą. Į atskirą FP32 matricą patenka tik skaidymo metu suformuota grupė. Pradinė įvestis išlieka nepakeista. FP32 etalonas irgi skaito pradinę `dy` tiesiogiai.

Kiekviena pašalinta kopija buvo 768 KiB (768 × 256 FP32). Per keturias serijas kontrolė atliko 4 608 pradines ir 2 880 likučio kopijų. `dyread16` abiejų rūšių kopijų skaičius lygus nuliui. Išvengta 5 616 MiB kopijavimo. Tai programos operacijų apimtis. Fizinio atminties srauto nematavome. Abu variantai atliko 3 168 skaidymus per 7 488 grupes.

## Galutiniai matavimai

Vidurkiai vienai įvesčiai. Skirtumai apskaičiuoti prieš apvalinant. Kopijavimo eilutės įeina į `dy` paruošimo laiką.

| Etapas | `dypeak16` | `dyread16` | Sutaupymas |
| --- | ---: | ---: | ---: |
| Pradinės `dy` kopijavimas | 29,01 µs | 0 µs | 100 % |
| Visų likučių kopijavimas | 10,51 µs | 0 µs | 100 % |
| **Visas `dy` paruošimas su įrašymu** | **126,90 µs** | **102,09 µs** | **19,55 %** |
| Visi šeši gradientai | 4,0173 ms | 3,9941 ms | 0,58 % |
| **Visa FFN eiga** | **5,4476 ms** | **5,4065 ms** | **0,75 %** |

Paruošimo laikas sumažėjo 4 326 iš 4 608 porų. Porinio sutaupymo mediana 16,71 µs, santykinio sutaupymo mediana 21,06 %. Visa FFN eiga sutrumpėjo 2 409 iš 4 608 porų. Atitinkamos medianos 21,54 µs ir 0,43 %. Vidutinis paruošimo skirtumas 24,81 µs. Kitų etapų, įskaitant ANE kvietimus, trukmės irgi svyravo, todėl visų 41,1 µs vien kopijoms priskirti negalima.

| Grupės | Porų | `dy` paruošimas, µs, senas → naujas | FFN su `dypeak16` | FFN su `dyread16` | FFN sutaupymas |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 2 304 | 80,72 → 59,05 | 4,0443 ms | 3,9917 ms | 1,30 % |
| 2 | 2 016 | 150,64 → 129,42 | 6,2181 ms | 6,1736 ms | 0,72 % |
| 4 | 288 | 330,09 → 255,08 | 11,2800 ms | 11,3547 ms | −0,66 % |

Keturių grupių atveju paruošimas sutrumpėjo 22,72 %. Šiame pogrupyje visa eiga buvo greitesnė 175 porose iš 288, tačiau ilgesni vykdymai pakėlė jos vidurkį.

| Serija | `dy` paruošimas, µs, senas → naujas | FFN su `dypeak16` | FFN su `dyread16` | FFN sutaupymas | Visas procesas |
| --- | ---: | ---: | ---: | ---: | ---: |
| [1](ffn-dy-read-2026-12-16.csv) | 191,09 → 151,63 | 6,5871 ms | 6,4764 ms | 1,68 % | [46,30 s](ffn-dy-read-2026-12-16.txt) |
| [2](ffn-dy-read-2-2026-12-16.csv) | 111,28 → 90,65 | 5,0768 ms | 5,0560 ms | 0,41 % | [36,45 s](ffn-dy-read-2-2026-12-16.txt) |
| [3](ffn-dy-read-3-2026-12-16.csv) | 103,11 → 83,50 | 5,0786 ms | 5,0664 ms | 0,24 % | [37,50 s](ffn-dy-read-3-2026-12-16.txt) |
| [4](ffn-dy-read-4-2026-12-16.csv) | 102,12 → 82,57 | 5,0477 ms | 5,0271 ms | 0,41 % | [36,77 s](ffn-dy-read-4-2026-12-16.txt) |

Įtraukti visi keturių galutinių serijų matavimai. Sudėjus visų FFN eigų trukmes gauta 25,102 s ir 24,913 s. Pirmoje serijoje ilgiausias vykdymas truko 136,59 ms. Kitose trijose ilgiausias truko 17,73 ms. Vien jautrumui įvertinti paskutinių trijų serijų FFN vidurkiai buvo 5,0677 ir 5,0498 ms (0,35 % trumpiau).

## Kodėl matavimas pakartotas

Per [pirmą](ffn-dy-read-pilot-1-2026-12-16.csv) ir [antrą](ffn-dy-read-pilot-2-2026-12-16.csv) bandomąsias serijas šaltinio rodyklė galėjo sutapti su viena iš dviejų išvesties rodyklių. Kompiliatoriaus LLVM išvestyje radau patikrą, kuri sutapus adresams rinkosi skaliarinį ciklą. Tai sulėtino kontrolę skaidant grupes ir naujo varianto darbą skaidant likutį. Šių dviejų serijų 2,07 % skirtumas į galutinę suvestinę neįtrauktas.

Šaltinis yra viena iš trijų pilnų matricų, poslinkio tarp persidengiančių sričių nėra. Ciklo žingsnis skaito tik savo indeksą ir tik tada jį perrašo. Šią nepriklausomybę pažymėjau `#pragma clang loop vectorize(assume_safety)`. Patikrinau, kad LLVM dabar abiem variantams naudoja vektorinį ciklą. Jei ateityje būtų naudojamos iš dalies persidengiančios matricos su poslinkiu, šią prielaidą reikėtų peržiūrėti. [Ankstesnė atskira patikra](ffn-dy-read-pilot-dyread16-2026-12-16.csv) ir galutinė patikra sutapo baitų tikslumu.

## Tikslumas ir aprėptis

[Matavimo programa](ffn_stability_time.h) abu variantus vykdė paeiliui tomis pačiomis keturiomis ANE programomis, su tais pačiais paviršiais, FP32 duomenimis bei svoriais. Kiekvienoje serijoje 12 svorių rinkinių derinta su 16 įvesčių tipų, įskaitant išskirtis, nulius ir dalinai užmaskuotas įvestis. Kiekvienai įvesčiai naudotos abi vykdymo tvarkos po tris kartus. Kiekvienam variantui teko po 27 072 ANE kvietimus, keičiant svorius perkompiliavimo nebuvo.

- Sutapo visi 7 488 grupių maksimumų bei mastelių ir visi 4 608 šešių galutinių FP32 gradientų palyginimai bitų tikslumu. Sutapo ir grupių bei skaidymų skaičiai.
- [Atskira patikra](ffn-dy-read-dyread16-2026-12-16.csv) išlaikė 192 iš 192 atvejų. Darbinė `dy` matrica prieš kiekvieną grupę užpildyta NaN, o likutis taip užpildytas prieš pirmą grupę. Iš pradinės įvesties ir grupių ribų nepriklausomai patikrintos grupės bei skaidant gauti likučiai. [Patikrinta 61 341 696 FP32 grupių reikšmės ir tiek pat FP16 įvesties reikšmių](ffn-dy-read-dyread16-2026-12-16.txt). Šios papildomos patikros į laiko matavimus neįtrauktos.
- Visi 9 216 matuotų vykdymų išlaikė 0,5 % santykinės L2 paklaidos ribą prieš „Accelerate“ FP32 etaloną. Paklaidos, masteliai ir nulių patikros sutapo su [ankstesniu dypeak16 failu](ffn-dy-peak-dypeak16-2026-12-16.csv). Atskirame bandyme patikrinta 262 978 560 tikėtinų nulių. Nė vieno nukrypimo nuo nulio, NaN ar begalybės rezultatuose.

| Gradientas | Didžiausia viso tenzoriaus santykinė L2 paklaida |
| --- | ---: |
| `dx_ffn` | 0,1003 % |
| `dh1` | 0,0800 % |
| `dh3` | 0,0937 % |
| `dW1` | 0,0853 % |
| `dW2` | 0,1002 % |
| `dW3` | 0,0983 % |

Didžiausia tikrintos srities paklaida 0,1038 % (`dW2` išskirties eilutė). Mokymo kodas nepakeistas, modelis nemokytas. Vieno sintetinio sluoksnio matavimas neparodo viso modelio mokymo trukmės ar atsakymų kokybės.

## Matavimo ribos ir pakartojimas

`dy_prep_input_ms` apima visų grupių įvesties paruošimą nuo šaltinio parinkimo iki FP16 paviršiaus atrakinimo prieš ANE kvietimą. Visų gradientų trukmė yra `total_ms − forward_ms`. Visa eiga trunka nuo RMSNorm pradžios iki galutinių FP32 sumų. Tik viso proceso laikas papildomai apima kompiliavimą, svorių įrašymą, apšilimą, etaloną, patikras ir išteklių atlaisvinimą.

Iš projekto šaknies „Mac“ kompiuteryje su ANE prieiga. Pirmos dvi komandos paleidžia atskirą patikrą ir vieną porinę seriją. Paskutinė komanda tikrina visas keturias išsaugotas galutines serijas.

```sh
make -C benchmarks run-ane-dy-read-check
make -C benchmarks run-ane-dy-read
python3 benchmarks/ffn_stability_summary.py benchmarks/ffn-dy-read-2026-12-16.csv benchmarks/ffn-dy-read-2-2026-12-16.csv benchmarks/ffn-dy-read-3-2026-12-16.csv benchmarks/ffn-dy-read-4-2026-12-16.csv
```
