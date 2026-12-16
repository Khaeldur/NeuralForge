# dW2 skaičiavimas be tarpinės gate kopijos

2026-12-16 · „Apple M3 Ultra“ · macOS 26.2 (25C56) · „NeuralForge“ `859c77f`

**Kai `dW2` tiesiogiai skaitė tą patį buferį kaip atgalinė eiga, visa FFN eiga pailgėjo 11,03 %.** Vienkartinės 1 MiB kopijos užteko atsisakyti, tačiau vidutinė `dW2` ANE kvietimų trukmė išaugo nuo 0,7773 iki 1,6897 ms.

Mažiausiai laiko užtruko sprendimas, kai tiesioginės eigos ANE programa pati įrašo `gate` į vienintelį `dW2` įvesties buferį. Vidutinis sutaupymas prieš kartu matuotą kontrolę siekė **0,0214 ms (0,26 %)**. Atsižvelgiant į matavimų sklaidą, šį rezultatą vertinu kaip panašią spartą pašalinus CPU kopiją. Visų šešių gradientų tikslumas išliko toks pat.

## Kaip perduodama aktyvacija

Visiems variantams naudojamas [ankstesnis hshared16](ffn-h.md) su bendrais `h1`, `h3`, `dh1` ir `dh3` buferiais. Tiesioginė eiga apskaičiuoja `gate = SiLU(h1) × h3`. Kiekvienai grupei [ANE apskaičiuoja](ffn_dw13.h) `dW2 = dy × gateᵀ`. Vienos įvesties grupėms keičiasi tik `dy`. Aktyvacija užima 2 048 × 256 × 2 baitus (1 MiB).

| Variantas | Kaip `dW2` gauna `gate` | `dW2` įvestys | CPU kopijuoja per įvestį |
| --- | --- | ---: | ---: |
| `hshared16` | CPU vieną kartą perkelia FP16 aktyvaciją į `[dy, gate]` | 1 | 1 MiB |
| `gshared16` | ANE skaito nuo 4 864-ojo kanalo bendroje `[x_next, h1, h3, gate]` išvestyje | 2 | 0 |
| `gsplit16` | ANE rašo `gate` į atskirą išvestį, o `dW2` ją skaito visą | 2 | 0 |
| `gpacked16` | ANE rašo `[x2, gate]` tiesiai į ankstesnės `dW2` programos įvesties buferį. CPU pakeičia tik `x2` dalį į `dy` | 1 | 0 |

[Buferiai susiejami](ffn_chain.h) prieš matavimą. Su `gshared16` atgalinės eigos ir `dW2` programos kaip antrą įvestį gauna tą patį tiesioginės eigos `IOSurface`. Du papildomi variantai leidžia palyginti mažesnę antrą įvestį ir vieną bendrą įvestį. Abiejuose `[x_next, h1, h3]` lieka atskiroje išvestyje. `gpacked16` skiria 384 KiB vietos `dy` įrašui ir užpildo ją jau turima `x2` reikšme. `x_next` išlieka nepakeistas. Nuliai lentelėje reiškia, kad CPU nekopijuoja `gate`. Tvarkyklės vidinis duomenų judėjimas nematuotas.

## Trukmė

Kiekvienas variantas turi savo kontrolinius matavimus. Vidurkiai pateikti vienai įvesčiai per du paleidimus. Skaičiuojant pokytį naudotos nesuapvalintos trukmės. Pliuso ženklas reiškia pailgėjimą.

| Variantas | CPU kopija | Iš viso dW2 ANE kvietimams | dW2 su paruošimu, kopija ir nuskaitymu | Visa FFN eiga | FFN pokytis |
| --- | ---: | ---: | ---: | ---: | ---: |
| `gshared16` kontrolė | 0,0253 ms | 0,7773 ms | 1,0254 ms | 8,1771 ms | – |
| `gshared16` | 0 | 1,6897 ms | 1,9131 ms | 9,0788 ms | +11,03 % |
| `gsplit16` kontrolė | 0,0244 ms | 0,7856 ms | 1,0328 ms | 8,1754 ms | – |
| `gsplit16` | 0 | 1,6879 ms | 1,9102 ms | 9,0956 ms | +11,26 % |
| `gpacked16` kontrolė | 0,0240 ms | 0,7851 ms | 1,0322 ms | 8,2212 ms | – |
| `gpacked16` | 0 | 0,7885 ms | 1,0084 ms | 8,1998 ms | −0,26 % |

`gate_ms` priklauso tiesioginės eigos trukmei. Lentelės `dW2` intervalas yra `gate_ms + dw2_ms`. Visa eiga apima RMSNorm, tiesioginę eigą, skirstymą į grupes, mastelio parinkimą, atgalinę eigą, svorių gradientus ir visų šešių rezultatų kaupimą FP32. Todėl `gate_ms` prie visos trukmės dar kartą nepridedama. Papildomas ANE darbas formuojant `gpacked16` išvestį patenka į tiesioginės eigos laiką.

Su abiem dviejų įvesčių variantais `dW2` truko ilgiau. Atskyrus vien `gate` sulėtėjimas išliko, todėl vien visos išvesties dydis jo nepaaiškina. Tiksli ANE vykdymo sulėtėjimo priežastis nenustatyta.

| Faktinės grupės | Porų kiekvienam palyginimui | Visa eiga su `gshared16` prieš kontrolę | Visa eiga su `gpacked16` prieš kontrolę |
| ---: | ---: | ---: | ---: |
| 1 | 1 152 | +9,29 % | −0,19 % |
| 2 | 1 008 | +11,28 % | −0,04 % |
| 4 | 144 | +14,41 % | −1,27 % |

## Pakartojamumas

Kiekvienas palyginimas apima 192 atvejus (16 įvesčių rūšių ir 12 svorių rinkinių). [Matavimo programa](ffn_stability_time.h) kiekvieną atvejį paleidžia šešis kartus, po tris kartus abiem eiliškumais. Per du procesus susidaro 2 304 poros, kiekvienam variantui tenka 3 744 `dW2` kvietimai. Įtraukti visi sėkmingai užbaigtų matavimų įrašai.

| Variantas | Pirmo proceso FFN pokytis | Antro proceso FFN pokytis | Greičiau už kontrolę | Porinio laiko pokyčio mediana |
| --- | ---: | ---: | ---: | ---: |
| `gshared16` | [+11,03 %](ffn-gate-2026-12-16.csv) | [+11,03 %](ffn-gate-repeat-2026-12-16.csv) | 133 / 2 304 | +0,7723 ms |
| `gsplit16` | [+11,13 %](ffn-gate-split-2026-12-16.csv) | [+11,38 %](ffn-gate-split-repeat-2026-12-16.csv) | 107 / 2 304 | +0,7961 ms |
| `gpacked16` | [−0,21 %](ffn-gate-packed-2026-12-16.csv) | [−0,31 %](ffn-gate-packed-repeat-2026-12-16.csv) | 1 205 / 2 304 | −0,0162 ms |

Kai kontrolė vykdyta pirma, `gpacked16` vidutiniškai sutaupė 0,0277 ms, kai antra – 0,0152 ms. Suvidurkinus visus 12 kiekvieno atvejo pakartojimų, pagerėjo 97 iš 192 atvejų. Nėra pagrindo žadėti tokio pat sutaupymo kitoms įvestims.

Procesų trukmės su kompiliavimu, svorių paruošimu, apšilimu, FP32 etalonu, patikromis ir išteklių atlaisvinimu pateiktos žurnaluose.

- `gshared16` – [47,81 s](ffn-gate-2026-12-16.txt) ir [47,67 s](ffn-gate-repeat-2026-12-16.txt).
- `gsplit16` – [50,89 s](ffn-gate-split-2026-12-16.txt) ir [51,23 s](ffn-gate-split-repeat-2026-12-16.txt).
- `gpacked16` – [47,48 s](ffn-gate-packed-2026-12-16.txt) ir [47,22 s](ffn-gate-packed-repeat-2026-12-16.txt).

## Tikslumas

Visi 13 824 matavimai išlaikė 0,5 % santykinės L2 paklaidos ribą prieš „Accelerate“ FP32 etaloną. 6 912 iš 6 912 porų visi šeši FP32 rezultatai sutapo bitų tikslumu. Nebuvo NaN, begalybių ar neteisingų nulių.

| Gradientas | Didžiausia viso tenzoriaus santykinė L2 paklaida |
| --- | ---: |
| `dx_ffn` | 0,1003 % |
| `dh1` | 0,0800 % |
| `dh3` | 0,0937 % |
| `dW1` | 0,0853 % |
| `dW2` | 0,1002 % |
| `dW3` | 0,0983 % |

Didžiausia atskiros srities paklaida siekė 0,1038 % (`dW2` išskirties eilutė). Atskirai paleisti [gshared16](ffn-gate-gshared16-2026-12-16.csv), [gsplit16](ffn-gate-gsplit16-2026-12-16.csv) ir [gpacked16](ffn-gate-gpacked16-2026-12-16.csv) išlaikė po 192 iš 192 atvejų. Patikrų ir matavimų masteliai, paklaidos ir nulių skaičiai sutapo su [ankstesniu hshared16 failu](ffn-h-hshared16-2026-12-16.csv).

Derinant dviejų išvesčių programą pirmasis išvesčių išdėstymas grąžino ANE klaidą dar prieš pirmą rezultatą. Galutiniuose bandymuose išvestis su `gate` eina pirma ir MIL grafe, ir užklausoje. Atskiros patikros veikė su keturiomis ANE programomis, keičiant svorius perkompiliavimo nebuvo. Matuotas vienas FFN sluoksnis su sintetinėmis įvestimis. Mokymas nepaleistas, mokymo failai nepakeisti.

## Kaip pakartoti

Iš projekto šaknies su ANE prieiga galima atskirai patikrinti kiekvieną variantą ir palyginti jį su `hshared16`.

```sh
make -C benchmarks run-ane-gate-shared
make -C benchmarks run-ane-gate-split-check
make -C benchmarks run-ane-gate-packed-check
make -C benchmarks run-ane-gate
make -C benchmarks run-ane-gate-split
make -C benchmarks run-ane-gate-packed
```

Išsaugotų duomenų patikrai ANE prieigos nereikia.

```sh
python3 benchmarks/ffn_stability_summary.py benchmarks/ffn-gate-2026-12-16.csv benchmarks/ffn-gate-repeat-2026-12-16.csv
python3 benchmarks/ffn_stability_summary.py benchmarks/ffn-gate-split-2026-12-16.csv benchmarks/ffn-gate-split-repeat-2026-12-16.csv
python3 benchmarks/ffn_stability_summary.py benchmarks/ffn-gate-packed-2026-12-16.csv benchmarks/ffn-gate-packed-repeat-2026-12-16.csv
```
