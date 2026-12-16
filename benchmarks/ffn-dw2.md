# FFN svorių gradientas dW2 be CPU transponavimo

2026-12-15 · „Apple M3 Ultra“ · macOS 26.2 · „NeuralForge“ `859c77f`

**Pašalinus CPU transponavimą, vidutinė visos FFN eigos trukmė sumažėjo 4,72 %.** Dar kartą panaudojus tą pačią FP16 aktyvaciją visoms vienos įvesties grupėms, bendra laiko ekonomija pasiekė **5,97 %**. Visų šešių gradientų rezultatai tarp variantų sutapo bitų tikslumu. Visi 192 atvejai išlaikė 0,5 % ribą prieš FP32.

## Kas pasikeitė

Visi trys variantai naudoja [sujungtą dW1 ir dW3 skaičiavimą](ffn-dw13.md) ir tą patį [skirstymą iki keturių grupių](ffn-stability.md). Kiekvienai grupei reikia vieno ANE iškvietimo sandaugai `dW2 = dy × gateᵀ`. Matricos `dy` dydis yra 768 × 256, `gate` – 2 048 × 256. Rezultato dydis yra 768 × 2 048.

- `transpose` yra ankstesnis variantas. CPU kiekvienai grupei transponuoja abi matricas per `vDSP_mtrans`.
- `direct2` perduoda abi matricas pradiniu išdėstymu. [ANE grafas](ffn_dw13.h) atlieka sandaugą su `transpose_y=true`. Aktyvacija tarp tiesioginės ir atgalinės eigos laikoma FP32.
- `gate16` naudoja tą patį ANE grafą kaip `direct2`. [CPU vieną kartą kiekvienai įvesčiai](ffn_chain.h) nukopijuoja FP16 aktyvaciją iš tiesioginės eigos išvesties į `dW2` įvesties `IOSurface`. Grupėms keičiama tik `dy` dalis. Taip išvengiama aktyvacijos konvertavimo į FP32 ir atgal bei pakartotinio jos įrašymo kiekvienai grupei.

Per abu paleidimus kiekvienas variantas turėjo po 3 744 `dW2` kvietimus. Jiems paruošti skirtų CPU transponavimų skaičius sumažėjo nuo 7 488 iki 0. CPU tebėra naudojamas RMSNorm, mastelio parinkimui, kopijavimui, FP32 sumavimui bei tiesioginės eigos W1 ir W3 svorių paruošimui keičiant rinkinį.

## Trukmė

Abiejų paleidimų vidurkiai vienai įvesčiai. Kiekvienam variantui teko po 2 304 vykdymus. Sutaupymas skaičiuojamas nuo tame pačiame bandyme matuoto `transpose`.

| Variantas | dW2 su aktyvacijos perdavimu | Visi gradientai | Visa FFN eiga | Sutaupyta visai eigai |
| --- | ---: | ---: | ---: | ---: |
| `transpose` | 1,566 ms | 7,996 ms | 9,674 ms | – |
| `direct2` | 1,127 ms | 7,613 ms | 9,217 ms | 0,457 ms (4,72 %) |
| `gate16` | 1,064 ms | 7,481 ms | 9,096 ms | 0,578 ms (5,97 %) |

Palyginti su `transpose`, greičiausio varianto `dW2` trukmė su aktyvacijos perdavimu sumažėjo **32,06 %**, visų gradientų – **6,44 %**. Vien FP16 aktyvacijos pakartotinis naudojimas, lyginant `gate16` su `direct2`, papildomai sutaupė vidutiniškai 0,121 ms (1,31 %) visai FFN eigai.

| Vienos įvesties laiko dalis | `transpose` | `direct2` | `gate16` |
| --- | ---: | ---: | ---: |
| Aktyvacijos nuskaitymas arba kopijavimas | 0,056 ms | 0,041 ms | 0,036 ms |
| dW2 paruošimas, kvietimas ir nuskaitymas | 1,510 ms | 1,086 ms | 1,027 ms |
| Iš jų CPU transponavimas | 0,369 ms | 0 ms | 0 ms |
| Iš jų sinchroninis ANE kvietimas | 0,754 ms | 0,729 ms | 0,704 ms |
| Tiesioginė eiga su aktyvacijos perdavimu | 1,677 ms | 1,604 ms | 1,615 ms |
| Grupių ir mastelio paruošimas | 0,295 ms | 0,313 ms | 0,337 ms |
| Visi ANE gradientų kvietimai | 3,655 ms | 3,806 ms | 3,747 ms |
| Gradientų duomenų perdavimas ir kitos sąnaudos | 2,482 ms | 2,141 ms | 1,993 ms |
| FP32 sumavimas ir mastelio grąžinimas | 1,564 ms | 1,353 ms | 1,404 ms |

CSV laukas `gate_ms` yra `forward_ms` dalis. Pirmoje lentelėje `dW2` įvertinamas sudedant `gate_ms` ir `dw2_ms`. Visų gradientų trukmė yra `total_ms − forward_ms`. Visa eiga matuojama nuo RMSNorm pradžios iki šešių gradientų grąžinimo CPU. Lentelių reikšmės suapvalintos atskirai.

## Pakartojamumas

| Paleidimas | `transpose` | `direct2` | `gate16` | Sutaupė `gate16` |
| --- | ---: | ---: | ---: | ---: |
| [Pirmas](ffn-dw2-2026-12-15.csv) | 8,825 ms | 8,554 ms | 8,436 ms | 4,41 % |
| [Antras](ffn-dw2-repeat-2026-12-15.csv) | 10,523 ms | 9,880 ms | 9,757 ms | 7,28 % |

Antrajame paleidime 35 iš 3 456 matavimų truko daugiau kaip 100 ms, ilgiausias 441,21 ms. Priežastis nenustatyta. Visi įrašai įtraukti į vidurkius. Lyginant tos pačios įvesties to paties kartojimo poras, `gate16` sutrumpino FFN trukmę 1 911 iš 2 304 kartų. Sutaupyto laiko mediana buvo **0,352 ms**, santykinio sutaupymo mediana **5,01 %**. Vien pašalinus transponavimą (`direct2`) atitinkamos medianos buvo 0,285 ms ir 4,01 %.

Pirmajame paleidime pats `dW2` ANE kvietimas užtruko vidutiniškai 0,631 ms su `transpose` ir 0,686 ms su `gate16`. Antrajame atitinkamai 0,877 ir 0,722 ms. Abiem atvejais sutrumpėjo duomenų paruošimo ir perdavimo laikas. Atskiro ANE kvietimo spartėjimo kryptis tarp paleidimų skyrėsi.

| Faktinės grupės | Kartojimų vienam variantui | Visa eiga su `transpose` | Visa eiga su `gate16` | Sutaupyta |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 1 152 | 5,743 ms | 5,386 ms | 6,22 % |
| 2 | 1 008 | 12,776 ms | 12,063 ms | 5,58 % |
| 4 | 144 | 19,406 ms | 18,010 ms | 7,19 % |

## Tikslumas

Kiekviename iš dviejų procesų išbandyta 16 įvesčių rūšių su 12 svorių rinkinių. Kiekvienam atvejui naudotos visos šešios trijų variantų eiliškumo permutacijos. [Pirmojo](ffn-dw2-2026-12-15.txt) ir [antrojo](ffn-dw2-repeat-2026-12-15.txt) paleidimų žurnaluose iš viso užfiksuoti 4 608 iš 4 608 sutapę bitų lygmens palyginimai tarp variantų. Visi 6 912 matavimų atitiko FP32 etalono kriterijus. Visų tikslumo rodiklių reikšmės sutapo su [ankstesnio `dW1` ir `dW3` bandymo](ffn-dw13-direct-2026-12-15.csv) rezultatais.

| Gradientas | Didžiausia viso tenzoriaus santykinė L2 paklaida |
| --- | ---: |
| `dx_ffn` | 0,1003 % |
| `dh1` | 0,0800 % |
| `dh3` | 0,0937 % |
| `dW1` | 0,0853 % |
| `dW2` | 0,1002 % |
| `dW3` | 0,0983 % |

Blogiausia atskiros tikrintos srities paklaida buvo 0,1038 %. Visi numatyti nuliai išliko tikslūs ir visos reikšmės buvo baigtinės. [Atskiras `gate16` paleidimas](ffn-dw2-gate16-2026-12-15.csv) su keturiomis programomis taip pat išlaikė 192 iš 192 atvejų.

## Kaip pakartoti

Palyginime kompiliuojamos penkios ANE programos, iš jų viena bendra abiem naujiems variantams. Keičiant svorius perkompiliavimo nebuvo. Bendras paruošimas, svorių įrašymas, apšilimas, atlaisvinimas, FP32 etalonas ir patikros yra už įvesties matavimo ribų. Abu procesai su šiomis sąnaudomis truko 69,70 s ir 83,20 s. Matuotas vienas FFN sluoksnis su sintetiniais duomenimis. Mokymas nepaleistas, mokymo failai nepakeisti.

Iš projekto šaknies kompiuteryje su ANE prieiga galima atskirai paleisti sparčiausią variantą, pakartoti palyginimą arba patikrinti išsaugotus duomenis.

```sh
make -C benchmarks run-ane-dw2-gate16
./benchmarks/build/ffn_backward --time-dw2 > dw2.csv 2> dw2.log
python3 benchmarks/ffn_stability_summary.py benchmarks/ffn-dw2-2026-12-15.csv benchmarks/ffn-dw2-repeat-2026-12-15.csv
```
