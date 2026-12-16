# Vienas ciklas skaidymui, masteliui ir FP16 įrašymui

2026-12-16 · „Apple M3 Ultra“ · „NeuralForge“ `859c77f` su vietiniu bandymu

[Ankstesnis variantas](ffn-dy-read.md) skaidydamas `dy` įrašydavo atrinktą grupę į 768 × 256 FP32 matricą. [Naujame variante](ffn_stability.h) NEON ciklas vienu metu apdoroja aštuonias reikšmes. Atrenka `|v| ≥ peak / 16`, palieka mažesnes reikšmes FP32 likutyje, atrinktoms reikšmėms taiko FP32 mastelį ir vieną kartą apvalina į FP16. Bendra ANE atgalinės eigos ir `dW2` įvestis iškart gauna rezultatą. Kitas grupes galima skaityti ir rašyti tais pačiais likučio adresais. Maksimumo bei RMS paieškos lieka atskiros. Neskaidomoms grupėms išliko ankstesnis konvertavimas.

Atskirai paleistas `dyband16` neskiria 786 432 baitų grupės matricos. Poriniame bandyme ankstesniam variantui ji vis dar skiriama. Per 3 168 skaidymus išvengta 2 491 416 576 baitų loginių įrašų ir vėlesnio matricos skaitymo. Fizinio atminties srauto nematavau.

## Trukmė

Keturi paleidimai, 12 svorių ir įvesčių rinkinių po 16 atvejų, kiekvienas kartojamas šešis kartus AB ir BA tvarka. Vienos poros variantai naudoja tas pačias keturias ANE programas. Vidurkiai milisekundėmis. Paruošimas apima visus grupių veiksmus nuo šaltinio pasirinkimo iki įrašymo į paviršių. Visa FFN eiga apima tiesioginę eigą, atgalinę eigą ir šešių gradientų kaupimą su jau įkeltais svoriais.

| Grupės | Poros | Paruošimas anksčiau → dabar | Visa FFN eiga anksčiau → dabar | Sutaupyta |
|---|---:|---:|---:|---:|
| 1 | 2 304 | 0,0715 → 0,0683 | 4,3711 → 4,3452 | 0,59 % |
| 2 | 2 016 | 0,2440 → 0,2329 | 7,9311 → 7,8509 | 1,01 % |
| 4 | 288 | 0,4824 → 0,2618 | 14,8800 → 14,8976 | −0,12 % |
| Visos | 4 608 | 0,1726 → 0,1524 | 6,5854 → 6,5385 | 0,71 % |

**Paruošimo vidurkis sumažėjo 11,71 %.** Atskirų serijų pokytis siekė 9,41–12,82 %. Visos FFN eigos vidurkių santykis 1,0072×. Visų matuotų FFN eigų suma 30,345 → 30,129 s. Trečioje serijoje abu variantai kartais užtrukdavo virš 250 ms. Ji palikta skaičiavimuose. Visos eigos sutaupymo mediana poroje tik 2,85 µs, naujasis variantas greitesnis 2 318 iš 4 608 porų. Todėl iš vidurkio sunku spręsti apie viso mokymo spartą. [Tikro modelio matavimas](ffn-stories.md) tai patikrina atskirai.

## Tikslumas ir atkūrimas

[Atskira patikra](ffn-dy-band-dyband16-2026-12-16.csv) išlaikė 192 iš 192 atvejų. [Visos 61 341 696 FP16 reikšmės](ffn-dy-band-dyband16-2026-12-16.txt) sutapo su tiesiogiai iš pradinės įvesties atkurtais rezultatais. 262 978 560 nulinių reikšmių patikrų be klaidų. Didžiausia santykinė L2 paklaida prieš CPU FP32 atskiroje srityje 0,1038 %, riba 0,5 %. Keturiose serijose sutapo visos 7 488 maksimumo ir mastelio poros bei visi 4 608 šešių gradientų rinkinių palyginimai bitų tikslumu. Galutiniu vykdomuoju failu pakartotų abiejų variantų atskirų patikrų CSV sutapo su išsaugotais failais.

| Serija | CSV | Žurnalas | FFN vidurkiai, ms |
|---|---|---|---:|
| 1 | [duomenys](ffn-dy-band-2026-12-16.csv) | [patikra](ffn-dy-band-2026-12-16.txt) | 4,9474 → 4,9473 |
| 2 | [duomenys](ffn-dy-band-2-2026-12-16.csv) | [patikra](ffn-dy-band-2-2026-12-16.txt) | 4,9538 → 4,9505 |
| 3 | [duomenys](ffn-dy-band-3-2026-12-16.csv) | [patikra](ffn-dy-band-3-2026-12-16.txt) | 11,4947 → 11,3295 |
| 4 | [duomenys](ffn-dy-band-4-2026-12-16.csv) | [patikra](ffn-dy-band-4-2026-12-16.txt) | 4,9457 → 4,9266 |

Iš projekto šaknies galima paleisti naują patikrą, naują porinę seriją ir atkurti ankstesnių serijų suvestinę.

```sh
make -C benchmarks run-ane-dy-band-check
make -C benchmarks run-ane-dy-band
python3 benchmarks/ffn_stability_summary.py benchmarks/ffn-dy-band-2026-12-16.csv \
  benchmarks/ffn-dy-band-{2,3,4}-2026-12-16.csv
```
