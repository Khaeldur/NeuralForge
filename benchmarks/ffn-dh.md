# Tiesioginis dh1 ir dh3 perdavimas tarp ANE programų

2026-12-15 · „Apple M3 Ultra“ · macOS 26.2 · „NeuralForge“ `859c77f`

**Bendras FP16 buferis sutrumpino vieno FFN sluoksnio eigą nuo 7,156 iki 6,845 ms (4,35 %).** Visų gradientų skaičiavimo trukmė sumažėjo 5,45 %. Palyginti su FP16 kopijavimu, bendras buferis sutaupė dar 0,035 ms (0,51 %). Visi šeši gradientai tarp variantų sutapo bitų tikslumu.

## Kaip perduodami gradientai

[Atgalinės eigos programa](ffn_backward_mil.h) grąžina vieną FP16 buferį `[dx, dh1, dh3]`. Kiekvienas iš dviejų `dh` tenzorių turi 2 048 × 256 reikšmes. [Sujungta ANE programa](ffn_dw13.h) kiekvienai grupei vienu kvietimu skaičiuoja `[dh1, dh3] × normᵀ`. Visais atvejais išlaikytas [ankstesnis dW2 skaičiavimas](ffn-dw2.md) ir tas pats dinaminis skirstymas iki keturių grupių.

- `gate16` yra kontrolinis variantas. CPU išplečia abu `dh` iki FP32 ir vėl susiaurina iki FP16. Tai 2 097 152 tarpinių skaliarinių reikšmių konvertavimai vienai grupei.
- `copy16` kopijuoja abu FP16 tenzorius vienu `memcpy` tarp dviejų `IOSurface` buferių. Vienai grupei nukopijuojami 2 MiB.
- `shared16` susieja antros programos įvestį su pirmos išvestimi vieną kartą, prieš matavimą. Perskaitęs `dx`, CPU tik jo vietoje įrašo tokio pat dydžio `norm` (768 × 256). ANE skaito `[norm, dh1, dh3]`. Abiejų `dh` reikšmės lieka vietoje. Prieš vykdymą tikrinama, ar abi programos naudoja tą patį buferį.

Abiejuose naujuose variantuose CPU skaito `dh1` ir `dh3` tik pasibaigus sujungtam ANE kvietimui. [Galutiniam rezultatui](ffn_stability.h) NEON instrukcijos išplečia FP16 reikšmes registruose, grąžina mastelį ir iškart prideda jas prie FP32 sumų. Tarpinių FP32 matricų šiam perdavimui nebereikia.

## Trukmė

Dviejų paleidimų vidurkiai vienai įvesčiai. Sutaupymas skaičiuojamas nuo tame pačiame bandyme matuoto `gate16`. Kiekvienam variantui teko po 2 304 matavimus, 3 744 grupes ir 13 536 sinchroninius ANE kvietimus. Visa eiga apima RMSNorm, tiesioginę eigą, grupavimą, atgalinę eigą, tris svorių gradientus ir visų šešių FP32 rezultatų kaupimą CPU.

| Variantas | Tarpinis dh konvertavimas arba kopija | Galutinis dh kaupimas | Visi gradientai | Visa FFN eiga | Sutaupyta visai eigai |
| --- | ---: | ---: | ---: | ---: | ---: |
| `gate16` | 0,2295 ms | 0,1963 ms | 5,6913 ms | 7,1557 ms | – |
| `copy16` | 0,0608 ms | 0,1689 ms | 5,4091 ms | 6,8797 ms | 0,2760 ms (3,86 %) |
| `shared16` | nėra | 0,1701 ms | 5,3810 ms | 6,8446 ms | 0,3111 ms (4,35 %) |

`dh_read_ms` ir `dh_write_ms` suma apima tik tarpinius CPU konvertavimus arba kopiją, įskaitant šaltinio užrakinimą kopijai. `shared16` šių operacijų neatlieka. Bendro buferio užrakinimas, `norm` įrašymas ir ANE sinchronizavimas lieka visoje trukmėje. Programos skaitikliai apima jos atliekamas operacijas. Vidinio ANE tvarkyklės duomenų judėjimo šis bandymas nematuoja.

Įskaičiavus galutinį `dh_final_ms` kaupimą, abiejų `dh` apdorojimas CPU sutrumpėjo nuo 0,4258 iki 0,1701 ms (60,04 %). Sujungto `dW1` ir `dW3` paruošimas, ANE kvietimas ir išvesties nuskaitymas kartu sutrumpėjo nuo 1,1518 iki 1,0201 ms. Šis intervalas apima `dh_write_ms`, tad abiejų sutaupymų sudėti negalima. Pats kvietimas truko atitinkamai 0,6585 ir 0,6486 ms. Visų gradientų trukmė skaičiuojama kaip `total_ms − forward_ms`.

| Faktinės grupės | Kartojimų vienam variantui | Visa eiga su `gate16` | Su `copy16` | Su `shared16` | Sutaupė `shared16` prieš `gate16` |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1 152 | 4,963 ms | 4,811 ms | 4,788 ms | 3,54 % |
| 2 | 1 008 | 8,447 ms | 8,089 ms | 8,061 ms | 4,57 % |
| 4 | 144 | 15,654 ms | 14,968 ms | 14,785 ms | 5,55 % |

## Pakartojamumas

| Paleidimas | `gate16` | `copy16` | `shared16` | Sutaupė `shared16` prieš `gate16` |
| --- | ---: | ---: | ---: | ---: |
| [Pirmas](ffn-dh-2026-12-15.csv) | 6,602 ms | 6,355 ms | 6,330 ms | 4,13 % |
| [Antras](ffn-dh-repeat-2026-12-15.csv) | 7,709 ms | 7,404 ms | 7,360 ms | 4,53 % |

Kiekvienam iš 192 atvejų [matavimo programa](ffn_stability_time.h) panaudojo visas šešias variantų vykdymo tvarkas. Lyginant to paties paleidimo, įvesties ir kartojimo poras, `shared16` aplenkė `gate16` 1 895 iš 2 304 kartų. Sutaupyto laiko mediana 0,289 ms, santykinio sutaupymo mediana 4,51 %. Prieš `copy16` laimėta 1 303 iš 2 304 kartų. Vien kopijos pašalinimo pranašumas mažas ir priklauso nuo kartojimo. Įtraukti visi matavimai.

[Visas pirmas procesas](ffn-dh-2026-12-15.txt) truko 60,88 s, [antras](ffn-dh-repeat-2026-12-15.txt) – 65,66 s. Į šias trukmes papildomai įeina kompiliavimas, svorių paruošimas, apšilimas, FP32 etalonas, tikslumo patikros ir išteklių atlaisvinimas. Palyginimui naudotos penkios ANE programos, atskiram variantui keturios. Keičiant svorius perkompiliavimo nebuvo. Matuotas vienas FFN sluoksnis su sintetiniais duomenimis. Mokymas nepaleistas, mokymo kodas nepakeistas.

## Gradientų tikslumas

Visi 6 912 matavimų išlaikė 0,5 % santykinės L2 paklaidos ribą prieš CPU „Accelerate“ FP32 etaloną. Kiekviename trejete abu vėlesni rezultatai lyginti su pirmuoju po mastelio grąžinimo. **Sutapo 4 608 iš 4 608 visų šešių gradientų palyginimų bitų tikslumu**.

| Gradientas | Didžiausia viso tenzoriaus santykinė L2 paklaida |
| --- | ---: |
| `dx_ffn` | 0,1003 % |
| `dh1` | 0,0800 % |
| `dh3` | 0,0937 % |
| `dW1` | 0,0853 % |
| `dW2` | 0,1002 % |
| `dW3` | 0,0983 % |

Didžiausia atskiros srities paklaida buvo 0,1038 % (`dW2` išskirties eilutė). Visi numatyti nuliai išliko tikslūs, nebuvo NaN ar begalybių. Atskiri [FP16 kopijos](ffn-dh-copy16-2026-12-15.csv) ir [bendro buferio](ffn-dh-shared16-2026-12-15.csv) paleidimai išlaikė po 192 iš 192 atvejų. Kiekvieno atvejo masteliai, paklaidos ir patikros sutapo su [ankstesniu gate16 rezultatu](ffn-dw2-gate16-2026-12-15.csv).

## Kaip pakartoti

Iš projekto šaknies „Mac“ kompiuteryje su ANE prieiga galima atskirai patikrinti abu variantus, paleisti palyginimą arba peržiūrėti abiejų išsaugotų matavimų suvestinę.

```sh
make -C benchmarks run-ane-dh-shared
make -C benchmarks run-ane-dh-copy
./benchmarks/build/ffn_backward --time-dh > dh.csv 2> dh.log
python3 benchmarks/ffn_stability_summary.py benchmarks/ffn-dh-2026-12-15.csv benchmarks/ffn-dh-repeat-2026-12-15.csv
```
