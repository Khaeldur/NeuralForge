# Kiek laiko kainuoja ANE gradientų stabilumas

2026-12-15 · „Apple M3 Ultra“ · macOS 26.2 · „NeuralForge“ `859c77f`

**Leidus iki keturių grupių, viena FFN įvestis šiame rinkinyje vidutiniškai užtruko 7,83 ms.** Tai 2,42 ms (+44,8 %) daugiau nei su viena grupe ir 0,50 ms (+6,8 %) daugiau nei leidus dvi. Tik keturių grupių režimas išlaikė 0,5 % santykinės L2 paklaidos ribą visais 192 atvejais. Įprastoms tankioms įvestims be išskirčių visi trys režimai pasirinko vieną grupę ir užtruko 5,41–5,45 ms.

## Kai tikrai reikia 1, 2 ir 4 grupių

Čia lyginamos tos pačios `mixed_dy` įvestys su trijų skirtingų dydžių išskirtimis. Kiekvienam režimui teko 12 svorių rinkinių po 6 kartojimus. Kiekviena papildoma grupė kartoja ANE atgalinę eigą ir tris svorių gradientų sandaugas. Tiesioginė eiga atliekama vieną kartą.

| Faktinės grupės | ANE iškvietimai | Tik gradientai | Visa FFN trukmė | Santykis su 1 grupe | Blogiausia tikrintos srities paklaida | Praėjo |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 5 | 3,925 ms | 5,397 ms | 1,00× | 100 % | 0/72 |
| 2 | 9 | 7,770 ms | 9,231 ms | 1,71× | 15,132 % | 0/72 |
| 4 | 17 | 15,460 ms | 16,938 ms | 3,14× | 0,103 % | 72/72 |

**Vien gradientų skaičiavimas su keturiomis grupėmis užtruko 3,94 karto ilgiau.** Su dviem grupėmis bendros tenzorių paklaidos atitiko ribą, tačiau mažesnių reikšmių paklaida viršijo ją visose 12 įvesčių. Atskiros patikros aprašytos [stabilumo bandyme](ffn-stability.md).

## Visas 192 atvejų rinkinys

Čia 2 ir 4 žymi didžiausią leidžiamą grupių skaičių. Iš 192 atvejų keturių grupių režimas 96 kartus panaudojo vieną grupę, 84 kartus dvi ir 12 kartų keturias. Šis pasiskirstymas pasirinktas atsparumui tikrinti. Tikrame mokyme išskirčių dažnis nežinomas.

| Grupių riba | Tik gradientai, vid. | Visa trukmė, vid. | 95-asis procentilis | 1 152 vykdymų suma | Pokytis nuo 1 grupės | Praėjo visi 6 kartojimai |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 3,939 ms | 5,405 ms | 5,777 ms | 6 226,51 ms | – | 120/192 |
| 2 | 5,874 ms | 7,328 ms | 9,599 ms | 8 442,29 ms | +35,6 % | 180/192 |
| 4 | 6,363 ms | 7,826 ms | 16,602 ms | 9 015,43 ms | +44,8 % | 192/192 |

Tik gradientų vidutinė trukmė padidėjo 49,1 % leidus dvi grupes ir 61,5 % leidus keturias. Keturių grupių režimo didžiausia viso tenzoriaus L2 paklaida buvo 0,1003 %, atskiros srities – 0,1038 %. Visų režimų rezultatai buvo baigtiniai. Visos pozicijos, kuriose pagal įvesties struktūrą tikėtinas nulis, liko tiksliai lygios nuliui.

### Vidutinė trukmė vienai įvesčiai milisekundėmis

| Įvestys | Riba | Tiesioginė eiga | Gradientų paruošimas | ANE gradientų vykdymas | Perdavimas ir kita | FP32 sumavimas | Iš viso |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Visos | 1 | 1,466 | 0,155 | 1,819 | 1,362 | 0,603 | 5,405 |
| Visos | 2 | 1,454 | 0,205 | 2,746 | 2,023 | 0,900 | 7,328 |
| Visos | 4 | 1,463 | 0,220 | 2,979 | 2,190 | 0,974 | 7,826 |
| Mišrios išskirtys | 1 | 1,472 | 0,156 | 1,815 | 1,354 | 0,600 | 5,397 |
| Mišrios išskirtys | 2 | 1,461 | 0,242 | 3,676 | 2,665 | 1,187 | 9,231 |
| Mišrios išskirtys | 4 | 1,478 | 0,421 | 7,367 | 5,306 | 2,367 | 16,938 |

Iš papildomų 2,42 ms visame rinkinyje apie 1,16 ms teko sinchroniniams ANE gradientų iškvietimams, 0,83 ms duomenų perdavimui ir kitoms sąnaudoms, 0,37 ms FP32 sumavimui ir 0,06 ms paruošimui. Suapvalintos lentelės dalys gali nežymiai skirtis nuo bendros sumos.

## Matavimo ribos

[Matavimo programa](ffn_stability_time.h) lygina [tuos pačius skaičiavimus](ffn_stability.h) su ta pačia mastelio taisykle. Vienos grupės etalonas yra `boost`, nes `two` ir `bands` taiko tą patį daugiklį. Tik grupių riba skiriasi. Kiekvienai įvesčiai panaudotos visos šešios režimų eiliškumo permutacijos. Taip kiekvienas režimas dukart užėmė kiekvieną vietą. Po kiekvieno vykdymo palyginti visi šeši gradientai su FP32. Visų 3 456 matavimų tikslumo rodikliai sutapo su ankstesniais [vienos](ffn-stability-boost-2026-12-15.csv), [dviejų](ffn-stability-two-2026-12-15.csv) ir [keturių](ffn-stability-bands-2026-12-15.csv) grupių žurnalais.

- Visa įvesties trukmė prasideda prieš RMSNorm ir baigiasi gavus šešis FP32 gradientus. Tiesioginė eiga apima CPU darbą, perdavimą ir ANE. CSV laukas `forward_ane_ms` yra `forward_ms` dalis. Gradientų trukmė lygi `total_ms − forward_ms`.
- Paruošimas apima buferių nunulinimą, grupių sudarymą ir mastelio parinkimą bei taikymą. ANE stulpelyje matuoti sinchroniniai atgalinės eigos ir trijų `dW` kvietimai. FP32 sumavimas apima mastelio grąžinimą. Likusi gradientų trukmė apima transponavimą, FP16 konvertavimą, `IOSurface` įrašymą bei nuskaitymą ir ciklo sąnaudas.
- [Bendros sąnaudos](ffn-stability-time-2026-12-15.txt) visiems režimams matuotos vieną kartą. Keturios programos paruoštos ir įkeltos per 2 474,32 ms, 12 svorių rinkinių įrašyti per 23,78 ms, apšilimas truko 64,51 ms, išteklių atlaisvinimas – 34,56 ms. Procesas su duomenų generavimu, FP32 etalonu, patikromis ir išvestimi užtruko 59,88 s. Šios bendros sąnaudos į atskirų įvesčių laikus neįskaičiuotos.

Matuotas vienas FFN sluoksnis su sintetiniais duomenimis. Mokymas nepaleistas, `cli/` ir `vendor/` nepakeisti.

## Pakartojimas

[Išsaugoti matavimai](ffn-stability-time-2026-12-15.csv) tikrinami [suvestinės programa](ffn_stability_summary.py). Iš projekto šaknies naują matavimą galima paleisti „Mac“ kompiuteryje su ANE prieiga.

```sh
python3 benchmarks/ffn_stability_summary.py benchmarks/ffn-stability-time-2026-12-15.csv
make -C benchmarks build/ffn_backward
./benchmarks/build/ffn_backward --time-stability > timings.csv 2> timings.log
python3 benchmarks/ffn_stability_summary.py timings.csv
```
