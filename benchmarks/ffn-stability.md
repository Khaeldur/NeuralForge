# ANE gradientų stabilumas esant išskirtims ir nuliams

2026-12-15 · „Apple M3 Ultra“ · macOS 26.2 · „NeuralForge“ `859c77f`

**Skirstant `dy` pagal dydį į ne daugiau kaip keturias grupes, praėjo 192 iš 192 bandymų.** Vieno FFN sluoksnio didžiausia santykinė L2 paklaida prieš FP32 buvo 0,1003 % visam tenzoriui ir 0,1038 % atskirai tikrintose srityse. Visose 262 978 560 pozicijų, kuriose pagal įvesties struktūrą tikėtinas nulis, gautas tikslus nulis. Nė viename iš keturių režimų šešių gradientų rezultatuose neaptikta `NaN` ar begalybės.

## Palyginimas

Kiekvienas režimas gavo tas pačias 16 sintetinių įvesčių rūšių su 12 svorių rinkinių. Lentelės nuorodos atveria visų įvesčių rezultatus. Kad atvejis praeitų, kiekvienas tikrinamas tenzorius ir atskirai tikrinama jo dalis turėjo atitikti **0,5 %** ribą bei nulių ir baigtinumo reikalavimus.

| Mastelio parinkimas | Praėjo | Blogiausia viso tenzoriaus L2 | Pozicijos be išskirčių | Atskira pozicija su išskirtimi |
| --- | ---: | ---: | ---: | ---: |
| [Vienas mastelis pagal maksimumą](ffn-stability-peak-2026-12-15.csv) | 84/192 | 22,0404 % | 100 % | 100,0766 % |
| [32 kartus didesnis mastelis](ffn-stability-boost-2026-12-15.csv) | 120/192 | 1,0143 % | 100 % | 100 % |
| [Iki dviejų grupių](ffn-stability-two-2026-12-15.csv) | 180/192 | 0,1003 % | 15,1316 % | 11,6142 % |
| [Iki keturių grupių](ffn-stability-bands-2026-12-15.csv) | 192/192 | 0,1003 % | 0,0974 % | 0,1038 % |

**Kodėl svarbu tikrinti atskiras pozicijas.** Su dviem grupėmis visi 12 mišrių išskirčių atvejų atitiko bendrą tenzoriaus ribą. Tačiau didelių reikšmių įtaka L2 normai paslėpė iki 15,13 % siekiančią `dx_ffn` paklaidą kitose sekos pozicijose. Keturių grupių režimu tų pačių mišrių atvejų blogiausia `dx_ffn` paklaida pozicijose be išskirčių buvo mažesnė nei 0,1 %.

| Gradientas | Blogiausia viso tenzoriaus L2 su iki keturių grupių |
| --- | ---: |
| `dx_ffn` | 0,1003 % |
| `dh1` | 0,0800 % |
| `dh3` | 0,0937 % |
| `dW1` | 0,0853 % |
| `dW2` | 0,1002 % |
| `dW3` | 0,0983 % |

## Kaip atliktas bandymas

[Programa](ffn_stability.h) naudoja [ankstesnio bandymo](ffn-backward.md) matmenis 768 × 2048, sekos ilgį 256 ir sėklas 42–47. Kiekvienai sėklai yra A ir B svoriai. FP32 etalonas skaičiuojamas CPU su „Accelerate“ iš originalių įvesčių. ANE skaičiuoja tiesioginės eigos aktyvacijas, `dx_ffn`, `dh1`, `dh3` ir tris svorių gradientų sandaugas. CPU atlieka RMSNorm, skirstymą, konvertavimą ir FP32 sumavimą. Tikrinta FFN šaka iki RMSNorm atgalinės eigos ir liekamosios jungties pridėjimo.

- `dense` naudoja tolygiai sugeneruotą `dy`, kurio amplitudė 1/1024. `recovery` pakartoja tą pačią įvestį po visų kitų atvejų. Visų keturių režimų pradinės ir pakartotinės metrikos sutapo.
- `dy16`–`dy1048576` vieną iš 196 608 reikšmių pakeičia 16, 64, 256, 4096, 65 536 arba 1 048 576 kartus už bazinę amplitudę didesne reikšme. `eight_dy` įterpia aštuonias skirtingų ženklų 65 536 kartų išskirtis. `mixed_dy` įterpia po vieną teigiamą ir neigiamą 16, 4096 ir 1 048 576 kartų išskirtį.
- `zero_dy`, `zero_x` ir `both_zero` tikrina visiškai nulinį `dy`, nulinę įvestį `x` ir abu kartu. `lone_dy` palieka vieną nenulinį `dy` elementą. `masked` atskirai nunulina kas ketvirtą sekos poziciją ir kas aštuntą kanalą įvestyse `x` ir `dy`. `eight_x` tikrina aštuonias ±4096 išskirtis prieš RMSNorm.

CSV stulpeliuose `*_l2` pateikta `‖ANE − FP32‖₂ / ‖FP32‖₂` vieneto dalimis, `*_abs` – didžiausias absoliutus skirtumas. Nulinio etalono L2 pažymėta brūkšniu ir reikalaujama tikslaus nulio. Kai `dy` turi išskirčių ir nenulinį foną, `*_bg` vertina likusias pozicijas kartu, `*_spike` – blogiausią atskirai vertintą poziciją su išskirtimi. Pirmiems trims gradientams tai sekos pozicijos, `dW2` – eilutės. `dW1` ir `dW3` sumuoja visų sekos pozicijų įnašus, todėl jiems lyginamos visos matricos. CSV brūkšnys taip pat žymi netaikomą dalinę metriką.

## Mastelio parinkimas ir kaina

Visiškai nuliniam `dy` taikomas daugiklis 1 ir vykdoma įprasta ANE eiga. Kitu atveju `peak` parenka dvejeto laipsnį, kad didžiausia absoliučioji reikšmė patektų į [1, 2). `boost`, `two` ir `bands` siekia [32, 64). Grupavimui naudojamos tik gautos `dy` reikšmės. Kai maksimumas viršija 16 kartų kvadratinį vidurkį (RMS), atskiriamos reikšmės, kurių modulis bent 1/16 maksimumo. Procesas kartojamas likusiai daliai iki pasirinkto grupių skaičiaus, į paskutinę įtraukiant visą likutį. Skaičiai 16 ir 32 pasirinkti šiam eksperimentui.

Esant fiksuotoms aktyvacijoms visi šeši gradientai tiesiškai priklauso nuo `dy`. Kiekvienos grupės rezultatas FP32 tikslumu dalijamas iš jos daugiklio ir pridedamas prie bendro rezultato. Tiesioginė eiga atliekama kartą, kiekvienai grupei reikia vieno ANE atgalinės eigos ir trijų `dW` iškvietimų. Iš 192 atvejų 96 užteko vienos grupės, 84 prireikė dviejų ir 12 – keturių. Per paleidimą kompiliuotos keturios ANE programos. Pakartojus `bands` sutapo visa CSV išvestis.

Šie skaičiai apibūdina tikslumą su sintetinėmis įvestimis. Papildomų iškvietimų trukmė, kitokie išskirčių pasiskirstymai, perpildymo rizika kituose sluoksniuose ir mokymo konvergencija dar neišmatuoti. Mokymas nepaleistas, `cli/` ir `vendor/` nepakeisti.

## Pakartojimas

Iš projekto šaknies „Mac“ kompiuteryje su ANE prieiga galima vykdyti šias komandas.

```sh
make -C benchmarks run-ane-stability
./benchmarks/build/ffn_backward --stability peak
./benchmarks/build/ffn_backward --stability boost
./benchmarks/build/ffn_backward --stability two
```

Pirmoji komanda vykdo `bands`. Likę trys kontroliniai režimai šiame kompiuteryje grąžino kodą 1 dėl CSV pažymėtų tikslumo klaidų. Ankstesnė `make -C benchmarks run-ane-chain-auto` patikra taip pat pakartota. Visi palyginimo rezultatai ir kompiliavimų skaičius sutapo su ankstesniu žurnalu.
