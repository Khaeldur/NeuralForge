# ANE FFN palyginimas nuo „GitHub“ iki gruodžio 16 d.

2026-12-16 · „Apple M3 Ultra“ · „NeuralForge“ · „Stories110M“

[Interaktyvi suvestinė](ffn-comparison-2026-12-16.html) · [Parametrai CSV](ffn-parameters-2026-12-16.csv) · [Žingsniai CSV](ffn-steps-2026-12-16.csv) · [Atskiri procesai CSV](ffn-processes-2026-12-16.csv)

**Rezultatą lemia svorių keitimo dažnis.** Šiame bandyme po kiekvieno žingsnio pasikeitė visų 12 sluoksnių FFN svoriai. Statiniam FFN prireikė po 24 naujas programas kiekvienam žingsniui. Dinaminiams variantams pakako keturių per visą mokymą. Atskirai matuojant vien žingsnius, senasis kelias su CPU skaičiuojamais svorių gradientais buvo greičiausias. Jo gradientų paklaidos žymiai didesnės.

## Ką reiškia trys versijos

1. **„GitHub“** – patikrintas [`main` įrašas 859c77f](https://github.com/Khaeldur/NeuralForge/commit/859c77f19d7070ae26d29e65ccc68331e558fd7d), 2026 m. kovo 10 d. Vietinis `HEAD` sutampa, `cli/` ir `vendor/` nepakeisti. Iš „GitHub“ papildomai patikrintos `cli/main.m`, `cli/Makefile` ir keturių ANE antraščių „Git“ objektų kontrolinės sumos.
2. **Gruodžio 15 d.** – paskutinis tą dieną užfiksuotas [shared16](ffn-dh.md) su bendrais `dh1` ir `dh3`. Režimas išliko vietiniame bandymų kode. Atskiro tos dienos „Git“ įrašo nėra. Tikslumas tikrintas pagal [archyvo 192 įvestis](ffn-dh-shared16-2026-12-15.csv). Mokymo laikas šiam režimui išmatuotas dabar, pritaikius jį dabartiniame matuoklyje.
3. **Gruodžio 16 d.** – [dyband16](ffn-dy-band.md) su bendrais `h1`, `h3`, `gate`, `dy`, tiesioginiu FP32 sumavimu ir sujungtu `dy` skaidymu. Skaičiavimai atliekami per privačią ANE sąsają. Įprastas `neuralforge train` liko nepakeistas.

**Originalus vykdomasis failas.** Iš tų pačių nepakeistų šaltinių surinkta „GitHub“ CLI komanda `benchmark --model models/stories110M.bin --steps 12 --no-ane-extras` atliko [12 tiesioginių eigų](github-cli-859c77f-2026-12-16.jsonl) per 870,2 ms, vidutiniškai 72,51 ms. [Visas procesas](github-cli-859c77f-2026-12-16.txt) truko 8,12 s. [Ši komanda](https://github.com/Khaeldur/NeuralForge/blob/859c77f19d7070ae26d29e65ccc68331e558fd7d/cli/main.m#L1432-L1525) naudoja atsitiktinius žetonus, 1 024 pozicijas ir neatnaujina svorių. Šis rodiklis į mokymo santykius neįtrauktas.

**Bendras mokymo matuoklis.** [Ištraukimo scenarijus](ffn_github_source.py) tikrina šaltinių SHA ir tiesiai iš `cli/main.m` paima 96–106, 751–759 ir 817–860 eilutes. [Senojo FFN vykdymas](ffn_github_cli.m) naudoja originalias MIL programas, įvesties ir išvesties operacijas, sigmoidę, RMSNorm ir asinchroninę „Accelerate“ gradientų eilę. Kvietimo rezultatas papildomai tikrinamas. Pasirinkta pilnų FFN matricų šaka be LoRA ir be papildomų ANE branduolių. [Matuoklis](ffn_github.m) leidžia CPU gradientus skaičiuoti kartu su dėmesio atgaline eiga ir jų sulaukia prieš konkretaus sluoksnio „Adam“ atnaujinimą.

Visur naudojami 768 įvesties ir 2 048 paslėpto sluoksnio kanalai, 12 galvų, 256 pozicijos, 32 000 žodyno vienetų. Atnaujinami 56 623 104 parametrai. Vienas žingsnis atitinka vieną langą. Dėmesys, klasifikatorius, duomenys, optimizatorius ir kontrolinis FP32 vertinimas bendri. [Tikslūs failai, SHA-256 ir nuostatos](ffn-stories.md). Tai trijų FFN kelių palyginimas. Iš jo negalima nustatyti visos senosios programėlės pagreitėjimo, ypač kai svoriai atnaujinami po kelių gradientų kaupimų.

## Dešimt langų ir vienas svorių atnaujinimas

[„GitHub“ konfigūracijoje](https://github.com/Khaeldur/NeuralForge/blob/859c77f19d7070ae26d29e65ccc68331e558fd7d/cli/config.h#L78-L99) `accum_steps = 10`. Šiame bandyme visi trys keliai naudojo pirmus 10 tų pačių langų (2 560 mokymo žetonų). Tik po dešimto lango gradientų suma padalyta iš dešimties ir vieną kartą atliktas „Adam“ atnaujinimas. Su CLI numatytosiomis nuostatomis suderintas kaupimo dažnis. Sekos ilgis 256, mokymosi sparta 0,00001 ir atnaujinamų svorių apimtis liko tokia pati kaip kituose palyginamuose bandymuose.

| Trijų paleidimų medianos | „GitHub“ FFN | Gruodžio 15 d. | Gruodžio 16 d. |
|---|---:|---:|---:|
| FFN kompiliavimai | 24 | 4 | 4 |
| Programų paruošimas | 10,886 s | 1,517 s | 1,480 s |
| Mokymas su „Adam“ | 0,907 s | 1,848 s | 1,646 s |
| Programų atlaisvinimas | 0,084 s | 0,011 s | 0,011 s |
| **Bendra trukmė** | **11,868 s** | **3,376 s** | **3,146 s** |
| Kontrolinė NLL | 0,662111 | 0,661795 | 0,661795 |
| PPL | 1,938880 | 1,938269 | 1,938269 |
| Teisinga pirma prognozė iš 1 024 | 797 | 796 | 796 |

[Visi devyni paleidimai](ffn-accumulation-2026-12-16.csv) atlikti atskiruose procesuose, keičiant vykdymo tvarką. Dabartinio varianto bendra mediana mažesnė 73,49 % prieš „GitHub“ (3,77×) ir 6,81 % prieš gruodžio 15 d. Neskaičiuojant paruošimo ir atlaisvinimo, mokymo mediana ilgesnė 81,51 % prieš „GitHub“ ir trumpesnė 10,96 % prieš gruodžio 15 d. Mažesnis kompiliavimų skaičius ypač svarbus dažnai keičiant svorius.

Abiejų dinaminių variantų atnaujintų svorių SHA-256 sutapo per visas tris serijas. NLL sumažėjo nuo 0,661987 iki 0,661795. Vienu žetonu rečiau teisingai atspėta pirma prognozė. Skirtumas per mažas patikimai išvadai apie teksto kokybę.

## Po vieną atnaujinimą kiekvienam langui

| Rodiklis | „GitHub“ FFN | Gruodžio 15 d. | Gruodžio 16 d. |
|---|---:|---:|---:|
| FFN kompiliavimai | 288 | 4 | 4 |
| FFN ANE iškvietimai | 288 | 822 | 822 |
| Programų paruošimo mediana | 120,139 s | 1,510 s | 1,708 s |
| 12 žingsnių skaičiavimo mediana | 1,465 s | 2,378 s | 2,162 s |
| Atlaisvinimo mediana | 1,045 s | 0,011 s | 0,010 s |
| **Bendros trukmės mediana** | **122,649 s** | **3,899 s** | **3,880 s** |
| Bendros trukmės intervalas | 26,468–123,201 s | 3,392–5,258 s | 3,744–3,960 s |
| Sparta su paruošimu | 25,0 žet./s | 787,9 žet./s | 791,7 žet./s |
| Įtraukus 13 FP32 patikrų | 125,140 s | 6,396 s | 6,360 s |

Kiekvienas rodiklis yra atskira trijų matavimų mediana. Medianos gali būti iš skirtingų serijų. Bendra trukmė pirmiausia susumuota kiekviename paleidime. Joje yra programų paruošimas, 3 072 žetonų apdorojimas, 12 „Adam“ atnaujinimų ir programų atlaisvinimas. Atskirai vertintos kokybės patikros. Modelio skaitymas, procesų paleidimai, laikinas būsenos saugojimas, diagnostika ir generavimas į santykį neįtraukti.

Šioje konfigūracijoje ankstesnės ir dabartinės bendros trukmės medianų santykis siekia 31,61×. **Šio skaičiaus nereikėtų taikyti numatytajam mokymui.** Vien statinių programų paruošimas skirtingose serijose truko 24,035, 120,643 ir 120,139 s. Sistemos kompiliatoriaus talpykla nekontroliuota, skirtumo priežastis nenustatyta. Vien mokymo žingsniams dabartinis variantas sugaišo 47,63 % daugiau laiko nei „GitHub“ FFN. Jis pakartoja tiesioginę eigą ir skirsto gradientus į grupes.

[Statinio kelio vykdyklė](ffn_github_run.py) 12 atnaujinimų padalijo į keturis procesus po 72 statinius FFN kompiliavimus. Po 3, 6 ir 9 žingsnių svorių ir abiejų „Adam“ momentų SHA-256 sutapo tarp visų trijų serijų. Kiekvieną kartą atkūrus būseną sutapo kontrolinė NLL ir teisingų prognozių skaičius. Laikini būsenos failai pašalinti. Dinaminės programos kiekviename atskirame procese aptarnavo visus 12 atnaujinimų.

## Gradiento tikslumas ir teksto prognozės

Abiem FFN programoms paduotos tos pačios pirmo lango aktyvacijos ir aukštesnio sluoksnio gradientai iš dinaminės eigos. Kiekvienam sluoksniui apskaičiuotas atskiras CPU FP32 etalonas. Vieno bloko su paruoštomis programomis vidutinė trukmė buvo 2,740 ms „GitHub“ ir 5,069 ms dabar. Dinaminio bloko laikas apima įvesties ir svorių paruošimą. Statinio bloko svoriai jau buvo programoje. Šis matavimas apima 216 porų, skaičiuojant 12 sluoksnių po šešias poras trijose serijose.

| Didžiausia santykinė L2 | „GitHub“ FFN | Abu gruodžio variantai |
|---|---:|---:|
| `dx_ffn` | 99,8939 % | 0,1372 % |
| `dh1` | 97,4300 % | 0,1058 % |
| `dh3` | 97,8469 % | 0,1477 % |
| `dW1` | 97,6131 % | 0,1106 % |
| `dW2` | 1,7908 % | 0,1585 % |
| `dW3` | 97,5952 % | 0,1493 % |

[Antroje](ffn-github-2-2026-12-16.txt) ir [trečioje](ffn-github-3-2026-12-16.txt) serijose atlikta papildoma to paties lango patikra. Iš 4 718 592 tikrintų `dx_ffn` reikšmių „GitHub“ kelias grąžino 98,6045 % nulių, FP32 etalonas 0 %, dabartinis 0,4556 %. Vien prieš pradinį ANE skaičiavimą padauginus `dy` iš mastelio ir po jo padalijus `dx_ffn` iš to paties skaičiaus, statiniame kelyje liko 0,7869 % nulių, didžiausia `dx_ffn` L2 paklaida sumažėjo iki 0,4383 %. Tai patvirtina jautrumą mažų gradientų masteliui šiame lange. Iš šių rezultatų negalima nustatyti, kuriame konkrečiame ANE veiksme reikšmės tampa nuliais. Papildomas mastelis senosios versijos mokyme netaikytas.

Pradinė NLL visur 0,661987. Po 12 atnaujinimų „GitHub“ FFN davė 0,663043 (PPL 1,940689, 797 iš 1 024 teisingų), abu dinaminiai variantai 0,662120 (PPL 1,938899, 799 iš 1 024). Tikslo 0,651987 nė vienas nepasiekė. Tarp „GitHub“ ir dabartinio varianto sutapo trys iš keturių sugeneruotų tęsinių. Visi teisingai pasirinko šešis angliškus atsakymus ir suklydo abiejuose lietuviškuose. Langai atidėti šiam bandymui, o pradinio modelio mokymo istorija nežinoma. Imtis per maža spręsti apie bendrą atsakymų kokybę.

## Trukmė prieš šiandienos pakeitimus ir po jų

[Keturiose porinėse serijose](ffn-steps-2026-12-16.csv) abiejų variantų programos paruoštos prieš mokymą. Žingsniuose tvarka keičiama AB ir BA. Šis matavimas leidžia palyginti gruodžio 15 ir 16 d. variantus, sumažinant nevienodos apkrovos poveikį. Įtraukti visi matavimai.

| Vieno žingsnio vidurkis | Gruodžio 15 d., ms | Gruodžio 16 d., ms |
|---|---:|---:|
| Pirmas svorių įkėlimas | 24,646 | 23,233 |
| Pirma tiesioginė FFN eiga | 16,396 | 16,493 |
| Pakartotinis svorių įkėlimas | 21,719 | 20,157 |
| Tiesioginės eigos pakartojimas | 17,808 | 16,450 |
| Likusi FFN atgalinė eiga | 50,618 | 35,174 |
| „Adam“ | 23,518 | 23,729 |
| Dėmesys, klasifikatorius ir kiti veiksmai | 48,673 | 48,744 |
| **Iš viso** | **203,376** | **183,980** |

Vidutinė 12 žingsnių trukmė 2,441 → 2,208 s. Sutaupyta 9,54 %, santykis 1,105×. Pagerėjimas nustatytas visose keturiose serijose ir 44 iš 48 žingsnių porų. Dabartinis variantas įkėlimui pakartotinai skiria 20,157 ms, perskaičiavimui 16,450 ms. Kartu tai 36,607 ms, arba 19,90 % žingsnio. Tai išmatuotos sąnaudos. Galimam taupymui įvertinti reikėtų įtraukti aktyvacijų išsaugojimo, svorių išlaikymo ir buferių susiejimo kainą.

Įkėlimas apima W1 ir W3 transponavimą, FP16 paruošimą bei tiesioginės ir atgalinės eigos svorių pateikimą. Perskaičiavimas apima RMSNorm, aktyvacijų įrašymą, ANE iškvietimą ir atgalinei eigai reikalingo išdėstymo paruošimą. Tai atskiri intervalai. `first_ane_ms`, `replay_ane_ms`, `grad_ane_ms`, `grad_setup_ms` yra atitinkamų intervalų dalys. Sename `shared16` kelyje `h` ir `dy` rašomi kartu, todėl izoliuotas `dy_prep_ms` CSV langelis paliktas tuščias.

Viso realaus FFN bloko vidurkis per 288 matavimų poras buvo 7,282 → 5,775 ms (−20,69 %). Įtrauktas svorių įkėlimas. Atkurtos visos 13 ankstesnio [kontrolinio vertinimo](ffn-stories-2026-12-16.csv) NLL reikšmių. Svoriai, abu „Adam“ momentai ir kontroliniai išėjimai tarp gruodžio 15 ir 16 d. variantų sutapo bitų tikslumu.

| Sintetinis FFN su įkeltais svoriais | Porų | Gruodžio 15 d., ms | Gruodžio 16 d., ms |
|---|---:|---:|---:|
| 1 grupė | 1 152 | 5,024 | 3,846 |
| 2 grupės | 1 008 | 8,733 | 6,592 |
| 4 grupės | 144 | 15,851 | 11,829 |
| Visos | 2 304 | 7,323 | 5,546 |

Patikrinta [pirma](ffn-days-ffn-1-2026-12-16.csv) ir [antra](ffn-days-ffn-2-2026-12-16.csv) sintetinė serija. Visiems 192 atvejams išlaikyta 0,5 % riba, o abiejų variantų šeši gradientai bitų tikslumu sutapo 2 304 kartus. Rodikliai gauti tiesioginiu palyginimu, tarpinių etapų procentai nesumuojami.

## Kaip atkartoti

Projekto šaknyje, kompiuteryje su ANE, šios komandos surenka programas ir patikrina jau išsaugotus rezultatus.

```sh
make -C benchmarks build/ffn_github
python3 -B benchmarks/ffn_days_summary.py
```

Naujos serijos paleidžiamos atskirai. CSV pateikiamas standartinėje išvestyje, žurnalas klaidų sraute. „GitHub“ bandymo komanda priima naują failų vardų pradžią ir atsisako perrašyti ankstesnį rezultatą.

```sh
make -C benchmarks run-ane-days
make -C benchmarks run-ane-stories-days
python3 benchmarks/ffn_accumulation.py benchmarks/build/accumulation-retest.csv
python3 benchmarks/ffn_github_run.py benchmarks/build/github-retest
for mode in shared16 dyband16
do
  ./benchmarks/build/ffn_github --single "$mode" models/stories110M.bin \
    vendor/ANE/training/tinystories_data00.bin models/tokenizer.bin
done
```

Poriniai mokymo duomenys ir žurnalai turi pradžią `ffn-days-train-{1,2,3,4}`, o atskirų procesų – `ffn-{github,shared16,dyband16}-{1,2,3}`. Kiekvienai serijai palikti tos pačios datos CSV ir TXT failai. [Patikros programa](ffn_days_summary.py) perskaito rezultatus, lygina su ankstesnėmis patikromis ir iš naujo sukuria tris suvestinių CSV bei HTML.

