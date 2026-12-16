# FP16 tarp ANE ir MLX, matricų sujungimas ir energija

2026-12-16 · „NeuralForge“ · „Stories110M“ · [Parametrai ir rezultatai](ffn-apple-2026-12-16-summary.csv) · [Poriniai skirtumai](ffn-apple-2026-12-16-pairs.csv) · [Gradientų paklaidos](ffn-apple-2026-12-16-gradients.csv)

**Patikimiausiai spartą pagerino MLX matricų sujungimas.** Palyginti su asinchroniniu MLX, žingsnis sutrumpėjo 7,70 %, o energijos įvertis vienam žetonui sumažėjo 3,80 %. Abi kryptys sutapo visose aštuoniose porose. Sujungus matricas ir pirmąją QKV projekciją perkėlus į ANE, žingsnis truko 17,916 ms. Be ANE jis truko 17,925 ms. Skirtumas siekia apie 9,5 mikrosekundės, laimėta 5 iš 8 porų. Kol kas ANE indėlis į bendrą spartą nepatvirtintas.

## Keturių pakeitimų rezultatas

| Režimas | Žingsnis, ms | Žetonų/s | mJ/žetoną | Vidutinė galia, W |
|---|---:|---:|---:|---:|
| MLX, laukiama po kiekvieno žingsnio | 20,455 | 12 515 | 7,889 | 98,73 |
| Asinchroninis MLX, kontrolė | 19,422 | 13 181 | 7,972 | 105,08 |
| MLX + ANE, FP32 kopija | 19,488 | 13 136 | 7,880 | 103,51 |
| MLX + ANE, FP16 kopija | 19,387 | 13 205 | 7,790 | 102,87 |
| MLX + ANE, bendras FP16 buferis | 19,424 | 13 180 | 7,901 | 104,12 |
| Sujungtos MLX matricos, asinchroniškai | 17,925 | 14 281 | 7,669 | 109,52 |
| Sujungtos MLX matricos ir bendras ANE buferis | **17,916** | **14 289** | 7,670 | 109,60 |
| Sujungtos MLX matricos, skaičiavimas atidėtas iki sekos pabaigos | 18,485 | 13 849 | **7,605** | 105,32 |

**1. FP16 iki GPU.** ANE projekcijų pavertimą į FP32 perkėlus iš CPU į kompiliuojamą GPU skaičiavimą, perduodama perpus mažiau baitų. CPU atliekamas rezultato paruošimas ir perdavimas MLX sutrumpėjo nuo 144,7 iki 97,7 µs. Visas žingsnis sutrumpėjo 0,52 % visose aštuoniose porose.

**2. Bendras „IOSurface“.** Su iš anksto susietu buferiu CPU užtruko apie 1,8 µs pateikdamas QKV rezultatą MLX. Sumažėjimas 98,76 % prieš FP32 kopiją taikomas tik šiam perdavimo veiksmui. Laikmatis čia apima buferio pasirinkimą arba atminties skyrimą, kopiją ir MLX masyvo sukūrimą. GPU skaitymas ir FP16 pavertimas FP32 patenka į viso žingsnio laiką. Atskirai tebelieka apie 0,58 ms CPU įvesties paruošimui ir 0,72 ms ANE kvietimui. Šios dalys gali persidengti su ankstesniu GPU darbu. Bendro buferio žingsnis buvo vidutiniškai 0,19 % ilgesnis nei FP16 kopijos.

**3. Matricų ir laukimo mažinimas.** Asinchroninis vykdymas sumažino sinchroninio MLX žingsnio trukmę 5,05 %. Sujungus matricas, papildomai sutaupyta 7,70 % prieš asinchroninį MLX. Perkėlus ir pirmo sluoksnio QKV į ANE, visas laimėjimas prieš asinchroninę kontrolę buvo 7,75 %, prieš sinchroninę – 12,41 %. Vienas galutinis visos sekos pateikimas su sujungtomis matricomis užtruko 3,12 % ilgiau nei tų pačių matricų asinchroninis vykdymas.

**4. Energija.** Mažiausia vidutinė energija užfiksuota atidėjus vykdymą, 7,605 mJ/žetoną. Tai 4,60 % mažiau nei asinchroninio MLX kontrolė ir 0,84 % mažiau nei asinchroninis MLX su sujungtomis matricomis. Pastarasis skirtumas mažas, jį verta patikrinti ilgesnėmis serijomis. Didesnė vidutinė galia nebūtinai reiškia didesnę energiją tam pačiam žetonų skaičiui. Įverčius veikia ir foninė apkrova. Per tris 1,25 s pauzes tų pačių kanalų galios suma buvo 6,81, 12,93 ir 9,50 W.

| Sistema, mJ/žetoną | CPU | GPU | ANE | DRAM |
|---|---:|---:|---:|---:|
| Asinchroninis MLX | 0,5444 | 6,3194 | 0,0000 | 1,1081 |
| Sujungtos MLX matricos | 0,4593 | 6,1165 | 0,0000 | 1,0934 |
| Sujungtos MLX matricos ir ANE | 0,5139 | 6,0636 | 0,0054 | 1,0873 |
| Atidėtas MLX | 0,4600 | 6,0697 | 0,0000 | 1,0753 |

## Ar pasikeitė prognozės

Vertinta bendru CPU FP32 kodu su 1 024 mokymui nenaudotais žetonais. Pradinė NLL 0,66198721 ir 797 teisingos pirmos prognozės. Po 12 atnaujinimų visur gauta 799/1 024. Kontrolinė NLL visur nežymiai pablogėjo. Didžiausias skirtumas tarp variantų buvo apie 0,00000012. Kiekvienam režimui patikrinti aštuoni tie patys pasirinkimai ir keturi tęsiniai iki 16 žetonų. Pasirinkimai sutapo, teisingi 6/8. Klaidingi abu lietuviški atsakymai. Visų keturių tęsinių žetonai sutapo. Tai trumpalaikė skaičiavimų ir atsakymų patikra.

| Pakeitimas | Didžiausia FFN gradientų santykinė L2 prieš MLX | Kontrolinė NLL |
|---|---:|---:|
| Asinchroninė kontrolė | – | 0,662116702 |
| Bendras ANE FP16 buferis | 0,190378 % | 0,662116752 |
| Sujungtos MLX matricos | 0,000321 % | 0,662116709 |
| Sujungtos MLX matricos ir ANE | 0,190402 % | 0,662116825 |

Visiems trims pakeitimams taikyta 0,5 % riba. Kiekvienam palyginta 12 žingsnių × 12 sluoksnių × 3 matricos, iš viso 1 296 patikros. Kiekviename žingsnyje naudoti tie patys kontrolinės trajektorijos svoriai ir žetonai. Visų trijų ANE perdavimo būdų 12 mokymo nuostolių, kontrolinė NLL ir teisingų prognozių skaičius sutapo. Taip pat sutapo abiejų GPU laukimo būdų rezultatai su sujungtomis matricomis.

## Kaip matuota

- 8 režimai po 8 serijas, vykdymo eilė kaitaliota taip, kad kiekvienas režimas po vieną kartą užimtų kiekvieną poziciją. Kiekvienoje serijoje penkis kartus kartojami tie patys 12 langų po 256 žetonus. Vienas „Adam“ atnaujinimas kiekvienam langui, mokymosi sparta 0,00001. Kiekvienas dvyliktukas pradedamas nuo tų pačių pradinio modelio svorių ir nulinės optimizatoriaus būsenos. Vienam režimui teko 480 žingsnių ir 122 880 apdorotų žetonų, iš viso 3 840 žingsnių ir 983 040 žetonų. Mokymo rinkinyje yra 3 072 skirtingos žetonų pozicijos. Tai kartotiniai trumpo mokymo matavimai.
- Atnaujinamos visų 12 sluoksnių FFN matricos W1, W2, W3, iš viso 56 623 104 parametrai. Dėmesio ir įterpinių svoriai fiksuoti. Todėl ANE gali ruošti kito lango pirmojo sluoksnio QKV, kol GPU vykdo ankstesnio lango darbus. Tokios priklausomybės netiktų mokant visus modelio svorius.
- Matuojamas visas mokymo laikas, įskaitant CPU įvesties paruošimą, ANE iškvietimus, perdavimą, GPU skaičiavimą, „Adam“ ir laukimą, kol baigsis GPU darbai. Įkėlimas, kompiliavimas, svorių sujungimas pradinėje būsenoje, buferių susiejimas, apšilimas bei vertinimas vyksta už laikmačio ribų. Žingsnio laikas yra kiekvienos serijos trukmė, padalyta iš 60, ir suvidurkinta tarp serijų. Sparta skaičiuojama iš visų žetonų ir viso laiko.
- `sync` laukia po kiekvieno žingsnio. `async` pateikia kiekvieną žingsnį per `mx.async_eval`, GPU pabaigos sulaukiama kartą po 12 žingsnių. `deferred` sujungia matricas ir visus 12 žingsnių pateikia vienu galutiniu `mx.eval`. Optimizatoriaus žingsniai visais atvejais išlieka nuosekliai priklausomi. `fused` naudoja asinchroninę eilę, sujungia Q/K/V į vieną matricą ir W1/W3 į kitą. Matricų daugybų skaičius šiose dviejose grupėse sumažėja nuo penkių iki dviejų kiekviename GPU sluoksnyje. `fused_share16` pirmą QKV projekciją skaičiuoja ANE.
- [Gimtoji sąsaja](ffn_apple.m) vienam langui skiria 1 179 648 baitų FP16 rezultatą. ANE užklausos išvestis – `IOSurface`, kurią dengia `MTLBuffer`, sukurtas su `newBufferWithBytesNoCopy`. MLX naudoja [„Metal“ DLPack importą](https://ml-explore.github.io/mlx/build/html/usage/numpy.html) su `copy=False`. Patikrinta, kad 12 atvejų sutapo „IOSurface“, „Metal“ ir MLX pradžios adresas, dydis bei išdėstymas. GPU patikrintos visos 7 077 888 reikšmės. Viena 12 buferių grupė naudoja 13,5 MiB. Tas pats buferis vėl rašomas tik sulaukus visų GPU darbų pabaigos. Tai bendras QKV išvesties buferis. Įvesties normalizavimas ir rašymas į ANE tebevyksta CPU.
- [Energijos skaitikliai](ffn_energy.h) imami iš macOS „IOReport“ grupės „Energy Model“. Kiekvienos serijos pradžioje ir pabaigoje nuskaitomi abiejų lusto dalių CPU, ANE ir DRAM bei bendras GPU kanalas. Pagal [kanalų vienetus](https://github.com/sebhildebrandt/macos-smc/blob/main/docs/smc-keys.md) GPU nJ paversti į mJ. Keturių grupių suma padalyta iš žetonų skaičiaus. Tai sistemos skaitiklių įvertis, apimantis kitus procesus. Maitinimo šaltinis, ekranas ir kitos nematuotos dalys į sumą neįtraukti. Fono sąnaudos neatimtos. Lusto energijos rodmenys nėra elektros lizdo matavimas.
- [Žingsnių vykdymas](ffn_apple.py) · [MLX skaičiavimai](ffn_standard.py) · [Žali laikai ir energija](ffn-apple-2026-12-16.csv) · [Skaitiklių ir prognozių žurnalas](ffn-apple-2026-12-16.txt) · [Patikrų programa](ffn_apple_summary.py).

## Atkartojimas

Naudotas „M3 Ultra“, macOS 26.2, „Python“ 3.14 ir MLX 0.32.3. Reikia vietinių „Stories110M“, „TinyStories“ ir žodyno failų, prieigos prie „Metal“, privačios ANE sąsajos bei nurodytų energijos kanalų. Ankstesnėms suvestinėms patikrinti pakanka `python3 -B benchmarks/ffn_apple_summary.py`. Naują matavimą iš projekto šaknies galima paleisti taip.

```sh
set -eu
make -C benchmarks apple
out=$(mktemp -d benchmarks/build/apple.XXXXXX)
python3 -B benchmarks/ffn_apple.py --smoke > "$out/smoke.csv" 2> "$out/smoke.txt"
python3 -B benchmarks/ffn_apple.py > "$out/run.csv" 2> "$out/run.txt"
python3 -B benchmarks/ffn_apple_summary.py "$out/run"
```

Bandymas lokalus. Atnaujinti svoriai ir „Adam“ būsena lieka atmintyje. Pagrindinis mokymo kelias nepakeistas.
