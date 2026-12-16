# „Stories110M“ FFN mokymas per ANE

2026-12-16 · „Apple M3 Ultra“ · „NeuralForge“ `859c77f` su vietiniu bandymu

**Sujungtas `dy` ciklas išlaikė identiškus mokymo rezultatus. Viso mokymo pagreitėjimas nepatvirtintas.** Naujasis variantas greitesnis dviejose iš keturių serijų. Atskiras [sintetinis bandymas](ffn-dy-band.md) rodo, kur sumažėjo paruošimo sąnaudos.

## 1. Visas FFN blokas su tikru tekstu

[Bandymo kodas](ffn_stories.h) skaito vietinį `models/stories110M.bin` su bendrais įvesties ir klasifikatoriaus svoriais. Naudojami `models/tokenizer.bin` ir `vendor/ANE/training/tinystories_data00.bin`. Pastarojo žetonai išsikoduoja į istorijas. Mažasis 50 000 žetonų failas iš `models/` paliktas nuošalyje dėl beveik tolygaus žetonų pasiskirstymo.

Pirmo teksto lango tikras kryžminės entropijos gradientas perduodamas atgal per visus 12 sluoksnių. Kiekviename sluoksnyje abu variantai gauna vienodą įvestį ir tą patį `dy`. Po apšilimo kiekviename sluoksnyje matuojamos šešios poros keičiant vykdymo tvarką. Į kainą įtrauktas įvesčių bei svorių paruošimas, RMSNorm, tiesioginė eiga, rezultato nuskaitymas, ANE atgalinė eiga, trys svorių gradientai ir įvesties gradientas per RMSNorm bei liekamąją jungtį. Etaloniniai skaičiavimai ir palyginimai vyksta už laikmačio ribų.

| Matavimas | Poros | `dyread16`, ms | `dyband16`, ms |
|---|---:|---:|---:|
| Vidutinis visas blokas | 288 | 5,6519 | 5,6418 |
| Visas blokas, kai reikia skaidymo | 24 | 7,2023 | 7,2060 |
| Vien `dy` paruošimas, kai reikia skaidymo | 24 | 0,1231 | 0,1110 |

Skaidant grupes paruošimo vidurkis sumažėjo 9,80 %. Tose pačiose porose visas blokas paspartėjo 12 kartų iš 24. Visos tiesioginės išvestys, šešių gradientų rinkiniai, maksimumai ir masteliai sutapo bitų tikslumu. Į priekį pakartotinai apskaičiuoti rezultatai sutapo su mokymo aktyvacijomis.

| Didžiausia santykinė L2 paklaida prieš „Accelerate“ FP32 | Procentai |
|---|---:|
| `dx_ffn` | 0,1372 |
| `dh1` | 0,1058 |
| `dh3` | 0,1477 |
| `dW1` | 0,1106 |
| `dW2` | 0,1585 |
| `dW3` | 0,1493 |
| Įvesties gradientas po RMSNorm ir liekamosios jungties | 0,1040 |
| Tiesioginė išvestis | 0,1841 |

Visi rezultatai tilpo į 0,5 % ribą. Tai kiekvieno bloko atskira paklaida esant tai pačiai įvesčiai. Pirmo ir paskutinio dėmesio sluoksnių įvesties išvestinė papildomai patikrinta centriniais baigtiniais skirtumais. Žurnaluose nurodytos ir didžiausios absoliučios paklaidos.

## 2. Integruotas mokymo bandymas

[Papildomas režimas](ffn_backward.m) veikia tik su `--train-stories`. Įprastas CLI, programėlė, pradiniai modeliai ir kontroliniai taškai nepakeisti. Vienai porai skiriamos keturios dinaminės ANE programos. Jos aptarnauja visus sluoksnius be papildomo kompiliavimo. ANE vykdo FFN tiesioginę ir atgalinę eigą bei skaičiuoja `dW1`, `dW2`, `dW3`. CPU vykdo priežastinį dėmesį su RoPE ir jo atgalinę eigą, normalizavimą, klasifikatorių, FP32 kaupimą ir „Adam“. Mokant atgalinei eigai pakartojama FFN tiesioginė eiga, kad visi sluoksniai galėtų naudoti tuos pačius ANE buferius. Jos laikas įtrauktas.

Atnaujinami 56 623 104 parametrai visų dvylikos sluoksnių W1, W2 ir W3 matricose. Kiti svoriai fiksuoti. Kiekviena serija prasideda iš tų pačių svorių ir nulinės „Adam“ būsenos. Mokymosi sparta 0,00001, β₁ = 0,9, β₂ = 0,999, ε = 10⁻⁸, svorių slopinimas išjungtas. Kiekvienam variantui skirta 12 skirtingų langų po 256 kito žetono prognozes, po vieną atnaujinimą langui. 144 sluoksnių atgalinėse eigose prireikė 34 skaidymų. Variantų vykdymo tvarka keičiama kiekviename žingsnyje.

| Serija | Mokymas, s | Mokymas su 13 patikrų, s | Visas poros procesas, s | Duomenys |
|---|---:|---:|---:|---|
| 1 | 7,386 → 10,741 | 16,863 → 22,635 | 50,377 | [CSV](ffn-stories-2026-12-16.csv) · [žurnalas](ffn-stories-2026-12-16.txt) |
| 2 | 2,280 → 2,254 | 4,883 → 4,853 | 17,095 | [CSV](ffn-stories-2-2026-12-16.csv) · [žurnalas](ffn-stories-2-2026-12-16.txt) |
| 3 | 2,193 → 2,199 | 4,698 → 4,727 | 14,908 | [CSV](ffn-stories-3-2026-12-16.csv) · [žurnalas](ffn-stories-3-2026-12-16.txt) |
| 4 | 2,227 → 2,201 | 4,734 → 4,691 | 14,811 | [CSV](ffn-stories-4-2026-12-16.csv) · [žurnalas](ffn-stories-4-2026-12-16.txt) |
| Mediana | 2,253 → 2,228 | 4,808 → 4,790 | | |

Rodyklės kryptis nuo `dyread16` į `dyband16`. Visas procesas apima ir įkėlimą, kompiliavimą, atskirus bloko matavimus, abiejų variantų mokymą, patikras ir generavimą. Pirmoje serijoje vienas žingsnis truko 5,852 s. Serija įtraukta, priežastis nenustatyta. Keturių serijų mokymo vidurkiai 3,522 ir 4,349 s. Medianų santykis 1,012×, skirtumas 25,8 ms. Atskirų porų sutaupymo mediana 1,35 ms žingsniui. Naujasis variantas laimėjo 26 iš 48 žingsnių. Šis skirtumas per mažai pastovus, kad pateisintų numatytojo mokymo kelio keitimą.

## 3. Kokybė ir laikas iki to paties nuostolio

Prieš mokymą ir po kiekvieno žingsnio abiejų modelių svoriai, abu „Adam“ momentai ir visi kontrolinio teksto klasifikatoriaus išėjimai prieš `softmax` sutapo bitų tikslumu. Kiekvienai patikrai abu modeliai atskirai atliko FP32 prognozę keturiuose atidėtuose languose. Pradžios parinktos nuo BOS skirtingose failo dalyse. Langų pozicijos nesikerta. Nežinoma, ar šie pasakojimai buvo pradiniame modelio mokyme. Visos keturios serijos kartoja tą pačią užduotį ir tuos pačius duomenis.

| Abiem variantams | Pradžia | Po 3 072 mokymo žetonų |
|---|---:|---:|
| Vidutinė neigiama logaritminė tikimybė (NLL) | 0,661987 | 0,662120 |
| PPL = exp(NLL) | 1,938641 | 1,938899 |
| Teisinga pirmoji prognozė | 797 / 1 024 | 799 / 1 024 |

**Tikslas 0,651987** pasirinktas prieš mokymą kaip 0,01 nato sumažėjimas nuo pradinio NLL. Per 12 žingsnių jo nepasiekė nė vienas variantas. Laikas iki šio pagerėjimo nežinomas. Lentelėje palyginta trukmė iki to paties 12-ojo žingsnio ir tos pačios galutinės NLL. Kontrolinis nuostolis padidėjo 0,000133, nors dviem žetonais daugiau atspėta iš pirmo karto.

Pagal bendrą sąlyginę dviejų galimų tęsinių logaritminę tikimybę abu variantai po mokymo pasirinko teisingą atsakymą 6 iš 6 angliškų ir 0 iš 2 lietuviškų pavyzdžių. Lietuviški pavyzdžiai apie sudėtį ir Lietuvos sostinę pateikti ASCII rašyba. Tęsinių ilgio skirtumai gali veikti tokį įvertį. Naudojant keturias atidėtų istorijų pradžias po 16 žetonų, abu variantai sugeneravo po 16 vienodų tolesnių žetonų kiekvienai pradžiai. Kiekvienoje pozicijoje rinktas tikėtiniausias žetonas. Tai siaura atkartojamumo patikra. Žmonės atvirų atsakymų nevertino. Ilgo mokymo poveikis ir bendras gebėjimas atsakyti lietuviškai lieka neįvertinti.

## Atkūrimas

Projekto šaknyje, „Mac“ su prieiga prie ANE. Pirmos dvi komandos sukuria programą ir paleidžia naują porinį bandymą. Paskutinė [patikra](ffn_stories_summary.py) perskaito keturių išsaugotų serijų CSV ir to paties pavadinimo TXT žurnalus.

```sh
make -C benchmarks build/ffn_backward
./benchmarks/build/ffn_backward --train-stories models/stories110M.bin \
  vendor/ANE/training/tinystories_data00.bin models/tokenizer.bin
python3 benchmarks/ffn_stories_summary.py benchmarks/ffn-stories-2026-12-16.csv \
  benchmarks/ffn-stories-{2,3,4}-2026-12-16.csv
```

Naują bandymą taip pat paleidžia `make -C benchmarks run-ane-stories`. CSV rašomas į standartinę išvestį, žurnalas į klaidų srautą. Atnaujinti svoriai gyvena tik proceso atmintyje.

| Vietinis failas | SHA-256 |
|---|---|
| `models/stories110M.bin` | `515267168726a1ed1317a64a408492e6af3b67c1f71c5bd98c01d9d721803a24` |
| `vendor/ANE/training/tinystories_data00.bin` | `8fed3d0b55e1b47bbb0a854cd5988d6a4bcc2a2d48e3bee44359ce4ae84d26f1` |
| `models/tokenizer.bin` | `50a52ef822ee9e83de5ce9d0be0a025a773d019437f58b5ff9dcafb063ece361` |

