# „NeuralForge“ · FFN svorių gradientai ir mokymas per ANE

[English research guide](../docs/research/README.md) · [Tyrimo aprašas lietuviškai](../docs/research/modeliai-lt.md) · [Didesnių modelių scenarijai](../docs/research/tables-lt.md)

Išsaugotus abiejų mokymosi spartų žurnalus galima patikrinti be modelių ar ANE. Projekto šaknyje paleiskite `python3 -B benchmarks/verify_archive.py`. Ši patikra neatlieka mokymo ir neperrašo rezultatų.

**2026-12-16 · [256 žingsniai su 0,000003 mokymosi sparta](ffn-stream-lr3.md)** · [Palyginimas su 0,00001](ffn-stream-lr3-2026-12-16-rates.csv) · [Laikas ir energija](ffn-stream-lr3-2026-12-16-summary.csv) · [Kokybė](ffn-stream-lr3-2026-12-16-quality.csv)

Po 256 žingsnių liko 7 236/9 216 teisingų prognozių, palyginti su pradinėmis 7 237 ir ankstesnėmis 7 218. Visi pasirinkimai ir tęsiniai sutapo su pradiniu modeliu. Pirmojo sluoksnio dW1 ir dW3 viršijo 0,5 % ribą 168-ame žingsnyje. Po apšilimo ANE ir MLX derinys vidutiniškai sutaupė 0,12 % laiko ir 0,57 % energijos. Per vieną seką paruošimas neatsipirko.

**2026-12-16 · [256 nuoseklūs žingsniai, Wₒ per GPU](ffn-stream.md)** · [Sparta ir energija](ffn-stream-2026-12-16-summary.csv) · [Gradientai](ffn-stream-2026-12-16-errors.csv) · [Atsakymai](ffn-stream-2026-12-16-quality.csv)

Po apšilimo 256 žingsniai truko 4,563 s ir sunaudojo 500,54 J su ANE bei MLX, 4,573 s ir 510,43 J su optimizuotu MLX. Vienkartinis paruošimas neatsipirko. Didžiausia gradientų paklaida su vienodais svoriais 0,4951 %, mokantis atskirai vieną kartą pasiekė 0,5081 %. Galutinės prognozės sutapo. Abu režimai teisingai prognozavo 19 žetonų mažiau už pradinį modelį.

**2026-12-16 · [QKV, RoPE, SDPA ir Wₒ vienoje ANE programoje](ffn-wo.md)** · [Suvestinė](ffn-wo-2026-12-16-summary.csv) · [Mastelio palyginimas](ffn-wo-2026-12-16-scale.csv)

Papildomo pagreitėjimo negauta. Mažiau svyravusiuose 2 ir 4 paleidimuose Wₒ per ANE truko 17,752 ms/žingsnį, ankstesnis SDPA variantas 17,661 ms, optimizuotas MLX 17,739 ms. Energijos sutaupymas nepatvirtintas. Su 128× Wₒ masteliu didžiausia FFN gradientų paklaida prieš MLX sumažėjo nuo 1,101 % iki 0,300 %. Atsakymai sutapo. Palyginimui išsaugoti visi keturi paleidimai.

**2026-12-16 · [QKV, RoPE ir SDPA vienoje ANE programoje](ffn-sdpa.md)** · [Suvestinė](ffn-sdpa-2026-12-16-summary.csv) · [Poriniai skirtumai](ffn-sdpa-2026-12-16-pairs.csv)

GPU gauna vieną 384 KiB dėmesio išvestį. Apšilusio modelio žingsnis truko 17,866 ms, 0,83 % trumpiau už ankstesnį ANE ir 0,57 % trumpiau už optimizuotą MLX. Energija 7,802 mJ/žetoną, patikimo sutaupymo nenustatyta. Per 576 žingsnius ANE paruošimas neatsipirko. Visos 3 060 kaukės patikrų praėjo, didžiausia FFN gradientų santykinė L2 paklaida prieš MLX 0,299222 %. Kontroliniai atsakymai sutapo.

**2026-12-16 · [QKV ir RoPE vienoje ANE programoje](ffn-rope.md)** · [Suvestinė](ffn-rope-2026-12-16-summary.csv) · [Poriniai skirtumai](ffn-rope-2026-12-16-pairs.csv)

Kaitaliojant režimus kas 24 žingsnius gauta 17,986 ms ir 7,690 mJ/žetoną. Prieš ankstesnį ANE variantą žingsnis sutrumpėjo 0,012 %, energija padidėjo 0,66 %. Pastovaus pranašumo prieš optimizuotą MLX nepatvirtinta. Didžiausia FFN gradientų L2 prieš MLX 0,191751 %, teisingi 7 231/9 216 žetonų, visi kontroliniai tęsiniai sutapo.

**2026-12-16 · [Fiksuoti QKV ANE programoje](ffn-qkv.md) · [MLX, „MLX-LM“ ir „PyTorch MPS“ palyginimas](ffn-tools.md)** · [QKV suvestinė](ffn-qkv-2026-12-16-summary.csv) · [Įrankių suvestinė](ffn-tools-2026-12-16-summary.csv)

12 įvesties buferių užima 4,5 MiB vietoje 45 MiB. Su lentele ANE kvietimo sutrumpėjimo mediana 32,84 %, viso žingsnio 0,11 %. Papildomo energijos taupymo prieš tą patį variantą su dinaminiais svoriais nepatvirtinta. Keturių įrankių bandyme visi teisingai prognozavo 7 231 iš 9 216 žetonų, keturi tęsiniai sutapo.

**2026-12-16 · [„Metal“ ruošiama ANE įvestis](ffn-input.md)** · [Du paleidimai ir suvestinė](ffn-input-2026-12-16-summary.csv) · [16 porų palyginimas](ffn-input-2026-12-16-pairs.csv)

GPU ruošia ANE įvestį be CPU darbo su aktyvacijomis kiekviename žingsnyje. FP16 lentelė sutrumpino paruošimą nuo 495,5 iki 38,1 µs. Visas žingsnis 17,749 ms, palyginti su 17,803 ms ankstesniame ANE variante ir 17,818 ms optimizuotame MLX. Vienkartinės sąnaudos per 960 žingsnių neatsipirko. Gradiento L2 iki 0,190489 %, kontroliniai atsakymai sutapo.

**2026-12-16 · [Bendras ANE ir MLX buferis, sujungtos matricos ir energija](ffn-apple.md)** · [8 režimų CSV](ffn-apple-2026-12-16-summary.csv) · [Poriniai skirtumai](ffn-apple-2026-12-16-pairs.csv)

Asinchroninis MLX su sujungtomis matricomis pasiekė 14 281 žet./s ir 7,669 mJ/žetoną. Pridėjus ANE su bendru FP16 buferiu gauta 14 289 žet./s ir 7,670 mJ/žetoną. Atskiras ANE pranašumas nepatvirtintas. Patikrinta 1 296 FFN gradientų matricų porų.

**2026-12-16 · [Dėmesys per ANE ir lygiagretus darbas su MLX](ffn-attention.md)** · [Suvestinė CSV](ffn-attention-summary-2026-12-16.csv)

11 iš 12 dėmesio sluoksnių perkelti į ANE abiem kryptimis, pirmasis liko CPU FP32. Mišrus variantas išlaikė 0,5 % ribą. Viso žingsnio pagreitėjimas nepatvirtintas. Atskirame palyginime asinchroninis MLX sutrumpino laiką 4,55 %, o ANE atliekamos pirmojo sluoksnio QKV projekcijos šį laiką pailgino 1,15 %.

**2026-12-16 · [„Stories110M“ palyginimas su MLX ir „Accelerate“](ffn-standard.md)** · [192 žingsnių CSV](ffn-standard-2026-12-16.csv)

Atnaujinant visų sluoksnių FFN po kiekvieno 256 žetonų lango, vienas žingsnis per MLX truko 21,01 ms, per CPU „Accelerate“ 120,85 ms, su ANE ir CPU 175,11–177,36 ms. Po 12 atnaujinimų visi variantai teisingai atspėjo 799 iš 1 024 žetonų.

**2026-12-16 · [Spartinimo planas](ffn-acceleration-plan.md)** · [„Stories15M“, „Stories42M“ ir „Stories110M“ bandymas](ffn-reuse.md) · [Parametrai CSV](ffn-reuse-summary-2026-12-16.csv)

Pakartotinai naudojant paskutinio sluoksnio duomenis sutapo visų 156 porinių atnaujinimų svoriai, „Adam“ momentai ir kontrolinės prognozės. Visose keturiose serijose laikas trumpėjo su 15M abiem režimais ir su 42M kaupiant. Su 110M pagreitėjimas nepatvirtintas.

**2026-12-16 · [„GitHub“, gruodžio 15 ir 16 d. palyginimas](ffn-days.md)** · [Interaktyvūs rodikliai](ffn-comparison-2026-12-16.html) · [Parametrai CSV](ffn-parameters-2026-12-16.csv) · [Kiekvieno žingsnio laikas](ffn-steps-2026-12-16.csv)

Kaupiant dešimties langų gradientus ir vieną kartą atnaujinant visų 12 sluoksnių FFN, bendros trukmės medianos su kompiliavimu buvo 11,868 s, 3,376 s ir 3,146 s. Vien skaičiavimo dalis greičiausia „GitHub“ kelyje, kuriame `dW` skaičiuoja CPU. Didžiausia šešių gradientų L2 paklaida prieš FP32 ten siekė 99,8939 %, abiejuose dinaminiuose variantuose 0,1585 %. Tai atskiras FFN mokymas su tikru tekstu. Toliau aprašyti ankstesni matavimai.

2026-12-15 · „Apple M3 Ultra“ · macOS 26.2 (25C56) · Apple Clang 17.0.0 · projekto „Git“ versija `859c77f`

**Tris FFN svorių gradientus pavyko skaičiuoti tiesiogiai „Apple Neural Engine“ (ANE).** W1 ir W3 sujungimas sumažino šio varianto trukmę 11,4 %. Net ir sujungtas variantas, įskaitant konvertavimą ir kaupimą CPU, užtruko 2,23 karto ilgiau už tame pačiame bandyme matuotą „Accelerate“.

[Tyrimų apžvalga](#kas-pasikeitė-nuo-2026-m-kovo-iki-gruodžio-15-d) pateikta po matavimų. [Atskirame FFN tiesioginės eigos bandyme](ffn-weights.md) patikrinta, kiek laiko sutaupė pakartotinis ANE programos naudojimas pasikeitus svoriams.

[Dinaminės atgalinės eigos bandyme](ffn-backward.md) ANE vienu iškvietimu skaičiuoja `dx_ffn`, `dh1` ir `dh3`. Patikrintas ir svorių gradientų tikslumas, kai įvesties gradientai labai maži.

[Gradientų stabilumo bandyme](ffn-stability.md) patikrintos išskirtys ir nulinės įvestys. Skirstant `dy` pagal dydį į ne daugiau kaip keturias grupes 0,5 % ribą išlaikė visi 192 atvejai.

[Vienos, dviejų ir keturių grupių trukmės palyginime](ffn-stability-time.md) leidus iki keturių grupių vidutinė FFN trukmė padidėjo 44,8 % šiame sintetinių įvesčių rinkinyje. Įprastoms įvestims be išskirčių visiems režimams užteko vienos grupės.

[Sujungus dW1 ir dW3 kiekvienoje grupėje](ffn-dw13.md) ir perdavus pradines matricas be CPU transponavimo, vidutinė visos FFN eigos trukmė sumažėjo 11,15 %. Visi šeši gradientai sutapo bitų tikslumu su atskirų kvietimų rezultatais.

[Pašalinus CPU transponavimą iš dW2](ffn-dw2.md) ir pakartotinai naudojant FP16 aktyvaciją, FFN trukmė sumažėjo dar 5,97 % lyginant su tame pačiame bandyme matuotu sujungtu dW1 ir dW3 variantu. Visų šešių gradientų rezultatai tarp variantų sutapo bitų tikslumu.

[Perdavus dh1 ir dh3 per bendrą FP16 buferį](ffn-dh.md), FFN trukmė sumažėjo dar 4,35 % prieš tame pačiame bandyme matuotą `gate16`. ANE programos naudoja tą patį `IOSurface` be tarpinių šių gradientų CPU konvertavimų ir kopijavimo. Sutapo visi 4 608 šešių gradientų palyginimai bitų tikslumu.

2026-12-16 [tiesiogiai susiejus h1 ir h3 aktyvacijas tarp ANE programų](ffn-h.md), visa FFN eiga sutrumpėjo dar 7,28 % prieš kartu matuotą `shared16`. Visi šeši gradientai sutapo bitų tikslumu. [Pasiūlymų dėl ANE mokymo patikra](ane-review-2026-12-16.md) apima dinaminius svorius, GQA, `e5rt` ir tai, kas jau veikia vietiniame CLI.

2026-12-16 [pašalinus CPU atliekamą gate kopiją](ffn-gate.md), `dW2` su antra įvestimi iš bendros ANE išvesties pailgino FFN eigą 11,03 %. Kai ANE įrašė `gate` tiesiai į vienintelį `dW2` įvesties buferį, vidutinė FFN trukmė sumažėjo 0,26 %. Visi 6 912 šešių gradientų palyginimų sutapo bitų tikslumu.

2026-12-16 [kaupiant dW1, dW2 ir dW3 tiesiai iš ANE FP16 į galutines FP32 sumas](ffn-sum.md), FFN trukmė sumažėjo 10,60 %. Pirmąja grupe iškart užpildžius sumas sutaupyta iš viso 13,55 % prieš kartu matuotą `gpacked16`. Laikino 12 MiB buferio nebereikia. Visi 4 608 šešių gradientų palyginimai sutapo bitų tikslumu.

2026-12-16 [pašalinus tarpinį dx_ffn ir išankstinį dx_ffn, dh1 bei dh3 sumų nunulinimą](ffn-dx.md), kaupimo trukmė sumažėjo 35,79 %, visa FFN eiga sutrumpėjo dar 2,19 % (7,1828 → 7,0258 ms) prieš kartu matuotą `first16`. Visi 4 608 šešių gradientų palyginimai sutapo bitų tikslumu. [Atsakymų kokybės vertinimo planas](atsakymu-kokybe.md) skirtas būsimam modelių palyginimui.

2026-12-16 [vieną kartą per grupę įrašius dy į bendrą atgalinės eigos ir dW2 FP16 buferį](ffn-dy.md), įvesties paruošimas sutrumpėjo 77,89 %, o visa FFN eiga – 2,99 % (4,9000 → 4,7536 ms) prieš kartu matuotą `dxfirst16`. Visi 2 304 šių variantų šešių gradientų palyginimai sutapo bitų tikslumu. Du variantai su atskirais įrašais spartos nepagerino.

2026-12-16 [sujungus dy mastelio taikymą ir vertimą į FP16](ffn-dy-scale.md), kiekvienai grupei išvengta 768 KiB FP32 perrašymo. Per šešias serijas `dy` paruošimo santykinio sutaupymo mediana buvo 36,94 %, visos FFN eigos – 0,22 %. Visi 6 912 šešių gradientų palyginimų su `dyshared16` sutapo bitų tikslumu.

2026-12-16 [panaudojus per skaidymą rastą dy maksimumą](ffn-dy-peak.md), paieškų sumažėjo nuo dviejų iki vienos grupei. `dy` paruošimas su įrašymu vidutiniškai sutrumpėjo 11,71 %. Per keturias serijas visos FFN eigos vidurkis išaugo 3,61 %, o porinio sutaupymo mediana buvo 0,17 %. Trečioje serijoje trukmės labai svyravo. Visi 7 488 grupių maksimumų bei mastelių ir 4 608 šešių gradientų palyginimai sutapo bitų tikslumu.

2026-12-16 [tiesiogiai skaitant pradinę dy ir paskesnių grupių likutį](ffn-dy-read.md), `dy` paruošimas su įrašymu sutrumpėjo 19,55 %, visa FFN eiga – 0,75 % prieš kartu matuotą `dypeak16`. Keturių grupių FFN vidurkis padidėjo 0,66 %. Visų 7 488 grupių maksimumai ir masteliai bei visi 4 608 šešių gradientų palyginimai sutapo bitų tikslumu.

2026-12-16 [sujungus skaidymą, mastelį ir FP16 konvertavimą](ffn-dy-band.md) nebeliko tarpinės FP32 grupės matricos. Sintetinio `dy` paruošimo vidurkis sumažėjo 11,71 %, visos FFN eigos vidurkis sumažėjo 0,71 %. Visi šeši gradientai sutapo bitų tikslumu.

2026-12-16 [„Stories110M“ bandymas su tikru tekstu](ffn-stories.md) apėmė visą FFN bloką, porinį visų 12 sluoksnių FFN svorių mokymą ir kontrolinio teksto bei atsakymų patikrą. Po 12 žingsnių abiejų variantų svoriai ir prognozės sutapo. Naujasis variantas buvo greitesnis dviejose iš keturių serijų. Tikslo sumažinti kontrolinę NLL 0,01 nepasiekė abu.

## Kas išmatuota

Vienas kartojimas apima vieno sluoksnio trijų matricų atnaujinimą pagal [pilno mokymo šaką](../cli/main.m#L828-L844), kai `lora_rank == 0`. Naudoti „Stories 110M“ matmenys. Sekos ilgis 256, įvesties plotis 768, paslėpto sluoksnio plotis 2048.

| Skaičiavimas | Rezultato matmenys |
| --- | --- |
| dW2 += dffn × silu_outᵀ | 768 × 2048 |
| dW1 += dh1 × x2normᵀ | 2048 × 768 |
| dW3 += dh3 × x2normᵀ | 2048 × 768 |

[Programa](ffn_gradients.m) vieną kartą sugeneruoja penkias sintetines FP32 įvestis ir tris nenulinius pradinius gradientus (`xorshift32`, sėkla 42, reikšmės nuo −1 imtinai iki 1 neimtinai). Kiekvieną kartojimą visi variantai pradeda nuo tų pačių reikšmių, α = β = 1. Laikmatis apima visų trijų pradinių gradientų atkūrimą, penkių įvesčių paruošimą, daugybas, kaupimą ir laukimą, kol rezultatai pasiekiami CPU.

- **CPU** vykdo tris sinchroninius „Accelerate“ `cblas_sgemm` kvietimus su FP32 įvestimis ir rezultatais.
- **MPS** pateikia visas tris FP32 `MPSMatrixMultiplication` operacijas viename „Metal“ komandų buferyje. Įtrauktas komandų kodavimas, pateikimas ir `waitUntilCompleted`. Rezultatus CPU pasiekia tiesiogiai bendroje atmintyje.
- **ANE + CPU** naudoja [dvi dinamines MIL programas](ffn_ane.h) per [projekte esančią privačią ANE sąsają](../vendor/ANE/training/ane_runtime.h). Abi matricos yra vykdymo metu perduodamos įvestys. CPU konvertuoja tuos pačius FP32 duomenis į FP16, rašo į `IOSurface`, o po sinchroninio ANE vykdymo paima FP16 sandaugą ir prideda ją prie FP32 gradiento. Visas šis darbas įskaičiuotas. Sujungtame variante `dh1` ir `dh3` įrašomos viena po kitos į 4096 × 256 matricą ir kartu dauginamos iš `x2normᵀ`. Aritmetinių veiksmų skaičius išlieka tas pats.

Kiekvieną režimą paleidau penkis kartus. Kiekviename procese atlikta po 10 apšilimo ir 100 matuojamų kartojimų kiekvienam vykdymo būdui. Kiekvieną kartojimą keitėsi pirmasis vykdytojas. Kiekvienoje serijoje pirmiausia vyko CPU ir MPS palyginimas. Po jo kaitaliojau dviejų ANE režimų eilę. [Visų 15 paleidimų išvestis](m3-ultra-2026-12-15.txt) išsaugota vykdymo tvarka.

## Laikas

„Visa trukmė“ yra 500 matuotų kartojimų laikų suma. Medianos ir 95-ojo procentilio (p95) stulpeliuose pateikta penkių serijų atitinkamo rodiklio mediana. Pagreitėjimas apskaičiuotas dalijant to paties režimo bendrą CPU laiką iš lyginamo varianto laiko. Reikšmė, mažesnė už 1, reiškia sulėtėjimą.

| Režimas | Vykdymas | Visa trukmė, ms | Mediana, ms | p95, ms | Pagreitėjimas |
| --- | --- | ---: | ---: | ---: | ---: |
| Tik FP32 | CPU | 710,56 | 1,379 | 1,632 | 1,000× |
| Tik FP32 | MPS | 664,95 | 1,215 | 1,864 | 1,069× |
| 3 ANE iškvietimai | CPU | 736,74 | 1,457 | 1,708 | 1,000× |
| 3 ANE iškvietimai | MPS | 792,05 | 1,639 | 1,925 | 0,930× |
| 3 ANE iškvietimai | ANE + CPU | 1 878,35 | 3,937 | 4,037 | 0,392× |
| 2 ANE iškvietimai | CPU | 747,86 | 1,466 | 1,813 | 1,000× |
| 2 ANE iškvietimai | MPS | 786,00 | 1,640 | 1,970 | 0,951× |
| 2 ANE iškvietimai | ANE + CPU | 1 664,05 | 3,613 | 3,742 | 0,449× |

**Ką pakeitė W1 ir W3 sujungimas.** Bendra trukmė sutrumpėjo visose penkiose serijose. Iš sutaupytų 214,31 ms apie 212,17 ms tenka sinchroniniams ANE iškvietimams. Vien iš tų laikų negalima atskirti aparatinio skaičiavimo nuo sistemos darbo ir laukimo.

| ANE ir CPU etapai per 500 kartojimų | 3 iškvietimai, ms | 2 iškvietimai, ms |
| --- | ---: | ---: |
| Pradinių FP32 gradientų atkūrimas | 155,40 | 156,75 |
| Įvesčių konvertavimas ir rašymas | 70,94 | 70,17 |
| Sinchroniniai ANE iškvietimai | 1 439,31 | 1 227,14 |
| Rezultatų skaitymas ir FP32 kaupimas | 212,52 | 209,84 |

Likęs skirtumas iki bendros trukmės apima ciklo ir matavimo sąnaudas. Buferius ir programas paruošiau prieš apšilimą. Vienkartinis ANE paruošimas per penkis procesus iš viso truko 3 322,42 ms atskiram ir 3 257,23 ms sujungtam variantui. Įskaičiavus visų vykdytojų paruošimą, apšilimą, matavimus ir patikrą, penkių procesų trukmių suma buvo 1,854 s tik FP32 režimu, 7,414 s su trimis ir 7,114 s su dviem ANE iškvietimais.

**Ribos.** MPS laimėjo atskirą FP32 palyginimą. Serijose, kuriose paeiliui vykdyti ir ANE skaičiavimai, MPS užtruko ilgiau už CPU. Tai rodo jautrumą vykdymo sąlygoms. Lygiagretumas nematuotas. [Mokymo CLI](../cli/main.m#L835-L843) CPU užduotis pateikia asinchroniškai ir [laukia jų pabaigos](../cli/main.m#L936) vėliau. Be to, matavimo programa kiekvieną kartą atkuria pradines reikšmes ir pakartotinai naudoja buferius. Todėl rezultatas apibūdina izoliuotą užduotį. Viso mokymo žingsnio sparta, energija ir modelio kokybė lieka neišmatuotos.

## Tikslumas

Po kiekvienos serijos palyginti visi 4 718 592 galutinių gradientų elementai su CPU rezultatu. Dar po 17 kiekvienos matricos CPU reikšmių patikrinta tiesiogine FP64 suma. Didžiausias šios atrankinės patikros skirtumas siekė 3,55 × 10⁻⁶. Abiem ANE variantams išmatuoti vienodi suapvalinti paklaidų rodikliai.

| Matrica | MPS didž. absoliučioji | MPS santykinė L2 | ANE + CPU didž. absoliučioji | ANE + CPU santykinė L2 |
| --- | ---: | ---: | ---: | ---: |
| dW2 | 1,23978 × 10⁻⁵ | 1,99578 × 10⁻⁷ | 0,0118752 | 0,000331705 |
| dW1 | 1,52588 × 10⁻⁵ | 1,99410 × 10⁻⁷ | 0,0115891 | 0,000331893 |
| dW3 | 1,43051 × 10⁻⁵ | 1,99242 × 10⁻⁷ | 0,0110092 | 0,000330985 |

Santykinė L2 yra skirtumo normos ir CPU rezultato normos santykis. Didžiausia atskiro elemento santykinė paklaida `|Δ| / max(|CPU|, 10⁻⁷)` siekė 7,44 MPS ir 4 068,12 ANE atveju. Abi gautos ties ta pačia beveik nuline dW2 reikšme −1,483 × 10⁻⁷. Dėl to prasminga kartu vertinti absoliučiąją ir visos matricos paklaidą.

Pasirinkta diagnostinė FP32 riba yra `|Δ| ≤ 5×10⁻⁵ + 10⁻⁵ × |CPU|`. Ją viršijo 0 MPS ir 4 526 592 mišraus tikslumo ANE elementai. Programos `PASS` mišriam variantui reiškia, kad kiekvienos matricos santykinė L2 mažesnė už 0,001. Ši atskira riba skirta akivaizdžioms skaičiavimo klaidoms aptikti. Ji nepatvirtina tinkamumo ilgalaikiam mokymui.

## Kaip pakartoti

Iš projekto šakninio katalogo „Apple Silicon“ kompiuteryje su „Xcode“ įrankiais galima paleisti kiekvieną režimą atskirai.

```sh
make -C benchmarks run
make -C benchmarks run-ane
make -C benchmarks run-ane-stacked
```

Pirmam režimui pakanka „Accelerate“ ir „Metal Performance Shaders“. Kitiems dviem reikia prieigos prie privataus ANE vykdymo mechanizmo. Nepavykus paleisti ANE programa grąžina klaidą. Vykdomieji failai kuriami `benchmarks/build/`. Mokymo duomenų, modelio failų ir kontrolinių taškų programa neskaito.

## Kas pasikeitė nuo 2026 m. kovo iki gruodžio 15 d.

**Kovo atskaitos taškas.** [„Orion“ autoriaus kovo 6 d. darbe](https://arxiv.org/abs/2603.06728) pateikiamas 110 mln. parametrų transformatoriaus mokymas su „M4 Max“. Perkraunant pakeistus svorius vietoje pilno perkompiliavimo atnaujinimo trukmė sumažėjo nuo 4 200 iki 494 ms. Tai jau buvo žinoma prieš kovo 10 d. „NeuralForge“ versiją. [„maderix/ANE“ palyginime](https://github.com/maderix/ANE/blob/main/training/README.md#performance-comparison-20-steps) 20 žingsnių su dinaminiais svoriais užtruko apie 2,6 s, su statiniais apie 10,1 s. Pats skaičiavimo žingsnis dinaminiame variante buvo šiek tiek ilgesnis. Didžiausią skirtumą lėmė kompiliavimas. Šie skaičiai priklauso šaltinių autoriams.

**Birželis ir „Apple“ viešos sąsajos.** [WWDC26 „Metal“ pristatyme](https://developer.apple.com/videos/play/wwdc2026/330/) aprašytos „TensorOps“ matricos ir kvantuotų svorių galimybės naudoja GPU, įskaitant M5 bei A19 GPU neuroninius greitintuvus. „Apple“ taip pat [parodė mokymą „Metal“ programoje](https://developer.apple.com/videos/play/wwdc2026/359/) ir [MLX mokymą keliuose „Mac“](https://developer.apple.com/wwdc26/guides/machine-learning/). Atskiras lustų blokas ANE minimas [„Core AI“ modelių vykdyme](https://developer.apple.com/videos/play/wwdc2026/324/). [„Core ML“ leidžia vietoje atnaujinti palaikomus modelius](https://developer.apple.com/documentation/coreml). Viešuose „Apple“ šaltiniuose neradau garantuotos sąsajos, kuri leistų patiems priskirti visą transformatoriaus atgalinį sklidimą ir „Adam“ atnaujinimą tiesiogiai ANE. Todėl MPS čia yra kontrolinis GPU matavimas.

**Birželio–spalio ANE tyrimai.** [„Apple Neural Engine: Architecture, Programming, and Performance“, 15 skyriuje](https://arxiv.org/html/2606.22283v1#S15) aprašyta, kaip iš įprastų tenzorių operacijų sudaryti išvestinių ir optimizatoriaus grafus. Svoriai bei optimizatoriaus būsena gali pereiti iš vieno iškvietimo į kitą per bendrus buferius. [Spalį priimto „ANEForge“ straipsnio 5.6 skyriuje](https://comp-physics.group/papers/bryngelson-SPE-26.pdf#page=9) tai pademonstruota su konvoliuciniu tinklu. Autoriaus bandyme ANE vykdė tiesioginį ir atgalinį sklidimą bei „Adam“, CIFAR-10 tikslumas siekė 71,2 %, atitinkamo „PyTorch“ modelio – 72,9 %. Šis bandymas neleidžia prognozuoti „Stories 110M“ kokybės.

**Ką galima pritaikyti transformatoriui.** [Veikiančiame mažo transformatoriaus pavyzdyje](https://github.com/sbryngelson/ANEForge/blob/main/examples/train_transformer.py) šeši „Adam“ žingsniai sujungti viename skaičiavimų grafe, sekos ilgis 8, plotis 16. [„ANEForge“ mokymo apraše](https://aneforge.readthedocs.io/en/stable/training/) atskirai pateiktas 16 sluoksnių simbolių modelis. Vieno sluoksnio tiesioginio ir atgalinio sklidimo programos pakartotinai naudojamos visuose vienodos formos sluoksniuose. Šiame variante optimizatorius lieka pagrindiniame procesoriuje. „NeuralForge“ aktualiausias šis antrasis būdas, nes jis leidžia išlaikyti FP32 optimizatorių ir kartu sumažinti perkompiliavimų skaičių.

**Lapkričio duomenys.** [Lapkričio 14 d. tyrime](https://arxiv.org/abs/2611.19101) nustatyta, kad ANE aktyvacijų ir svorių perdavimo spartos skiriasi. Darbas pagrindžia, kodėl verta išbandyti operacijų sujungimą ir matuoti visą duomenų kelią. Mūsų bandyme 3 iškvietimus pakeitus 2 sutrumpėjo laikas, bet energijos nematavome. [„ANEForge“ 0.5.0 leidimo pastabose](https://github.com/sbryngelson/ANEForge/releases/tag/v0.5.0) aprašyti macOS 27.2 kompiliavimo pokyčiai. Todėl prie čia gautų rezultatų nurodyta konkreti macOS versija. Tiek tyrimo straipsnis, tiek programinės įrangos pavyzdžiai daugiausia remiasi to paties autoriaus darbu. Mūsų „M3 Ultra“ bandymas savarankiškai patikrina tik šias tris FFN sandaugas.

## Atliktas ANE svorių keitimo bandymas

[CLI įtraukia svorius į MIL programas](../cli/main.m#L86-L112) ir [perkompiliuoja sluoksnius kaupimo cikle](../cli/main.m#L660-L675). Vietiniame [dinaminio mokymo pavyzdyje](../vendor/ANE/training/training_dynamic/train.m#L328-L336) programos kompiliuojamos vieną kartą, o [FFN svorių gradientams](../vendor/ANE/training/training_dynamic/train.m#L587-L603) vis dar naudojamas CPU. Šio pavyzdžio nereikia painioti su aktyviu CLI.

[Statinio ir dinaminio FFN palyginimas](ffn-weights.md) patvirtino, kad galima keisti W1, W2 ir W3 be papildomo kompiliavimo. Pradiniai variantai viršijo pasirinktą paklaidos ribą. Bandymo metu abiem atvejais sigmoidę išreiškus per `tanh`, dinaminės programos bendra trukmė su dviem svorių rinkiniais buvo 2,15 karto trumpesnė. Naudojant vieną programą 12 rinkinių, skirtumas siekė 8,76 karto. Tai vieno FFN sluoksnio tiesioginės eigos matavimas.
