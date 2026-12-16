# Dinaminė FFN atgalinė eiga per „Apple Neural Engine“

2026-12-15 · „Apple M3 Ultra“ · macOS 26.2 · Apple Clang 17.0.0 · „NeuralForge“ `859c77f`

**Viena ANE programa apskaičiavo `dx_ffn`, `dh1` ir `dh3` vienu iškvietimu.** Visiems 12 svorių rinkinių pakako vieno kompiliavimo. Kai sintetinio įvesties gradiento amplitudė kito nuo 1 iki 10⁻⁶, automatiškai parenkant mastelį blogiausia vieno žingsnio santykinė L2 paklaida buvo 0,117 %. Be šio veiksmo dalies mažų gradientų paklaida siekė 100 %.

## Kas tikrinta

[Atskiroje programoje](ffn_backward.m) naudojami tokie patys „Stories 110M“ matmenys kaip [CLI](../cli/main.m#L819-L844). Sekos ilgis 256, įvesties plotis 768, paslėpto sluoksnio plotis 2048. [Duomenų generatorius](ffn_bench.h) sutampa su [tiesioginės eigos bandymu](ffn-weights.md). Kiekviena iš 6 sėklų (42–47) duoda du skirtingus svorių rinkinius A ir B bei po 10 vienodų įvesčių abiem rinkiniams. Naudotas tas pats sintetinis aukštesnio sluoksnio gradientas `dy` kiekvienam A ir B palyginimui.

FP32 etaloną skaičiavo CPU su „Accelerate“. Kai `s = σ(h1)`, buvo tikrinami šie dydžiai.

```text
dg     = W2ᵀ × dy
dh1    = dg ⊙ h3 ⊙ s ⊙ (1 + h1 ⊙ (1 − s))
dh3    = dg ⊙ h1 ⊙ s
dx_ffn = W1ᵀ × dh1 + W3ᵀ × dh3
```

`dx_ffn` yra gradientas normalizuotos įvesties atžvilgiu, prieš RMSNorm atgalinę eigą ir liekamosios jungties pridėjimą. Pirmai kiekvieno rinkinio įvesčiai papildomai patikrintos 8 kiekvieno gradiento koordinatės FP64 centriniais skirtumais (žingsnis 10⁻⁴). Didžiausias absoliutus nuokrypis nuo FP32 buvo 1,78 × 10⁻⁶, suapvalinus į didesnę pusę.

Kiekvienam tenzoriui ir kiekvienai įvesčiai skaičiuojama `‖ANE − FP32‖₂ / ‖FP32‖₂`. Tikrinami visi elementai, baigtinės reikšmės, pirmoji įvestis po svorių pakeitimo ir pokyčio `B − A` atitiktis FP32 pokyčiui. Iš anksto pasirinkta **0,5 %** riba. Žurnaluose paklaidos pateiktos vieneto dalimis.

## Atskira atgalinė eiga

Visi trys variantai gavo tas pačias FP32 aktyvacijas `h1`, `h3` ir `dy`. ANE įvestys ir rezultatai buvo FP16. Statinis variantas naudoja [CLI generatorių](../vendor/ANE/training/stories_mil.h#L110) su įrašytais svoriais. [Sujungtame variante](ffn_backward_mil.h) svoriai įrašomi į įvesties buferį vieną kartą kiekvienam rinkiniui. Abiejuose grafuose sigmoidė išreikšta per `0.5 + 0.5 × tanh(0.5 × h1)`. Išskaidytas variantas turi dvi ANE programas, tarp jų SiLU išvestinę skaičiuoja CPU FP32.

| Didžiausia santykinė L2 paklaida | Statinis | Išskaidytas | Sujungtas | Sujungtas, pirma B įvestis | Sujungtas, pokytis B − A |
| --- | ---: | ---: | ---: | ---: | ---: |
| `dx_ffn` | 0,1143 % | 0,0932 % | 0,1143 % | 0,1137 % | 0,1141 % |
| `dh1` | 0,0795 % | 0,0502 % | 0,0795 % | 0,0793 % | 0,0793 % |
| `dh3` | 0,0943 % | 0,0503 % | 0,0943 % | 0,0943 % | 0,0941 % |

**Svorių išdėstymo kontrolė.** [Dinaminis pavyzdys](../vendor/ANE/training/training_dynamic/train.m#L365-L366) perduoda jau transponuotus svorius. [Įrašymo funkcijos](../vendor/ANE/training/training_dynamic/io.h#L249-L286) ir [MIL daugybos](../vendor/ANE/training/training_dynamic/mil_dynamic.h#L394-L460) tikisi W2 matmenų 768 × 2048 ir W1 bei W3 matmenų 2048 × 768. Atkartojus pavyzdžio perdavimą su sėkla 42, didžiausia išskaidyto varianto paklaida siekė 142,54 %. Su tomis pačiomis matricomis pradiniu išdėstymu ji krito iki 0,0931 % ar mažiau. Šis radinys taikomas `vendor/ANE/training/training_dynamic` pavyzdžiui. Statinis CLI turi savo svorių formatą. Pakeitimas išbandytas tik matavimo programoje.

## Trukmė

[Žurnale](ffn-backward-2026-12-15.txt) pirmas paleidimas yra išdėstymo kontrolė. Po jo eina po tris paleidimus kiekvienu režimu. Lentelėje pateiktos šių trijų paleidimų sumos, po 360 atgalinių eigų kiekvienam variantui. Variantų vykdymo eilė keičiama kiekvienai porai. Santykis skaičiuojamas iš to paties režimo visų trukmių sumų.

| Dinaminės programos naudojimas | Variantas | Kompiliavimai | Įkeltos programos vykdymas | Visa trukmė | Santykis su statiniu |
| --- | --- | ---: | ---: | ---: | ---: |
| 2 rinkiniams | Statinis | 36 | 545,93 ms | 16 741,81 ms | 1,00× |
| 2 rinkiniams | Išskaidytas | 36 | 698,56 ms | 12 291,08 ms | 1,36× |
| 2 rinkiniams | Sujungtas | 18 | 532,14 ms | 7 867,32 ms | 2,13× |
| 12 rinkinių | Statinis | 36 | 676,81 ms | 17 028,62 ms | 1,00× |
| 12 rinkinių | Išskaidytas | 6 | 895,97 ms | 2 237,62 ms | 7,61× |
| 12 rinkinių | Sujungtas | 3 | 618,24 ms | 1 579,27 ms | 10,78× |

**Didžiąją dalį laiko sutaupė retesnis kompiliavimas.** Sujungto varianto santykiai atskiruose 12 rinkinių paleidimuose buvo 6,51×, 7,82× ir 15,00×. Jau įkeltų programų vieno vykdymo vidurkių mediana siekė 1,174 ms statiniam ir 1,346 ms sujungtam variantui. Vien vykdymo pagreitėjimas nepatvirtintas. Dviejų rinkinių režimo bendros trukmės santykiai buvo 2,28×, 1,95× ir 2,16×.

`total_ms` apima MIL ir svorių paruošimą, kompiliavimą, įkėlimą, duomenų įrašymą, vykdymą, rezultatų nuskaitymą ir išteklių atlaisvinimą. `run_ms` apima konvertavimą, įvesčių ir išvesčių kopijavimą, CPU darbą bei sinchroninius ANE kvietimus. `eval_ms` yra jo dalis. Bendrų duomenų generavimas, FP32 etalonas ir tikrinimas įeina tik į `program_ms`. Skaičiuojami sėkmingi kompiliavimo ir įkėlimo kvietimai per [projekto privačią ANE sąsają](../vendor/ANE/training/training_dynamic/io.h#L100-L145). Sistemos talpykla nekontroliuota.

## Tikslumas nuo tiesioginės eigos iki svorių gradientų

[Papildomame bandyme](ffn_chain.h) aktyvacijos gautos iš dinaminės ANE tiesioginės eigos. ANE atliko ir sujungtą atgalinę eigą, ir atskiras `dW1 = dh1 × normᵀ`, `dW2 = dy × gateᵀ`, `dW3 = dh3 × normᵀ` sandaugas. Iš viso per paleidimą kompiliuotos 4 programos. CPU atliko RMSNorm, duomenų paruošimą ir dešimties gradientų kaupimą FP32 kiekvienam svorių rinkiniui atskirai. Etalonas naudojo savas FP32 aktyvacijas. Šio bandymo laikas neįeina į trukmės lentelę.

[CLI dalija nuostolio gradientą iš sekos ilgio](../cli/main.m#L788-L809). Tikro FFN `dy` amplitudė priklauso ir nuo kitų operacijų. Dėl to [11 paleidimų](ffn-chain-2026-12-15.txt) tikrina jautrumą sintetinių duomenų dydžiui. `varied` režimu 10 įvesčių amplitudės mažėja logaritmiškai nuo 1 iki 10⁻⁶.

| Pradinė `dy` amplitudė | Daugiklis prieš ANE | Blogiausia `dx_ffn` L2 | Blogiausia vieno `dW` L2 | Blogiausia sukaupto `dW` L2 |
| --- | ---: | ---: | ---: | ---: |
| 1 | 1 | 0,1191 % | 0,1036 % | 0,1027 % |
| 1/256 | 1 | 30,3351 % | 17,2014 % | 17,0155 % |
| 1/256 | 64 | 0,3494 % | 0,1760 % | 0,1750 % |
| 1/256 | 256 | 0,1191 % | 0,1036 % | 0,1027 % |
| 1/65 536 | 1 | 100 % | 100 % | 100 % |
| 1/65 536 | 256 | 30,3351 % | 17,2014 % | 17,0155 % |
| 1/65 536 | 65 536 | 0,1191 % | 0,1036 % | 0,1027 % |
| Kintama | 1 | 100 % | 100 % | 0,1536 % |
| Kintama | Automatinis | 0,1165 % | 0,1027 % | 0,0989 % |

Kiekvienai įvesčiai CPU iš `max(abs(dy))` parenka dvejeto laipsnį, kad padidinto gradiento didžiausia absoliučioji reikšmė patektų į intervalą [1, 2). Po paskutinio ANE skaičiavimo visi šeši gradientai FP32 tikslumu dalijami iš to paties daugiklio prieš palyginimą ir kaupimą. FP32 etalonas mastelio nekeičia. Automatinio režimo blogiausios vienos įvesties paklaidos buvo 0,1165 % (`dx_ffn`), 0,0863 % (`dh1`), 0,0985 % (`dh3`), 0,0911 % (`dW1`), 0,0978 % (`dW2`) ir 0,1027 % (`dW3`).

**Vien sumos patikros nepakanka.** Kintamo dydžio bandyme be mastelio keitimo didelių gradientų įtaka sumoje paslėpė iki 100 % siekiančią atskiro žingsnio paklaidą. Automatinis mastelis patikrintas su sintetinėmis nenulinėmis įvestimis. Realaus mokymo, išskirčių, persipildymo rizikos kituose sluoksniuose ir optimizatoriaus žingsnio šis bandymas nevertina.

## Pakartojimas

Komandos iš projekto šaknies „Mac“ kompiuteryje su ANE prieiga.

```sh
make -C benchmarks run-ane-backward
make -C benchmarks run-ane-backward-reuse
make -C benchmarks run-ane-chain
make -C benchmarks run-ane-chain-auto
./benchmarks/build/ffn_backward --chain 256 64
```

`--chain` pirmas argumentas yra `dy` daliklis arba `varied`, antras – daugiklis prieš ANE arba `auto`. Abu pagal nutylėjimą lygūs 1. Neigiamoms kontrolėms `--control`, `--chain 256` ir `--chain varied` šiame kompiuteryje gautas `FAIL` ir grįžimo kodas 1. [Galutinė pakartotinė patikra](ffn-check-2026-12-15.txt) patvirtino atgalinės ir ankstesnės tiesioginės eigos tikslumą bei kompiliavimų skaičių. Jos trukmė į lentelę neįtraukta. Mokymas nepaleistas, `cli/` ir `vendor/` nepakeisti.
