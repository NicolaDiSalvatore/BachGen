# The chorale dataset

What is in `data/external/chorales.json`, what was left out, and why. The numbers describe the build of 27 December 2026.

The dataset itself isn't in Git, because its sources have stricter licences than BachGen's MIT licence. To rebuild it:

```bash
python -m scripts.download_chorales
python -m scripts.build_dataset
```

## Why a new dataset

The original data, `data/raw/Jsb16thSeparated.json`, holds only the pitch of each voice at every 16th note. A repeated note looks like a held one, and bar lines and phrase endings are missing. The new tokens need all three.

## Sources

| Source | Files | Used | Licence |
|---|---|---|---|
| [Craig Sapp's 370 chorales](https://github.com/craigsapp/bach-370-chorales) | 370 | 350 | CC BY-NC-SA 4.0: credit the editor, no commercial use, share alike |
| [music21](https://github.com/cuthbertLab/music21) 10.5.3, Bach scores | 408 | 39 | Not stated per file. music21 says some of its music can't be used commercially |

- **Sapp comes first** because every file has four clean voices, and marks bars, repeated notes and fermatas the same way.
- **music21 only fills gaps**, mainly cantata chorales that Sapp's collection doesn't have.
- **DCMLab's chorales weren't used.** They are CC0 and good quality, but it's the same collection as Sapp's with a few missing. They would be the choice for a commercial version.

## Contents

| Split | Chorales | From Sapp | From music21 | 16th-note steps |
|---|---|---|---|---|
| Train | 235 | 208 | 27 | 50,224 |
| Validation | 76 | 71 | 5 | 16,116 |
| Test | 78 | 71 | 7 | 16,964 |
| **Total** | **389** | **350** | **39** | **83,304** |

Each chorale has, for every 16th note:

- `pitches`: MIDI pitch of soprano, alto, tenor and bass, or -1 for a rest
- `starts`: whether each voice starts a note there, which separates repeated notes from held ones
- `bar_place` and `bar_length`: the place in the bar and the bar's length. Upbeats, and bars cut in two by a repeat sign, are counted correctly
- `fermata`: whether a note with a fermata sounds, which marks phrase endings. It's `null` if the edition marks none (only BWV 1/6)

Repeats are written once, not played twice. Chorales keep their original key: training transposes them.

## How the split was made

A model that trained on a version of a test chorale could score well by remembering it. So:

- Two chorales are **related** if they share at least 20% of their passages, in any key. Passages are compared twice: four beats with their rhythm, and 12 changes of chord without it, because editions sometimes write the same music in other note values. BWV 140/7 was only caught that way.
- Related chorales are always in the same split.
- Anything related to a validation or test piece of the original data stays out of training, because `src.evaluate` still uses those pieces.

No training chorale shares more than 17% of its passages with a validation or test chorale, in the original data or here. The 20% limit is a judgement: a lower one starts linking pieces that only share common phrases.

The original data has a leak of its own: `valid` piece 74 is identical to `train` piece 224, and `valid` 58 is very similar to `train` 142 (counting from 0).

## Left out: 389 of 778 files

### Duplicates: 367 files

Copies would make the model favour some chorales over others.

- **15 files from Sapp** share at least 90% of their passages with another one of his. The collection prints some chorales twice, often in another key. Different versions of a chorale are kept.
- **352 files from music21** share at least 20% with a chorale that is already in, nearly always Sapp's. The limit is lower because music21 is only there to fill gaps.

Both are listed in full at the end.

### Pieces that are missing: 6, in 11 files

| Piece | Files | Reason |
|---|---|---|
| BWV 41/6 and 171/6, *Jesu, nun sei gepreiset* | chor011, bwv41.6, bwv171.6 | Irregular bars, or too long |
| BWV 276, *Christ ist erstanden* | chor197, bwv276 | Irregular bars |
| BWV 304, *Eins ist not, ach Herr, dies eine* | chor280, bwv304 | Irregular bars |
| BWV 119/9 | bwv119.9 | Irregular bars |
| BWV 328, *Herr Gott, dich loben wir* | chor205, bwv328 | Too long: 772 steps |
| BWV 79/3 | bwv79.3 | Too long: 992 steps |

- **Irregular bars** don't have the length that the time signature says. The place in the bar would be wrong, and the model would learn something false.
- **Too long** means over 640 steps, the most the current model accepts.

### Failed a check, but another version is in: 6 files

chor130 and bwv324 (BWV 324), bwv261, bwv374, bwv4.8 and bwv48.3, all for irregular bars.

### Not readable as four voices: 5 files

- bwv227.3 and bwv27.6 have five voices.
- bwv846 is a keyboard prelude, not a chorale.
- bwv248.64-6 has a gap in its voices. Another version of it, bwv248.64-s, is in.
- bwv362 has a tie that doesn't continue. Sapp's edition of it, chor252, is in.

## Accepted despite small problems

- **Very short notes:** up to 4 notes shorter than a 16th are rounded to the grid. This keeps BWV 36/4 (chor086, chor195), BWV 432 (chor247), BWV 185/6 and BWV 248/64.
- **No fermatas:** BWV 1/6 is complete apart from its phrase endings.

## Known limits

- chor252 (BWV 362, validation) changes metre partway. Training skips it, because the model is told the metre only once, so 388 chorales are used.
- It has about 9% less training music than the original data: 50,224 steps against about 55,000.
- 351 of the 382 original pieces have a close match here, with at least half of their passages in common. The other 31 have none in the same rhythm: their edition differs, or they are missing.

## Full lists

### Chorales from music21

- **Training:** bwv1.6, bwv116.6, bwv120.6, bwv124.6, bwv125.6, bwv128.5, bwv135.6, bwv139.6, bwv146.8, bwv157.5, bwv162.6-lpz, bwv165.6, bwv175.7, bwv178.7, bwv195.6, bwv229.2, bwv244.29-a, bwv248.28, bwv248.64-s, bwv31.9, bwv52.6, bwv66.6, bwv70.7, bwv72.6, bwv92.9, bwv95.7, bwv97.9
- **Validation:** bwv111.6, bwv130.6, bwv149.7, bwv188.6, bwv79.6
- **Test:** bwv120.8-a, bwv185.6, bwv245.5, bwv248.17, bwv7.7, bwv93.7, bwv99.6

### Duplicates in Sapp's collection

| Left out | Chorale | Same as |
|---|---|---|
| chor088 | BWV 28/6, *Helft mir Gotts Güte preisen* | chor023 |
| chor126 | BWV 18/5, *Durch Adams Fall ist ganz verderbt* | chor100 |
| chor178 | BWV 122, *Das neugeborne Kindelein* | chor053 |
| chor257 | BWV 194/12, *Nun laßt uns Gott, dem Herren* | chor093 |
| chor282 | BWV 25/6, *Freu dich sehr, o meine Seele* | chor254 |
| chor302 | BWV 343, *Hilf, Gott, laß mir's gelingen* | chor199 |
| chor305 | BWV 36.4, *Wie schön leuchtet der Morgenstern* | chor195 |
| chor306 | BWV 402, *O Mensch, bewein dein' Sünde groß* | chor201 |
| chor307 | BWV 283, *Christus, der uns selig macht* | chor198 |
| chor308 | BWV 3/6, *Ach Gott, wie manches Herzeleid* | chor156 |
| chor309 | BWV 267, *Ein Lämmelein geht und trägt die Schuld* | chor005 |
| chor318 | BWV 339, *Herr wie du willst, so schick's mit mir* | chor144 |
| chor319 | BWV 325, *Sanctus, sanctus Dominus Deus Sabaoth* | chor235 |
| chor328 | BWV 373, *Liebester Jesu, wir sind hier* | chor131 |
| chor349 | BWV 103/6, *Ich hab in Gottes Herz und Sinn* | chor120 |

### Duplicates from music21

Each file, with the chorale that is already in:

bwv10.7 (chor320), bwv101.7 (chor292), bwv102.7 (chor110), bwv103.6 (chor120), bwv104.6 (chor125), bwv108.6 (chor045), bwv11.6 (chor343), bwv110.7 (chor055), bwv112.5-sc (chor313), bwv112.5 (chor313), bwv113.8 (chor294), bwv114.7 (chor301), bwv115.6 (chor038), bwv117.4 (chor248), bwv12.7 (chor293), bwv121.6 (chor056), bwv122.6 (chor053), bwv123.6 (chor194), bwv126.6 (chor215), bwv127.5 (chor284), bwv13.6 (chor103), bwv133.6 (chor060), bwv136.6 (chor331), bwv137.5 (music21/bwv120.8-a), bwv14.5 (chor182), bwv140.7 (chor179), bwv144.3 (chor065), bwv144.6 (chor265), bwv145-a (chor338), bwv145.5 (chor017), bwv148.6 (chor025), bwv151.5 (chor054), bwv153.1 (chor003), bwv153.5 (chor021), bwv153.9 (chor217), bwv154.3 (chor233), bwv154.8 (chor152), bwv155.5 (chor335), bwv156.6 (chor317), bwv158.4 (chor261), bwv159.5 (chor061), bwv16.6 (chor099), bwv161.6 (chor270), bwv164.6 (chor101), bwv166.6 (chor204), bwv168.6 (chor092), bwv169.7 (chor097), bwv17.7 (chor007), bwv172.6 (chor323), bwv174.5 (chor058), bwv176.6 (chor066), bwv177.4 (chor248), bwv177.5 (chor071), bwv179.6 (chor339), bwv18.5-lz (chor100), bwv18.5-w (chor100), bwv180.7 (chor022), bwv183.5 (chor123), bwv184.5 (chor014), bwv187.7 (chor109), bwv19.7 (chor298), bwv190.7-inst (chor327), bwv190.7 (chor327), bwv194.12 (chor093), bwv194.6 (chor064), bwv197.10 (chor062), bwv197.5 (chor084), bwv197.7-a (chor312), bwv2.6 (chor262), bwv20.11 (chor026), bwv20.7 (chor026), bwv226.2 (chor069), bwv227.1 (chor263), bwv227.11 (chor263), bwv227.7 (chor283), bwv24.6 (chor337), bwv244.10 (chor117), bwv244.15 (chor080), bwv244.17 (chor080), bwv244.25 (chor115), bwv244.3 (chor078), bwv244.32 (chor118), bwv244.37 (chor050), bwv244.40 (chor121), bwv244.44 (chor080), bwv244.46 (chor105), bwv244.54 (chor074), bwv244.62 (chor089), bwv245.11 (chor063), bwv245.14 (chor083), bwv245.15 (chor081), bwv245.17 (chor111), bwv245.22 (chor310), bwv245.26 (chor108), bwv245.28 (chor106), bwv245.3 (chor059), bwv245.37 (chor081), bwv245.40 (chor107), bwv248.12-2 (chor009), bwv248.23-2 (chor344), bwv248.23-s (chor344), bwv248.33-3 (chor139), bwv248.35-3 (chor360), bwv248.35-3c (chor360), bwv248.42-4 (chor368), bwv248.42-s (chor368), bwv248.46-5 (chor077), bwv248.5 (chor345), bwv248.53-5 (chor035), bwv248.59-6 (chor362), bwv248.9-1 (chor046), bwv248.9-s (chor046), bwv25.6 (chor254), bwv250 (chor347), bwv251 (chor329), bwv252 (chor330), bwv253 (chor148), bwv254 (chor186), bwv255 (chor040), bwv256 (chor031), bwv257 (chor285), bwv258 (chor336), bwv259 (chor039), bwv26.6 (chor048), bwv260 (chor249), bwv262 (chor153), bwv263 (chor128), bwv264 (chor159), bwv265 (chor180), bwv266 (chor208), bwv267 (chor005), bwv268 (chor124), bwv269 (chor001), bwv270 (chor286), bwv271 (chor080), bwv272 (chor340), bwv273 (chor230), bwv274 (chor245), bwv275 (chor210), bwv277 (chor015), bwv278 (chor371), bwv279 (chor261), bwv28.6 (chor023), bwv280 (chor066), bwv281 (chor006), bwv282 (chor316), bwv283 (chor198), bwv284 (chor200), bwv285 (chor196), bwv286 (chor228), bwv287 (chor311), bwv288 (chor162), bwv289 (chor314), bwv29.8 (chor116), bwv290 (chor224), bwv291 (chor075), bwv292 (chor239), bwv293 (chor154), bwv294 (chor158), bwv295 (chor207), bwv296 (chor231), bwv297 (chor232), bwv298 (chor127), bwv299 (chor209), bwv3.6 (chor156), bwv30.6 (chor076), bwv300 (chor167), bwv301 (chor134), bwv302 (chor020), bwv303 (chor250), bwv305 (chor034), bwv306 (chor176), bwv307 (chor260), bwv308 (chor027), bwv309 (chor166), bwv310 (chor238), bwv311 (chor016), bwv312 (chor352), bwv313 (chor163), bwv314 (chor288), bwv315 (chor271), bwv316 (chor225), bwv317 (chor135), bwv318 (chor018), bwv319 (chor181), bwv32.6 (chor029), bwv320 (chor234), bwv321 (chor192), bwv322 (chor070), bwv323 (chor320), bwv325 (chor235), bwv326 (chor164), bwv327 (chor334), bwv329 (chor212), bwv33.6 (chor013), bwv330 (chor033), bwv331 (chor287), bwv332 (chor136), bwv333 (chor226), bwv334 (chor073), bwv335 (chor236), bwv336 (chor189), bwv337 (chor190), bwv338 (chor221), bwv339 (chor144), bwv340 (chor277), bwv341 (chor168), bwv342 (chor079), bwv343 (chor199), bwv344 (chor155), bwv345 (chor251), bwv346 (chor223), bwv347 (chor002), bwv348 (chor272), bwv349 (chor188), bwv350 (chor229), bwv351 (chor019), bwv352 (chor037), bwv353 (chor269), bwv354 (chor369), bwv355 (chor169), bwv356 (chor243), bwv357 (chor244), bwv358 (chor356), bwv359 (chor233), bwv36.4-2 (chor086), bwv36.8-2 (chor028), bwv360 (chor350), bwv361 (chor264), bwv363 (chor030), bwv364 (chor174), bwv365 (chor175), bwv366 (chor161), bwv367 (chor140), bwv368 (chor143), bwv369 (chor129), bwv37.6 (chor341), bwv370 (chor187), bwv371 (chor132), bwv372 (chor218), bwv373 (chor131), bwv375 (chor276), bwv376 (chor342), bwv377 (chor044), bwv378 (chor258), bwv379 (chor151), bwv38.6 (chor010), bwv380 (chor299), bwv381 (chor346), bwv382 (chor049), bwv383 (chor214), bwv384 (chor149), bwv385 (chor036), bwv386 (chor032), bwv387 (chor185), bwv388 (chor183), bwv389 (chor268), bwv39.7 (chor067), bwv390 (chor296), bwv391 (chor222), bwv392 (chor289), bwv393 (chor275), bwv394 (chor366), bwv395 (chor363), bwv396 (chor240), bwv397 (chor274), bwv398 (chor312), bwv399 (chor315), bwv40.3 (chor321), bwv40.6 (chor142), bwv40.8 (chor008), bwv400 (chor173), bwv401 (chor165), bwv402 (chor201), bwv403 (chor203), bwv404 (chor057), bwv405 (chor213), bwv406 (chor219), bwv407 (chor202), bwv408 (chor171), bwv409 (chor141), bwv410 (chor172), bwv411 (chor246), bwv412 (chor206), bwv413 (chor220), bwv414 (chor148), bwv415 (chor024), bwv416 (chor047), bwv417 (chor364), bwv418 (chor332), bwv419 (chor099), bwv42.7 (chor091), bwv420 (chor145), bwv421 (chor300), bwv422 (chor357), bwv423 (chor237), bwv424 (chor193), bwv425 (chor241), bwv426 (chor211), bwv427 (chor147), bwv428 (chor322), bwv429 (chor052), bwv43.11 (chor102), bwv430 (chor351), bwv431 (chor068), bwv432 (chor247), bwv433 (chor137), bwv434 (chor146), bwv435 (chor242), bwv436 (chor086), bwv437 (chor133), bwv438 (chor157), bwv44.7 (chor355), bwv45.7 (chor085), bwv46.6 (chor082), bwv47.5 (chor094), bwv48.7 (chor266), bwv5.7 (chor281), bwv55.5 (chor095), bwv56.5 (chor087), bwv57.8 (chor090), bwv59.3 (music21/bwv175.7), bwv6.6 (chor072), bwv60.5 (chor216), bwv62.6 (chor245), bwv64.2 (chor160), bwv64.4 (chor255), bwv64.8 (chor138), bwv65.2 (chor012), bwv65.7 (chor041), bwv67.7 (chor042), bwv69.6-a (chor293), bwv70.11 (chor348), bwv73.5 (chor191), bwv74.8 (chor370), bwv77.6 (chor253), bwv78.7 (chor297), bwv8.6 (chor043), bwv80.8 (chor273), bwv81.7 (chor324), bwv83.5 (chor325), bwv84.5 (chor112), bwv85.6 (chor122), bwv86.6 (chor004), bwv87.7 (chor096), bwv88.7 (chor104), bwv89.6 (chor281), bwv9.7 (chor290), bwv90.5 (chor267), bwv91.6 (chor051), bwv94.8 (chor291), bwv96.6 (chor303)
