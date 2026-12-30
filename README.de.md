<p align="right"><a href="README.md">English</a> · <a href="README.pt-BR.md">Português (Brasil)</a> · <b>Deutsch</b></p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/logo/lockup-dark.svg">
    <img src="docs/logo/lockup.svg" alt="cudaintosh" width="460">
  </picture>
</p>

**CUDA hat es nie auf den Macintosh geschafft. Also haben wir ein paar Kernels selbst geschrieben.**

cudaintosh macht das Training von PyTorch-Modellen auf Macs mit Apple Silicon schneller, mit handgeschriebenen
Metal-Kernels und einer einzigen Codezeile. Kein C++-Build, kein Xcode, kein Abschied von PyTorch.

[![tests](https://github.com/matheussantosr/cudaintosh/actions/workflows/tests.yml/badge.svg)](https://github.com/matheussantosr/cudaintosh/actions/workflows/tests.yml)
![macOS on Apple Silicon](https://img.shields.io/badge/macOS-Apple%20Silicon-black?logo=apple)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/bench-dark.svg">
  <img alt="Millisekunden pro Trainingsschritt für jedes Backend auf einem MacBook Air M2. cudaintosh ist am schnellsten." src="docs/images/bench-light.svg">
</picture>

```python
import cudaintosh

model = cudaintosh.optimize(model.to("mps"))  # das war's; trainiere wie gewohnt
```

> **Stand: früh, und ehrlich.** Heute macht ein Kernel einen echten Trainingsschritt schneller: 1,10x bei einem GPT mit
> 10,8 Mio. Parametern auf einem MacBook Air M2 (Messung und Einschränkungen [unten](#ergebnisse)). Ein Anfang, keine
> Revolution. Das Ziel: so lange fusionierte Kernels hinzufügen, bis sich Training auf dem Mac nicht mehr wie ein
> Kompromiss anfühlt, und jede Behauptung messen.

## Installation

Du brauchst einen Mac mit Apple Silicon (M1 oder neuer), Python 3.10+ und PyTorch 2.6+ (entwickelt unter macOS 26 mit
PyTorch 2.16).

```sh
pip install git+https://github.com/matheussantosr/cudaintosh
```

Aus dem Quellcode, mit MLX für die Vergleichs-Benchmarks und pytest für die Tests:

```sh
git clone https://github.com/matheussantosr/cudaintosh && cd cudaintosh
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[mlx,dev]"
```

## Schnellstart

```python
import torch
import cudaintosh

model = MyGPT().to("mps")
model = cudaintosh.optimize(model)          # dasselbe Objekt, direkt verändert

opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
for x, y in batches:
    loss = model(x, y)                     # beim ersten Aufruf schaut cudaintosh sich das Modell an und meldet, was es ersetzt hat
    opt.zero_grad()
    loss.backward()
    opt.step()
```

Beim ersten Forward-Pass gibt es etwa Folgendes aus:

```
cudaintosh: active
  replaced 6 x scale + causal mask + softmax -> fused Metal kernel
  replaced 6 x GELU -> Metal GELU
```

Findet es nichts, was es beschleunigen kann, entfernt es sich wieder, lässt dein Modell genau so, wie es war, und
warnt dich. `cudaintosh.report(model)` zeigt jederzeit, was gefunden wurde, auch was ausgelassen wurde und warum.

### Was `optimize` findet

| Muster in deinem Modell | ersetzt durch | hier gemessener Effekt |
|---|---|---|
| `att = (q @ k.transpose(-2, -1)) * scale`<br>`att = att.masked_fill(mask, float("-inf"))`<br>`att = F.softmax(att, dim=-1)`<br>(nanoGPT, "Let's build GPT" und die meisten kleinen GPTs) | ein einziger Metal-Kernel für Skalierung + kausale Maske + Softmax, vorwärts und rückwärts | 3,2x bis 4,1x für die Operation, 1,10x für den Trainingsschritt |
| `F.scaled_dot_product_attention(q, k, v, is_causal=True)`, ohne Maske und ohne Dropout | derselbe fusionierte Kernel zwischen zwei Matrixmultiplikationen | etwa 1,4x schneller als PyTorchs SDPA auf mps, vorwärts + rückwärts, bei jeder Kontextlänge von 128 bis 2048, braucht aber mehr Speicher als SDPA (siehe [Ergebnisse](#ergebnisse)) |
| `nn.GELU()` und `F.gelu(x)` (exakte Form) | Metal-GELU | gleich schnell wie PyTorch (das schon an der Speicherbandbreite liegt) |

Alles andere läuft als ganz normales PyTorch. Insbesondere fasst cudaintosh (noch) **nicht** an: Attention-Masken, die
aus den Eingaben kommen (Padding-Masken), `masked_fill` mit `torch.finfo(dtype).min` statt `-inf`, SDPA mit
`attn_mask` oder Dropout, LayerNorm, Matrixmultiplikationen, Optimizer und alles, was nicht auf dem Device `mps` liegt.
Jede Ersetzung prüft ihre Eingaben zur Laufzeit erneut (Device, Dtype, Shapes und ob die Maske wirklich kausal ist)
und fällt auf den ursprünglichen PyTorch-Code zurück, wenn etwas nicht passt. Ein Fehltreffer kostet also
Geschwindigkeit, nicht Korrektheit.

So funktioniert es: `optimize` verpackt das `forward` deines Modells in `torch.compile` mit einem kleinen eigenen
Backend (nicht Inductor). TorchDynamo erfasst das Forward als Graph; cudaintosh sucht darin die Muster, setzt seine
Operationen ein und führt den Graphen als ganz normales Eager-PyTorch aus. Parameter, Buffer und `state_dict` bleiben
unberührt. Zwei Dinge solltest du wissen: Das Tracing macht den ersten Schritt langsamer (beim Benchmark-Modell um
weniger als eine Sekunde), und eine `copy.deepcopy` eines optimierten Modells teilt sich das verpackte Forward, also
optimiere die Kopie separat.

### Die Operationen

Kommt `optimize` mit deinem Modell nicht zurecht, ruf die Kernels direkt auf. Sie führen den Metal-Kernel auf
`mps`-Tensoren (float32, float16, bfloat16) aus und fallen überall sonst auf normales PyTorch zurück, in beiden Fällen
mit Autograd:

```python
import cudaintosh.ops as cops

y = cops.causal_attention(q, k, v)                     # (batch, heads, T, head_dim), wie SDPA mit is_causal=True
p = cops.causal_softmax(scores, scale=head_dim ** -0.5)  # softmax(scores * scale) mit kausaler Maske
h = cops.gelu(x)
```

## Live-Dashboard

```sh
python -m cudaintosh.dashboard                        # PyTorch (mps) gegen cudaintosh, live im Browser
python -m cudaintosh.dashboard --lanes mps cudaintosh mlx --steps 500
```

Es trainiert in jeder Spur dasselbe Modell mit denselben Batches, abwechselnd je einen Schritt, und zeichnet Zeit pro
Schritt, Tokens pro Sekunde, Loss und Speicher in Echtzeit. Nur die Standardbibliothek und eine HTML-Datei.

## Ergebnisse

Alle Zahlen unten stammen von einem einzigen Rechner: **MacBook Air M2 (8-Kern-GPU, 16 GB, lüfterlos), macOS 26.3,
Python 3.12.13, PyTorch 2.16.0, MLX 0.33.0, float32, gemessen am 29.12.2026.**

Das Modell ist ein zeichenbasiertes GPT im Stil von Karpathys "Let's build GPT": 6 Layer, 6 Heads, Embedding 384,
Kontext 256, Batch 32, GELU, kein Dropout, 10,8 Mio. Parameter, trainiert auf Tiny Shakespeare mit AdamW (lr 3e-4).
Dasselbe Modell gibt es in PyTorch und in MLX, mit derselben Initialisierung, denselben Optimizer-Einstellungen und
denselben Batches. Jeder Schritt endet mit einer vollständigen GPU-Synchronisation; die ersten 10 von 50 Schritten
werden nicht gemessen (CPU: 20 Schritte); angegeben ist der Median. Jedes Backend läuft in einem eigenen Prozess nach
einer Abkühlpause, und der thermische Zustand von macOS wird bei jedem Schritt aufgezeichnet.

| Backend | ms / Schritt (Median) | p10 bis p90 | Tokens / s | gegenüber PyTorch mps |
|---|---:|---:|---:|---:|
| **cudaintosh** (PyTorch `mps` + Metal-Kernels) | **354,6** | 354,3 bis 354,9 | **23.100** | **1,10x** |
| PyTorch `mps`, `scaled_dot_product_attention` | 381,8 | 377,5 bis 398,2 | 21.458 | 1,02x |
| PyTorch `mps` | 389,8 | 389,7 bis 390,1 | 21.016 | 1,00x |
| MLX, `mx.compile` | 404,2 | 403,6 bis 405,8 | 20.265 | 0,96x |
| MLX | 519,6 | 518,9 bis 520,7 | 15.766 | 0,75x |
| MLX, `mx.fast.scaled_dot_product_attention` | 677,1 | 570,9 bis 928,4 | 12.099 | 0,58x |
| PyTorch CPU | 1.664,6 | 1.507,7 bis 1.753,0 | 4.921 | 0,23x |

Befehl: `python -m cudaintosh.bench --backends mps cudaintosh mlx mlx-compiled mps-sdpa mlx-sdpa cpu --cooldown 60`
(Rohdaten in [`docs/data/bench.json`](docs/data/bench.json)). In diesem Lauf hat das cudaintosh-Backend die Kernels
noch über Flags im Benchmark-Modell eingeschaltet; inzwischen läuft es über `cudaintosh.optimize`, das dieselben Kernels
verwendet. Ein kürzerer Lauf über `optimize` am selben Abend ergab 379,3 ms gegenüber 417,5 ms für reines PyTorch,
wieder 1,10x (20 Schritte, thermischer Zustand "fair", deshalb sind beide langsamer als in der Tabelle).

Die Einschränkungen, ganz offen:

- **Ein Modell, ein Chip.** Ein größeres Modell verbringt mehr Zeit in Matrixmultiplikationen, die cudaintosh nicht
  anfasst, und gewinnt daher wahrscheinlich weniger als 1,10x (noch nicht gemessen). Andere Chips können in beide
  Richtungen abweichen. [Schick uns deine Zahlen.](#lass-den-benchmark-auf-deinem-mac-laufen-und-schick-uns-die-zahlen)
- **MLX war hier langsamer als PyTorch**, entgegen dem, was viele erwarten. Die MLX-Seite habe ich noch nicht
  profiliert; lies diese Zeilen also als "das hat dieser Benchmark gemessen", nicht als Urteil über MLX.
- **Manche Zeilen sind verrauscht.** PyTorch und cudaintosh liefen im thermischen Zustand "nominal" mit einer Spanne
  p10 bis p90 unter 1 %; ab den MLX-Zeilen meldete der Mac "fair". Die beiden SDPA-Zeilen und die CPU-Zeile hatten
  breite Spannen; ein früherer Lauf ergab 377,5 ms für PyTorch-SDPA, 483,4 ms für MLX-Fast-SDPA und 1.162,1 ms für die
  CPU. Später am Abend, als andere Apps beschäftigt waren, wurden die Schritte aller Backends mitten im Lauf bis zu
  10x langsamer; diese Läufe wurden verworfen. Auf einem lüfterlosen Mac: Benchmark mehrmals laufen lassen und breiten
  Spannen misstrauen.
- **Gleicher Loss.** Über 50 Schritte weichen die Loss-Kurven von cudaintosh und PyTorch höchstens um 8e-6 voneinander
  ab. Der Speicherbedarf entspricht reinem PyTorch (1.635 vs. 1.636 MB); PyTorchs SDPA brauchte weniger (1.421 MB).

### Der fusionierte Softmax bei verschiedenen Kontextlängen

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/softmax-sweep-dark.svg">
  <img alt="Beschleunigung des fusionierten Kernels aus Skalierung, kausaler Maske und Softmax gegenüber PyTorch bei Kontextlängen von 128 bis 2048: zwischen 3,2x und 4,1x." src="docs/images/softmax-sweep-light.svg">
</picture>

`python -m cudaintosh.opbench sweep`, vorwärts + rückwärts, float32, 8192 Tokens pro Batch, 6 Heads; PyTorch und
cudaintosh wurden in abwechselnden Runden gemessen, damit ein ausgelasteter oder warmer Rechner beide gleich bremst.
Dieser Lauf hatte den thermischen Zustand "fair" und Hintergrundlast, daher liegen die absoluten Zeiten über denen
eines unbelasteten Macs (unbelastet, bei T = 256: 8,21 ms für PyTorch gegenüber 2,25 ms, 3,6x); das Diagramm zeigt die
Verhältnisse. Im selben Lauf die komplette kausale Attention (Head-Größe 64) mit `cudaintosh.ops.causal_attention`
gegenüber PyTorchs `scaled_dot_product_attention`: 5,4 vs. 7,7 ms bei T = 128, 9,2 vs. 13,1 bei 256, 16,5 vs. 23,7 bei
512, 39,9 vs. 55,5 bei 1024 und 249 vs. 363 bei 2048 (Rohdaten in
[`docs/data/softmax-sweep.json`](docs/data/softmax-sweep.json)).

Der GELU-Kernel ist genauso schnell wie der von PyTorch (etwa 90 GB/s, nahe an der Speicherbandbreite des M2; 1,00x
vorwärts und rückwärts). Eine elementweise Operation allein kann einen guten Kernel nicht schlagen; helfen wird sie
erst, wenn sie mit der vorangehenden Matrixmultiplikation fusioniert ist. Sie ist im Repo als das einfachste
vollständige Beispiel für einen Kernel.

## Wie es funktioniert

PyTorchs `mps`-Backend führt die meisten Operationen als einzelne GPU-Kernels aus, und jeder liest seine Eingaben aus
dem Speicher und schreibt sein Ergebnis zurück. Für große Matrixmultiplikationen ist das in Ordnung: Sie sind
rechengebunden und laufen auf diesem M2 schon bei grob 80 % der geschätzten float32-Spitzenleistung der GPU. Aber ein
Drittel eines Schritts bei einem kleinen GPT ist Arbeit der anderen Art: billige elementweise Operationen, die jeweils
einmal komplett über große Tensoren gehen. Attention ist der schlimmste Fall: Skalieren, Maskieren und Softmax auf der
Score-Matrix (Batch, Heads, T, T) kosten vorwärts drei Durchläufe und rückwärts noch einmal drei, beim Benchmark-Modell
je 50 MB.

cudaintosh ersetzt Gruppen solcher Durchläufe durch einen einzigen Metal-Kernel. Der fusionierte Softmax gibt jede Zeile
der Score-Matrix an eine SIMD-Gruppe (32 GPU-Threads), liest nur die sichtbare Hälfte des kausalen Dreiecks, berechnet
Maximum und Summe in einem Durchlauf mit dem "Online-Softmax"-Trick und schreibt die Wahrscheinlichkeiten einmal; auch
der Backward-Pass ist ein einziger Durchlauf. Die Kernels sind schlichter Metal-Quelltext in Strings, zur Laufzeit
kompiliert mit `torch.mps.compile_shader`, das in PyTorch enthalten ist; cudaintosh zu installieren ist also nur ein
`pip install`. Lies [`cudaintosh/kernels/softmax.py`](cudaintosh/kernels/softmax.py): Thread-Aufteilung und Online-Softmax
sind in den Kommentaren erklärt.

## Roadmap

- [x] Benchmark: PyTorch `mps` gegen MLX gegen CPU, mit Synchronisation, Warm-up und Temperaturüberwachung
- [x] Erste Kernels: GELU, fusionierte Skalierung + kausale Maske + Softmax (vorwärts und rückwärts)
- [x] `cudaintosh.optimize(model)`
- [ ] Fusionierte Attention, die die T x T-Matrix nie schreibt (im Stil von Flash Attention): weniger Speicher und der nächste große Sprung
- [ ] Training in float16 / bfloat16 mit `torch.autocast`, gemessen gegen MLX in bf16
- [ ] Fusionierte LayerNorm, und GELU fusioniert mit der vorangehenden Matrixmultiplikation
- [ ] Die MLX-Seite profilieren, um zu verstehen, warum sie hier langsamer war
- [ ] Vergleich mit `torch.compile` (Inductor) auf `mps`
- [ ] Ergebnisse auf mehr Chips: M1, M3, M4, Pro, Max, Ultra (hier kommst du ins Spiel)

## Lass den Benchmark auf deinem Mac laufen und schick uns die Zahlen

Die Zahlen oben stammen von einem einzigen Chip. Wenn du einen anderen Mac hast, bekommst du deine mit zwei Befehlen:

```sh
pip install -e ".[mlx]"     # in einem Klon dieses Repos
python -m cudaintosh.bench --backends mps cudaintosh mlx mlx-compiled mps-sdpa cpu --cooldown 60
```

Dann öffne ein [Benchmark-Issue](https://github.com/matheussantosr/cudaintosh/issues/new?template=benchmark_result.yml)
und füge die Ausgabe ein. Das dauert 15 bis 20 Minuten, die meiste Zeit wartet der Mac zwischen den Backends aufs
Abkühlen. Ergebnisse von M1-, M3- und M4-Chips und von Macs mit Lüfter sind besonders willkommen.

Weitere Werkzeuge im Repo:

```sh
python -m cudaintosh.profile          # wohin die GPU-Zeit eines mps-Trainingsschritts geht, pro Operation
python -m cudaintosh.opbench softmax  # ein Kernel gegen die PyTorch-Operationen, die er ersetzt
python -m cudaintosh.opbench sweep    # der fusionierte Softmax bei Kontextlängen von 128 bis 2048
python -m cudaintosh.plots            # die Diagramme in docs/images aus docs/data neu zeichnen
python -m pytest tests               # jeder Kernel gegen PyTorch, vorwärts und rückwärts
```

## Mitmachen

Bug-Reports, Benchmark-Zahlen, Modelle, die `optimize` verstehen sollte, und neue Kernels sind alle willkommen. In
[CONTRIBUTING.md](CONTRIBUTING.md) (auf Englisch) stehen Einrichtung, Tests und eine Schritt-für-Schritt-Anleitung für
einen neuen Kernel.

## Lizenz

[MIT](LICENSE). Nur Mac, mit Absicht: Pläne für Windows oder Linux gibt es nicht (die haben ja CUDA).
