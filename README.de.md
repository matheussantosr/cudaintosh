<p align="right"><a href="README.md">English</a> · <a href="README.pt-BR.md">Português (Brasil)</a> · <b>Deutsch</b></p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/logo/lockup-dark.svg">
    <img src="docs/logo/lockup.svg" alt="cudaintosh" width="460">
  </picture>
</p>

**CUDA ist nie auf den Macintosh gekommen. Also haben wir ein paar Kernels selbst geschrieben.**

cudaintosh ist eine Sammlung handgeschriebener Metal-Kernels für das Training von PyTorch-Modellen auf Macs mit Apple
Silicon, eingeschaltet mit einer Zeile: blockweise ("Flash"-)Attention, die die T x T-Matrix nie speichert, ein
fusioniertes Linear + Cross-Entropy, das die Logits nie speichert, fusionierte RMSNorm, SwiGLU und RoPE sowie ein
AdamW-Schritt in einem Durchgang. Es funktioniert mit Hugging-Face-Modellen (Llama/SmolLM2, Qwen2, Qwen3, Mistral,
GPT-2) und mit deinen eigenen. Kein C++-Build, kein Xcode, du bleibst in PyTorch.

[![tests](https://github.com/matheussantosr/cudaintosh/actions/workflows/tests.yml/badge.svg)](https://github.com/matheussantosr/cudaintosh/actions/workflows/tests.yml)
![macOS on Apple Silicon](https://img.shields.io/badge/macOS-Apple%20Silicon-black?logo=apple)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

```python
import cudaintosh
from transformers import AutoModelForCausalLM

model = AutoModelForCausalLM.from_pretrained("HuggingFaceTB/SmolLM2-135M").to("mps")
cudaintosh.optimize(model)                              # zeigt, was ersetzt wurde
opt = cudaintosh.AdamW(model.parameters(), lr=3e-4)     # direkter Ersatz für torch.optim.AdamW

loss = model(input_ids=ids, labels=ids).loss            # trainieren wie gewohnt
loss.backward(); opt.step(); opt.zero_grad()
```

> **Stand: v2, früh und ehrlich.** Gemessen auf einem MacBook Air M2, gegen PyTorch 2.16 auf `mps`, Forward +
> Backward: Die Attention-Kernels sind bei Head-Dimension 64 (Kontext 1024 bis 4096) **2,0- bis 2,2-mal so schnell wie
> PyTorchs SDPA**, der fusionierte Loss ist **2,7-mal so schnell und hält 110 bis 130 MB statt 192 bis 1.536 MB
> fest**, und RMSNorm, RoPE, SwiGLU und AdamW sind für sich genommen 1,4- bis 5,5-mal so schnell. Die einzige bisher
> gemessene End-to-End-Zahl stammt aus v1: **1,10x für einen vollständigen Trainingsschritt eines GPT mit 10,8 Mio.
> Parametern**. Die End-to-End-Zahlen von v2 für SmolLM2, GPT-2 und Qwen2.5 **stehen noch aus**: Der Mac, auf dem sie
> liefen, war stundenlang thermisch gedrosselt, und gedrosselte Zahlen werden hier nicht veröffentlicht. Ein einziger
> Befehl reproduziert sie (siehe [End-to-End](#end-to-end-ausstehend)).

## Installation

Du brauchst einen Mac mit Apple Silicon (M1 oder neuer), Python 3.10+ und PyTorch 2.6+ (entwickelt unter macOS 26.3
mit PyTorch 2.16.0); für Hugging-Face-Modelle transformers 5 (entwickelt mit 5.27.1).

```sh
pip install "cudaintosh[hf] @ git+https://github.com/matheussantosr/cudaintosh"
```

Aus dem Quellcode, mit MLX für den Vergleichsbenchmark von v1 und pytest für die Tests:

```sh
git clone https://github.com/matheussantosr/cudaintosh && cd cudaintosh
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[hf,mlx,dev]"
```

## Was `optimize` ersetzt

`cudaintosh.optimize(model)` ändert das Modell an Ort und Stelle und gibt es zurück. Bei einem Hugging-Face-Modell gibt
es einen Bericht wie diesen aus; `cudaintosh.report(model)` zeigt ihn jederzeit erneut, samt allem, was auf PyTorch
zurückgefallen ist, und warum.

```
cudaintosh: active (attn_implementation 'sdpa' -> 'cudaintosh', fused loss, RMSNorm, SwiGLU, RoPE)
  replaced attention -> blocked Metal attention (transformers attention backend) in 30 layers
  replaced lm_head + cross-entropy -> fused linear cross-entropy (logits never stored) in the output layer
  replaced RMSNorm -> Metal RMSNorm in 61 norms
  replaced MLP silu(gate) * up -> Metal SwiGLU in 30 MLPs
  replaced rotary embeddings (apply_rotary_pos_emb) -> Metal RoPE in all layers
```

| Teil | Llama, SmolLM2, Qwen2, Qwen3, Mistral | GPT-2 | andere transformers-Modelle | dein eigenes Modell |
|---|---|---|---|---|
| Attention: blockweise Kernels, Speicher wächst mit T, nicht mit T² | ja (Head-Dimension 32, 64, 80, 96; bei 128 bleibt SDPA, siehe unten) | ja | ja, wenn das Modell die Attention-Backends von transformers unterstützt | `F.scaled_dot_product_attention(..., is_causal=True)`; das maskierte Softmax-Muster von nanoGPT bekommt stattdessen den fusionierten Softmax aus v1 |
| Loss: lm_head + Cross-Entropy fusioniert, Logits nie gespeichert | ja | ja | nein | `cudaintosh.ops.linear_cross_entropy` |
| RMSNorm | ja | - | nein | `cudaintosh.ops.rms_norm` |
| SwiGLU (`silu(gate) * up`) | ja | - | nein | `cudaintosh.ops.swiglu` |
| RoPE | ja | - | nein | `cudaintosh.ops.apply_rope` |
| GELU | - | PyTorchs Tanh-GELU in einem Kernel statt acht Operationen | nein | `nn.GELU` / `F.gelu` (Kernel aus v1) |
| Optimierer | `cudaintosh.AdamW` für jedes Modell, direkter Ersatz für `torch.optim.AdamW` (ohne `amsgrad` und `maximize`) | | | |

Jeder Ersatz prüft seine Eingaben zur Laufzeit und fällt auf den ursprünglichen PyTorch-Code zurück, wenn sie nicht
passen; ein falscher Treffer kostet also Geschwindigkeit, nicht Korrektheit. Auf PyTorch zurück fallen: Tensoren, die
nicht auf `mps` oder nicht in float32/float16/bfloat16 liegen, Attention-Dropout im Training (auf 0.0 setzen; bei
GPT-2 ist es standardmäßig an), Sliding-Window-Schichten, Logit-Soft-Capping, Attention Sinks, ALiBi und andere
Positions-Biases, nicht-kausale Attention (Encoder, Cross-Attention), eigene 4-D-Masken und gepackte Sequenzen,
`output_attentions=True`. Padding-Masken aus `attention_mask` werden unterstützt, ebenso Generierung mit KV-Cache. In
Trainingsaufrufen mit `labels` liefert der fusionierte Loss `logits=None`, weil er sie nie berechnet; Aufrufe ohne
Labels (Generierung, Evaluation) bleiben unverändert. Jeder Teil lässt sich abschalten:
`cudaintosh.optimize(model, loss=False, norm=False, mlp=False, rope=False, attention=False)`.

Kein Hugging-Face-Modell? Derselbe Aufruf sucht die Muster im Graphen deines Modells (er zeichnet `forward` mit
TorchDynamo auf und führt das Ergebnis als normales Eager-PyTorch aus), oder du rufst die Operationen direkt auf:

```python
import cudaintosh.ops as cops

y = cops.attention(q, k, v, causal=True)                        # (batch, heads, T, head_dim); speichert nie T x T
loss = cops.linear_cross_entropy(h, lm_head.weight, labels)     # speichert nie die Logits (Tokens, Vokabular)
y = cops.rms_norm(x, weight, eps=1e-6)
y = cops.swiglu(gate, up)                                       # silu(gate) * up
q, k = cops.apply_rope(q, k, cos, sin)                          # wie apply_rotary_pos_emb in transformers
```

Sie führen auf `mps`-Tensoren den Metal-Kernel aus und überall sonst einfaches PyTorch, in beiden Fällen mit Autograd.

## Ergebnisse

Alle Zahlen stammen von einem Rechner: **MacBook Air M2 (8-Kern-GPU, 16 GB, lüfterlos), macOS 26.3, Python 3.12.13,
PyTorch 2.16.0, transformers 5.27.1**, gemessen an dem Datum, das bei jeder Tabelle steht. Ein lüfterloses Air wird
langsamer, wenn es heiß wird, deshalb trägt jede Zeile die thermische Druckstufe von macOS, bei der sie gemessen wurde
("nominal" ist kühl; "moderate" heißt, das System hat begonnen, die Wärme zu steuern; "heavy" heißt gedrosselt, und
diese Zeiten fehlen). Die Zeiten der Operationen wechseln PyTorch und cudaintosh rundenweise ab, damit eine
Temperaturänderung beide gleich trifft; das Verhältnis ist die verlässliche Zahl.

### Attention (Forward + Backward)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/attention-float32-dark.svg">
  <img alt="Kausale Attention, Forward und Backward, cudaintosh gegen PyTorchs SDPA, float32: 1,75x bis 2,19x bei Head-Dimension 64, 0,90x bis 1,02x bei Head-Dimension 128." src="docs/images/attention-float32-light.svg">
</picture>

Kausal, Batch 1, `python -m cudaintosh.opbench attention`, 30.12.2026, alle Zeilen "nominal". Head-Dimension 64 ist
die Form von SmolLM2-135M (9 Query-Heads, 3 Key/Value-Heads); Head-Dimension 128 nutzt 8 Heads.

| Kontext | Head-Dim. 64, float32: SDPA / cudaintosh | bfloat16 | Head-Dim. 128, float32 | bfloat16 |
|---:|---:|---:|---:|---:|
| 512 | 2,22 / 1,27 ms, **1,75x** | 2,41 / 1,31 ms, **1,84x** | 2,87 / 3,21 ms, 0,90x | 3,26 / 3,23 ms, 1,01x |
| 1.024 | 8,17 / 4,12 ms, **1,98x** | 8,62 / 4,37 ms, **1,97x** | 10,78 / 11,24 ms, 0,96x | 11,73 / 11,53 ms, 1,02x |
| 2.048 | 33,16 / 15,16 ms, **2,19x** | 35,10 / 16,20 ms, **2,17x** | 43,63 / 42,89 ms, 1,02x | 44,52 / 44,45 ms, 1,00x |
| 4.096 | 125,54 / 60,70 ms, **2,07x** | 127,78 / 60,67 ms, **2,11x** | 168,24 / 175,21 ms, 0,96x | 158,78 / 171,78 ms, 0,92x |

Bei Head-Dimension 128 sind die Kernels nicht schneller als SDPA, deshalb behält `optimize()` dort standardmäßig SDPA
(`attention=True` nutzt die Kernels trotzdem, was weiterhin Speicher spart). Bei langem Kontext ist die
Speicherersparnis ohnehin der wichtigere Punkt: PyTorchs SDPA auf `mps` legt die Score-Matrix (Heads, T, T) komplett an,
bei 8.192 Tokens sind das für SmolLM2 2,25 GiB pro Schicht; die blockweisen Kernels speichern eine Zahl pro Query-Zeile.

### Fusioniertes Linear + Cross-Entropy (Forward + Backward)

lm_head + Loss in den Größen von SmolLM2 (Hidden 576, Vokabular 49.152), float32,
`python -m cudaintosh.opbench loss`, 30.12.2026. "Gehalten" ist der Speicher, der nach dem Forward noch belegt ist,
also das, was der Loss für den Backward festhält.

| Tokens | PyTorch | cudaintosh | Faktor | PyTorch hält | cudaintosh hält | thermisch |
|---:|---:|---:|---:|---:|---:|---|
| 1.024 | 347,7 ms | 125,8 ms | **2,76x** | 192 MB | 110 MB | nominal |
| 2.048 | 659,1 ms | 244,3 ms | **2,70x** | 384 MB | 113 MB | nominal |
| 4.096 | - | - | - | 768 MB | 117 MB | heavy (Zeiten weggelassen) |
| 8.192 | - | - | - | 1.536 MB | 126 MB | heavy (Zeiten weggelassen) |

Die Speicherspalten hängen nicht von der Temperatur ab, deshalb stehen alle vier Zeilen da; bei PyTorch wächst der
Wert mit der Zahl der Tokens, bei cudaintosh bleibt er flach.

### RMSNorm, SwiGLU, RoPE, AdamW

`python -m cudaintosh.opbench layers`, float32, Größen von SmolLM2-135M, 30.12.2026, thermischer Zustand **moderate**
in allen Zeilen (nicht "nominal": die absoluten Zeiten sind eher etwas zu langsam; die Verhältnisse stammen aus
abwechselnden Runden).

| Operation (Forward + Backward) | Form | PyTorch | cudaintosh | Faktor |
|---|---|---:|---:|---:|
| RMSNorm | 1.024 x 576 | 0,654 ms | 0,170 ms | **3,84x** |
| RMSNorm | 4.096 x 576 | 3,008 ms | 0,814 ms | **3,69x** |
| SwiGLU | 1.024 x 1.536 | 1,013 ms | 0,597 ms | **1,70x** |
| SwiGLU | 4.096 x 1.536 | 3,954 ms | 2,278 ms | **1,74x** |
| RoPE (q: 9 Heads, k: 3 Heads, Head-Dim. 64) | 1.024 Positionen | 0,798 ms | 0,189 ms | **4,22x** |
| RoPE | 4.096 Positionen | 3,990 ms | 0,723 ms | **5,52x** |
| AdamW-Schritt, 134,5 Mio. Parameter, gegen `torch.optim.AdamW()` (Standard) | | 105,0 ms | 44,9 ms | **2,34x** |
| AdamW-Schritt, gegen `torch.optim.AdamW(fused=True)` | | 62,0 ms | 44,9 ms | **1,38x** |

Rohdaten zu allem oben: [`docs/data/`](docs/data/).

### End-to-End (ausstehend)

Die Zahlen, auf die es ankommt, sind vollständige Trainingsschritte (Forward, Backward und Optimierer) mit echten
Modellen und der längste Kontext, der sich noch trainieren lässt. Sie sind **noch nicht gemessen**: In der Nacht zum
30.12.2026 blieb der Mac beim Laden stundenlang auf thermischem Druck "heavy", mit Schritten bis zu 12-mal so langsam
wie in einem kühlen Lauf, und diese Ergebnisse wurden verworfen. Dieser Abschnitt wird mit dem folgenden Befehl
gefüllt, den jeder ausführen kann:

```sh
python -m cudaintosh.campaign          # Stunden, meist Warten aufs Abkühlen; fortsetzbar; schreibt docs/data/ und die Diagramme
```

Er misst SmolLM2-135M, GPT-2 small und Qwen2.5-0.5B bei Kontext 512, 1.024 und 2.048 (GPT-2 endet bei seinen 1.024
Positionen), in float32 und bfloat16, mit Batch 1 und 4: PyTorch (SDPA + `torch.optim.AdamW`) gegen cudaintosh
(`optimize()` + `cudaintosh.AdamW`), **im Gleichschritt**, abwechselnd je ein Trainingsschritt, damit Wärme beide
gleich bremst; die Kennzahl ist der Median der Verhältnisse benachbarter Schrittpaare. Danach der längste
trainierbare Kontext mit und ohne Gradient Checkpointing, eine Loss-Kontrolle über 40 Schritte mit echtem Text und das
kleine GPT aus v1. Siehe [CONTRIBUTING.md](CONTRIBUTING.md#the-v2-campaign).

Was zu erwarten ist, ehrlich gesagt: Ein Trainingsschritt besteht überwiegend aus Matrixmultiplikationen, und die
überlässt cudaintosh PyTorch. Die Kernels beschleunigen den Rest (Attention, Loss, Normen, Optimierer), daher wird
der End-to-End-Gewinn kleiner ausfallen als die Faktoren pro Operation oben, und am größten bei langem Kontext und
kleinem Batch, wo Attention, Loss und Optimierer einen großen Teil des Schritts ausmachen. Die Speicherersparnis
schrumpft so nicht.

### v1: ein kleines GPT, vollständiger Trainingsschritt

Gemessen am 29.12.2026 mit v1 (die fusionierten Kernels für Skalierung + kausale Maske + Softmax und für GELU), bevor
es die v2-Kernels gab: ein zeichenbasiertes GPT mit 10,8 Mio. Parametern (6 Schichten, 6 Heads, Embedding 384,
Kontext 256, Batch 32, float32, Tiny Shakespeare, AdamW), Median aus 40 gemessenen Schritten, jedes Backend in einem
eigenen Prozess nach einer Abkühlpause.

| Backend | ms / Schritt | Tokens / s | gegen PyTorch `mps` |
|---|---:|---:|---:|
| **cudaintosh** v1 | **354,6** | **23.100** | **1,10x** |
| PyTorch `mps` + SDPA | 381,8 | 21.458 | 1,02x |
| PyTorch `mps` | 389,8 | 21.016 | 1,00x |
| MLX + `mx.compile` | 404,2 | 20.265 | 0,96x |
| MLX | 519,6 | 15.766 | 0,75x |

Derselbe Vergleich über `optimize()` und `cudaintosh.AdamW` aus v2 ist Teil der Kampagne oben
(`python -m cudaintosh.bench --lockstep --backends mps cudaintosh`). MLX wurde in v2 nicht verglichen.

## Einschränkungen

- **Ein Chip, ein Rechner.** Alles oben ist ein MacBook Air M2. Andere Chips können in beide Richtungen abweichen;
  [schick uns deine Zahlen](#auf-deinem-mac-ausführen).
- **Drosselung ohne Lüfter.** Ein MacBook Air unter Dauerlast oder beim Laden kann lange auf thermischem Druck
  "heavy" bleiben, und dann schwanken die Schrittzeiten um ein Mehrfaches. Die Werkzeuge speichern den thermischen
  Zustand jedes Schritts, und die Kampagne verschränkt PyTorch und cudaintosh, damit beide dieselben Bedingungen
  sehen; trotzdem: andere Apps schließen und breiten Streuungen misstrauen.
- **Head-Dimension 128** (viele Modelle ab 1 Mrd. Parameter): Dort sind die Attention-Kernels nicht schneller als
  SDPA, also behält `optimize()` SDPA, außer du verlangst die Kernels, um Speicher zu sparen.
- **Nicht unterstützte Funktionen fallen auf PyTorch zurück** ([Liste oben](#was-optimize-ersetzt)); der Bericht sagt,
  welche.
- **transformers 5 setzt bei `model.train()` manche Schichten zurück.** Seine "kernels"-Integration löscht bei jedem
  `train()` / `eval()` instanzweise `forward`-Überschreibungen von RMSNorm. cudaintosh tauscht stattdessen die Klasse
  des Moduls aus, damit der Ersatz bestehen bleibt; ein früherer v2-Stand hat ihn stillschweigend verloren.
- **MLX wird in v2 nicht verglichen**, und `torch.compile` (Inductor) auf `mps` noch gar nicht.

## Wie es funktioniert

PyTorchs `mps`-Backend führt die meisten Operationen als einzelne GPU-Kernels aus, und jeder liest seine Eingaben aus
dem Speicher und schreibt sein Ergebnis zurück. Große Matrixmultiplikationen sind rechengebunden, und die erledigt
PyTorch schon gut. Alles drumherum ist speichergebunden: Eine Norm, eine Aktivierung, ein Rotary Embedding oder ein
Optimiererschritt machen mehrere volle Durchgänge über große Tensoren, und Attention und Loss bauen Zwischenergebnisse
der Größe T x T und Tokens x Vokabular. cudaintosh ersetzt jede dieser Gruppen von Durchgängen durch einen
Metal-Kernel und baut die großen Zwischenergebnisse nie:

- **Attention** geht die Keys blockweise mit einem Online-Softmax durch, nutzt die 8 x 8-`simdgroup`-Matrizen, die die
  Apple-GPU in Hardware multipliziert, und speichert nur die Ausgabe und eine Zahl pro Query-Zeile; der Backward
  berechnet die Scores blockweise neu (FlashAttention-2). [`kernels/flash_attention.py`](cudaintosh/kernels/flash_attention.py)
- **Der Loss** verarbeitet die Tokens in Stücken: die Logits eines Stücks, dann ein Kernel, der den Loss berechnet und
  die Logits mit ihrem Gradienten überschreibt, dann die Gradienten von Hidden States und Gewicht, alles schon im
  Forward. Außerdem teilt er das Matrixprodukt über das ganze Vokabular auf, weil `mps`-Matmuls bei sehr langer
  innerer Dimension sehr langsam werden. [`kernels/cross_entropy.py`](cudaintosh/kernels/cross_entropy.py)
- **RMSNorm, SwiGLU, RoPE und AdamW** werden jeweils zu einem Durchgang im Forward und einem oder zwei im Backward
  ([`kernels/`](cudaintosh/kernels/)).

Die Kernels sind Metal-Quelltext in Strings, zur Laufzeit mit `torch.mps.compile_shader` kompiliert, das mit PyTorch
mitkommt; cudaintosh zu installieren ist deshalb nur `pip install`. Hugging-Face-Modelle werden über die
Attention-Schnittstelle von transformers und durch Ersatz einzelner Module umgestellt, andere Modelle über ein kleines
TorchDynamo-Backend, das Muster im Graphen sucht. Jede Kernel-Datei erklärt in den Kommentaren, wie die Threads die
Arbeit aufteilen.

## Auf deinem Mac ausführen

```sh
pip install -e ".[hf,mlx]"                     # in einem Klon dieses Repositorys
python -m cudaintosh.campaign                  # v2: alles, fortsetzbar; --quick für einen kurzen Rauchtest
python -m cudaintosh.bench --backends mps cudaintosh mlx mlx-compiled mps-sdpa cpu --cooldown 60   # Benchmark aus v1
```

Danach eröffne ein [Benchmark-Ergebnis-Issue](https://github.com/matheussantosr/cudaintosh/issues/new?template=benchmark_result.yml)
mit der Ausgabe. Ergebnisse von M1-, M3- und M4-Chips und von Macs mit Lüfter sind besonders willkommen.

Weitere Werkzeuge im Repository:

```sh
python -m cudaintosh.opbench attention        # ein Kernel gegen die PyTorch-Operation, die er ersetzt (auch loss, layers)
python -m cudaintosh.memory search --model HuggingFaceTB/SmolLM2-135M   # längster trainierbarer Kontext
python -m cudaintosh.memory speed --model HuggingFaceTB/SmolLM2-135M    # volle Schritte, PyTorch und cudaintosh im Gleichschritt
python -m cudaintosh.profile --hf HuggingFaceTB/SmolLM2-135M --backend cudaintosh-adamw   # wohin die Zeit eines Schritts geht
python -m cudaintosh.dashboard                # PyTorch gegen cudaintosh, live im Browser (kleines GPT)
python -m cudaintosh.plots                    # die Diagramme in docs/images aus docs/data neu zeichnen
python -m pytest tests                        # jeder Kernel gegen PyTorch, Forward und Backward
```

## Roadmap

- [x] Benchmark mit Synchronisierung, Aufwärmen und Temperaturprotokoll; fusionierter Softmax und GELU aus v1
- [x] Blockweise (Flash-)Attention, Forward und Backward, mit Padding-Masken und Grouped-Query-Attention
- [x] Fusioniertes Linear + Cross-Entropy, RMSNorm, SwiGLU, RoPE, AdamW
- [x] `cudaintosh.optimize` für Hugging-Face-Modelle (Llama, Qwen2, Qwen3, Mistral, GPT-2)
- [ ] End-to-End-Zahlen für v2 auf einem kühlen Mac (`python -m cudaintosh.campaign`)
- [ ] Schnellere Attention bei Head-Dimension 128
- [ ] Vergleich mit `torch.compile` (Inductor) auf `mps` und mit MLX in bf16
- [ ] Ergebnisse auf weiteren Chips: M1, M3, M4, Pro, Max, Ultra (da kommst du ins Spiel)

## Mitmachen

Fehlerberichte, Benchmark-Zahlen, Modelle, die `optimize` verstehen sollte, und neue Kernels sind alle willkommen.
In [CONTRIBUTING.md](CONTRIBUTING.md) (auf Englisch) stehen Einrichtung, Tests, die Messkampagne und eine Anleitung
für einen neuen Kernel.

## Lizenz

[MIT](LICENSE). Absichtlich nur für den Mac: Pläne für Windows oder Linux gibt es nicht (die haben CUDA).
