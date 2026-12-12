# AirLLM da terminale

Chat locale e benchmark per Qwen2.5-7B-Instruct. Confronta la modalità standard, che carica i layer via [AirLLM](https://github.com/lyogavin/airllm), con il **Loop Transformer** sperimentale, a parità di pesi. Questo progetto usa AirLLM come dipendenza: non è il pacchetto ufficiale.

[Versione inglese](https://github.com/vroby65/airllm/tree/main) · [Edizione live avviabile](https://github.com/vroby65/airllm.asm/tree/italiano)

## Installazione

Dalla radice del repository, con [uv](https://docs.astral.sh/uv/) installato:

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python \
  --index-url https://download.pytorch.org/whl/cpu 'torch==2.9.1'
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/hf download Qwen/Qwen2.5-7B-Instruct \
  --local-dir Qwen2.5-7B-Instruct
```

L'esempio installa PyTorch per CPU. Se la versione installata supporta CUDA e la GPU è disponibile, gli script la usano automaticamente. Serve la rete per l'installazione; chat e benchmark usano i pesi locali. Tieni spazio libero anche per la copia dei layer separati prodotta da AirLLM.

## Chat

```bash
./chat.sh           # modalità standard
./chat.sh --loop    # loop sperimentale
./chat.sh --loop 'Spiegami cosa fa il loop.'
```

La chat usa l'italiano per impostazione predefinita e conserva il contesto fino a Ctrl+D. Con una domanda come argomento e l'input non interattivo, stampa una sola risposta.

Il loop ripete tre volte i layer del decoder con indici 11–16. A ogni passaggio combina il risultato con lo stato precedente, con un peso di un terzo, e conserva la cache KV del primo passaggio. I pesi non cambiano. Il loop richiede più calcoli e non implica risposte migliori.

## Benchmark

```bash
./bench.sh
./bench.sh --case percorso
```

Il benchmark esegue gli stessi casi in italiano nelle due modalità, scegliendo sempre il token più probabile. Salva in `rapporti/` un file Markdown con risposte, tempi, token e controlli fattuali. I controlli valgono per questi casi e non sono una misura generale della qualità del modello.

```bash
.venv/bin/python -m unittest discover -v
```

Il repository contiene sorgenti e test, non i [pesi del modello](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct), i rapporti generati o l'ambiente Python locale.
