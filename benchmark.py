import argparse
import gc
import json
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from time import perf_counter

from benchmark_cases import CASES
from chat import SYSTEM_PROMPT, encode_messages, load_model


MODES = ("Standard", "Loop")
REPORT_DIR = Path(__file__).resolve().with_name("rapporti")


@dataclass
class Run:
    reply: str = ""
    tokens: int = 0
    seconds: float = 0
    error: str | None = None


@dataclass
class Assessment:
    fields: dict | None
    correct: set[str]
    words: int
    references: tuple[str, ...]


def make_prompt(case):
    keys = ", ".join(case.expected)
    return (
        f'{case.prompt}\n\nChiudi con una scheda nel formato VERIFICA: {{...}}. '
        f'Usa un oggetto JSON con questi campi: {keys}. La scheda è fuori dal conteggio delle parole.'
    )


def values_match(expected, actual):
    if isinstance(expected, bool) or isinstance(actual, bool):
        return expected is actual
    if isinstance(expected, str) and isinstance(actual, str):
        return expected.casefold() == actual.strip().casefold()
    if isinstance(expected, list) and isinstance(actual, list):
        return len(expected) == len(actual) and all(values_match(a, b) for a, b in zip(expected, actual))
    return expected == actual


def assess_reply(case, reply):
    marker = re.search(r"(?im)^[ \t]*(?:\*\*)?VERIFICA:(?:\*\*)?[ \t]*", reply)
    body = reply[:marker.start()] if marker else reply
    candidate = reply[marker.end():] if marker else reply
    prefix, opening, remainder = candidate.rpartition("{")
    payload, closing, tail = remainder.rpartition("}")
    fields = None
    if opening and closing and tail.strip() in ("", "```"):
        try:
            fields = json.loads("{" + payload + "}")
        except ValueError:
            pass
        if fields is not None and marker is None:
            body = re.sub(r"(?i)```(?:json)?\s*$", "", prefix)

    correct = {key for key, value in case.expected.items() if fields is not None and values_match(value, fields.get(key))}
    words = len(re.findall(r"\b[^\W\d_]+(?:[’'-][^\W\d_]+)*\b", body))
    references = tuple(reference for reference in case.references if f"[{reference}]" in body)
    return Assessment(fields, correct, words, references)


def generate_reply(model, case, device):
    import torch

    inputs = encode_messages(model, [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": make_prompt(case)},
    ], device)
    if device.startswith("cuda"):
        torch.cuda.synchronize(device)
    start = perf_counter()
    output = model.generate(
        **inputs, max_new_tokens=case.max_new_tokens, cache_implementation="dynamic",
        do_sample=False, temperature=None, top_p=None, top_k=None,
    )
    if device.startswith("cuda"):
        torch.cuda.synchronize(device)
    seconds = perf_counter() - start
    tokens = output[0, inputs["input_ids"].shape[-1]:]
    return Run(model.tokenizer.decode(tokens, skip_special_tokens=True), len(tokens), seconds)


def code_block(text):
    longest = max((len(match) for match in re.findall(r"`+", text)), default=0)
    fence = "`" * max(3, longest + 1)
    return f"{fence}text\n{text.strip()}\n{fence}"


def write_report(path, cases, results, load_errors, device, status):
    assessments = {
        (case.slug, mode): assess_reply(case, results[case.slug, mode].reply)
        for case in cases for mode in MODES
        if (case.slug, mode) in results and results[case.slug, mode].error is None
    }
    total_checks = sum(len(case.expected) for case in cases)
    lines = [
        "# Rapporto AirLLM", "", f"**{status}** · Qwen2.5 7B · `{device}` · generazione greedy", "",
        "| Modalità | Casi completati | Controlli fattuali superati / previsti |",
        "| --- | ---: | ---: |",
    ]
    for mode in MODES:
        scores = [assessment for (_, name), assessment in assessments.items() if name == mode]
        correct = sum(len(score.correct) for score in scores)
        lines.append(f"| {mode} | {len(scores)}/{len(cases)} | {correct}/{total_checks} |")
    lines.extend([
        "", "I controlli confrontano i valori della scheda finale con le soluzioni attese. "
        "La lunghezza e la presenza dei riferimenti sono indicatori separati. "
        "Per valutare la qualità, confronta le risposte integrali con i criteri di lettura di ogni caso.",
    ])

    for case in cases:
        lines.extend([
            "", f"## {case.title}", "", f"**Criterio di lettura.** {case.review}", "",
            "<details>", "<summary>Consegna</summary>", "", code_block(make_prompt(case)), "", "</details>",
        ])
        for mode in MODES:
            lines.extend(["", f"### {mode}", ""])
            result = results.get((case.slug, mode))
            error = result.error if result else load_errors.get(mode)
            if error:
                lines.extend(["Esecuzione fallita.", "", code_block(error)])
                continue
            if result is None:
                lines.append("Da eseguire.")
                continue

            assessment = assessments[case.slug, mode]
            lines.extend([
                f"- Controlli fattuali superati **{len(assessment.correct)}/{len(case.expected)}**.",
                f"- {assessment.words} parole nel testo, {result.tokens}/{case.max_new_tokens} token generati, "
                f"{result.seconds:.1f} s di generazione.",
            ])
            if case.word_range:
                minimum, maximum = case.word_range
                length = "rispettata" if minimum <= assessment.words <= maximum else "fuori intervallo"
                lines.append(f"- Lunghezza richiesta {minimum}–{maximum} parole · **{length}**.")
            if case.references:
                missing = ", ".join(ref for ref in case.references if ref not in assessment.references)
                found = f"{len(assessment.references)}/{len(case.references)}"
                lines.append(f"- Riferimenti presenti {found}." + (f" Mancano {missing}." if missing else ""))
            if result.tokens == case.max_new_tokens:
                lines.append("- Limite di generazione raggiunto.")
            if assessment.fields is None:
                lines.append("- Scheda JSON assente o illeggibile.")
            mismatches = {
                key: {"atteso": value, "ottenuto": (assessment.fields or {}).get(key)}
                for key, value in case.expected.items() if key not in assessment.correct
            }
            if mismatches:
                lines.extend(["", "Valori da verificare.", "", code_block(json.dumps(mismatches, ensure_ascii=False, indent=2))])
            lines.extend([
                "", "<details>", "<summary>Risposta integrale</summary>", "",
                code_block(result.reply), "", "</details>",
            ])

    temp_path = path.with_suffix(".tmp")
    temp_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    temp_path.replace(path)


def run_benchmark(cases, device, path):
    results = {}
    load_errors = {}
    write_report(path, cases, results, load_errors, device, "In corso")
    try:
        for mode in MODES:
            print(f"[{mode}] Caricamento su {device}", flush=True)
            try:
                model = load_model(mode == "Loop", device)
            except Exception as error:
                load_errors[mode] = f"{type(error).__name__}: {error}"
                print(load_errors[mode], flush=True)
                continue
            try:
                for case in cases:
                    print(f"[{mode}] {case.title} · fino a {case.max_new_tokens} token", flush=True)
                    try:
                        result = generate_reply(model, case, device)
                    except Exception as error:
                        result = Run(error=f"{type(error).__name__}: {error}")
                    results[case.slug, mode] = result
                    print(result.error or f"{result.tokens} token in {result.seconds:.1f} s", flush=True)
                    write_report(path, cases, results, load_errors, device, "In corso")
            finally:
                del model
                gc.collect()
    except KeyboardInterrupt:
        status, exit_code = "Interrotto", 130
    else:
        failed = load_errors or any(result.error for result in results.values())
        status, exit_code = ("Completato con errori", 1) if failed else ("Completato", 0)
    write_report(path, cases, results, load_errors, device, status)
    return exit_code


def main():
    parser = argparse.ArgumentParser(description="Confronta AirLLM standard e loop e salva un rapporto Markdown.")
    parser.add_argument("--case", choices=[case.slug for case in CASES], help="Esegui un solo caso")
    args = parser.parse_args()
    import torch

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    cases = tuple(case for case in CASES if args.case in (None, case.slug))
    REPORT_DIR.mkdir(exist_ok=True)
    path = REPORT_DIR / datetime.now().strftime("airllm-%Y%m%d-%H%M%S-%f.md")
    print(f"Rapporto in {path}", flush=True)
    exit_code = run_benchmark(cases, device, path)
    print(f"Rapporto salvato in {path}", flush=True)
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
