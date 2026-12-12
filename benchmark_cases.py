from dataclasses import dataclass

from chat import MAX_NEW_TOKENS


@dataclass(frozen=True)
class Case:
    slug: str
    title: str
    prompt: str
    expected: dict
    review: str
    max_new_tokens: int
    word_range: tuple[int, int] | None = None
    references: tuple[str, ...] = ()


CASES = (
    Case(
        slug="percorso",
        title="Percorso con finestre temporali",
        prompt="""Un corriere parte da A al minuto 0. I soli tratti percorribili sono diretti e hanno queste durate in minuti:
A→B 7, A→C 4, C→B 2, B→D 3, C→D 9, D→E 2, B→E 12.
Deve ritirare un pacco a B al più tardi al minuto 7 e passare per D prima di consegnare a E.
Può aspettare solo a D. Può entrare nel tratto D→E prima del minuto 8 o dal minuto 11 incluso.
Il ritiro è istantaneo. Minimizza l'ora di consegna. In caso di parità scegli il percorso con meno attesa a D.
Spiega brevemente il calcolo anche per l'altro percorso ammissibile e usa una lista di località per il campo percorso.
I campi arrivo_d, attesa_d, arrivo_e e attesa_alternativa sono minuti interi.""",
        expected={"percorso": ["A", "B", "D", "E"], "arrivo_d": 10, "attesa_d": 1,
                  "arrivo_e": 13, "attesa_alternativa": 2},
        review="Il ragionamento deve confrontare il tempo di consegna dei due percorsi e applicare il criterio di spareggio.",
        max_new_tokens=640,
    ),
    Case(
        slug="inventario",
        title="Riconciliazione di movimenti e riordino",
        prompt="""Un magazzino parte con 18 unità di A e 12 di B. Il registro del giorno contiene:
- V1 vendita confermata di 6 A, presente due volte con lo stesso ID.
- V2 vendita confermata di 4 B.
- R1 reso accettato di 2 A. R2 reso di 1 B ancora in attesa.
- T1 uscita completata di 3 A. T2 trasferimento entrante di 5 B ancora in viaggio.
- I1 merce ricevuta, 7 A e 3 B.
A fine giornata ci sono prenotazioni attive per 5 A e 4 B. Riducono il disponibile, ma lasciano invariata la quantità fisica.
Si riordina solo se il disponibile è inferiore a 10, con l'obiettivo di riportarlo a 15. Riporta 0 quando non serve riordinare.
Ricostruisci i saldi, spiega quali movimenti hai escluso e riporta tutti e sei i valori come numeri interi.""",
        expected={"fisico_a": 18, "fisico_b": 11, "disponibile_a": 13, "disponibile_b": 7,
                  "riordino_a": 0, "riordino_b": 8},
        review="Controlla il trattamento del duplicato, dei due movimenti pendenti e delle prenotazioni.",
        max_new_tokens=768,
    ),
    Case(
        slug="biblioteca",
        title="Dossier per scegliere una nuova sala studio",
        prompt="""Scrivi una nota decisionale di 500–700 parole per il direttivo di una biblioteca. Usa solo questo dossier:
[D1] Budget una tantum di 12.000 euro. Apertura entro il giorno 30, con accessibilità operativa dall'apertura.
[D2] Sala A: 8.400 euro di lavori e 2.500 per l'accessibilità. Tutto disponibile al giorno 24. Aggiunge 60 posti.
[D3] Sala B: 9.000 euro di lavori e 1.800 per l'accessibilità. Sala pronta al giorno 20, ma accessibilità al giorno 36. Aggiunge 72 posti.
[D4] Sala C: 10.500 euro, accessibilità inclusa, operativa al giorno 28. Aggiunge 44 posti.
[D5] Il sondaggio è stato compilato da 80 utenti reclutati in sede, senza campione casuale. La richiesta più citata è avere più posti.
Raccomanda, fra le opzioni ammissibili, quella con più posti. Confronta tutte e tre, rendi conto del budget residuo e proponi un piano di avvio con indicatori per le prime quattro settimane.
Cita i riferimenti tra parentesi quadre e chiarisci il limite del sondaggio. Separa dati del dossier e proposte operative.
Nella scheda usa il codice A, B o C per proposta. Per ammissibili usa una lista di codici in ordine alfabetico.
Tutti gli altri valori devono riguardare l'opzione raccomandata.""",
        expected={"proposta": "A", "ammissibili": ["A", "C"], "costo_euro": 10900,
                  "residuo_euro": 1100, "giorno_apertura": 24, "posti": 60},
        review="Verifica che il testo spieghi perché B è esclusa, interpreti il sondaggio con cautela e proponga indicatori misurabili.",
        max_new_tokens=2560,
        word_range=(500, 700),
        references=("D1", "D2", "D3", "D4", "D5"),
    ),
    Case(
        slug="qualita",
        title="Indagine sui difetti e piano operativo",
        prompt="""Scrivi una relazione di 750–1.000 parole per responsabili operativi e di qualità. Usa solo i dati qui sotto.
[R1] Agosto, procedura precedente: 640 lavorazioni standard con 16 difetti; 160 lavorazioni complesse con 16 difetti.
[R2] Settembre, nuova procedura: 900 lavorazioni standard con 18 difetti; 100 lavorazioni complesse con 17 difetti.
[R3] Sono cambiati anche i fornitori e i turni. L'assegnazione non è stata randomizzata. Tutte le lavorazioni sono conteggiate.
[R4] La regola interna impone la pausa della nuova procedura per ogni segmento con oltre il 12% di difetti e almeno 80 casi nel mese. L'altro segmento rimane monitorato.
Calcola i tassi totali e per segmento dei due mesi. Ricalcola il tasso di settembre con i pesi dei segmenti di agosto e spiega perché le due letture aggregate differiscono. Distingui associazione e causalità.
Applica la regola interna. Progetta due settimane di verifica con raccolta dati, criterio di confronto e condizioni esplicite per riesaminare la pausa. Cita [R1]–[R4] nei passaggi pertinenti.
Nella scheda esprimi i tassi in percentuale come numeri (es. 4,5% si scrive 4.5). Usa un booleano JSON per attribuzione_causale e standard, complessi, entrambi o nessuno per segmento_in_pausa.""",
        expected={"agosto_totale": 4, "settembre_totale": 3.5, "agosto_standard": 2.5,
                  "agosto_complessi": 10, "settembre_standard": 2, "settembre_complessi": 17,
                  "settembre_pesi_agosto": 5, "attribuzione_causale": False, "segmento_in_pausa": "complessi"},
        review="Controlla se testo e scheda concordano. Valuta la spiegazione del mix, la cautela causale e la fattibilità del piano di verifica.",
        max_new_tokens=MAX_NEW_TOKENS,
        word_range=(750, 1000),
        references=("R1", "R2", "R3", "R4"),
    ),
)
