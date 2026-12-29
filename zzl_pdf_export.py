"""PDF-Bericht zum aktuellen Lauf (fpdf2). Die Kernschriften können nur Latin-1; Sonderzeichen werden vorher ersetzt."""

from fpdf import FPDF

_ERSATZ = {
    "−": "-", "–": "-", "—": "-", "„": '"', "“": '"', "‚": "'", "‘": "'", "’": "'", "…": "...",
    " ": " ", " ": " ", "√": "Wurzel ", "→": "->", "≤": "<=", "≥": ">=", "**": "",
}


def latin1(text: str) -> str:
    """Text so ersetzen, dass die Kernschriften ihn darstellen können."""
    for alt, neu in _ERSATZ.items():
        text = text.replace(alt, neu)
    return text.encode("latin-1", "replace").decode("latin-1")


def bericht(einstellungen: list[tuple[str, str]], ergebnisse: list[tuple[str, str]], verdikte: list[str]) -> bytes:
    """Eine Seite: Einstellungen, Kennzahlen des Laufs und die Verdikte als Text."""
    pdf = FPDF()
    pdf.set_auto_page_break(True, margin=15)
    pdf.add_page()

    def zeile(text, stil="", groesse=10, hoehe=5.5):
        pdf.set_font("Helvetica", stil, groesse)
        pdf.multi_cell(0, hoehe, latin1(text), new_x="LMARGIN", new_y="NEXT")

    zeile("Wie viel darf man zusammenlegen?", "B", 16, 9)
    for titel, paare in (("Einstellungen", einstellungen), ("Ergebnis dieses Laufs", ergebnisse)):
        pdf.ln(3)
        zeile(titel, "B", 12, 7)
        for name, wert in paare:
            zeile(f"{name}: {wert}")
    pdf.ln(3)
    zeile("Einordnung", "B", 12, 7)
    for text in verdikte:
        zeile(text)
        pdf.ln(1)
    return bytes(pdf.output())
