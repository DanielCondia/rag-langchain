import re


def clean_page_text(text: str) -> str:
    """
    Limpia el texto extraído de una página PDF antes de indexarlo.

    Pasos aplicados en orden:
    1. Reconstruir palabras partidas con guión al final de línea.
    2. Eliminar líneas que son solo números de página o patrones similares.
    3. Normalizar múltiples saltos de línea consecutivos a dos saltos.
    4. Eliminar espacios múltiples consecutivos.
    5. Strip de cada línea individual.
    6. Strip global del texto resultante.

    Args:
        text: Texto crudo extraído por PyPDFLoader.

    Returns:
        Texto limpio, o string vacío si el input es None o vacío.
    """
    if not text:
        return ""

    # 1. Reconstruir palabras partidas con guión al final de línea
    #    Ej: "trata-\nmiento" → "tratamiento"
    text = re.sub(r'-\n', '', text)

    # 2. Eliminar líneas que son solo números de página
    #    Patrones: "42", "Pág. 42", "Página 42 de 100", "42 / 100"
    page_pattern = re.compile(
        r'^\s*('
        r'\d+'                          # solo dígitos
        r'|Pág\.\s*\d+'                 # Pág. N
        r'|Página\s+\d+\s+de\s+\d+'    # Página N de M
        r'|\d+\s*/\s*\d+'              # N / M
        r')\s*$',
        re.IGNORECASE | re.MULTILINE
    )
    text = page_pattern.sub('', text)

    # 3. Normalizar múltiples saltos de línea consecutivos (más de 2) a dos saltos
    text = re.sub(r'\n{3,}', '\n\n', text)

    # 4. Eliminar espacios múltiples consecutivos
    text = re.sub(r' {2,}', ' ', text)

    # 5. Strip de cada línea individual
    lines = [line.strip() for line in text.splitlines()]
    text = '\n'.join(lines)

    # 6. Strip global
    return text.strip()
