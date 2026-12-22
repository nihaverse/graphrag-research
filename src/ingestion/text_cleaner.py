import re
import unicodedata


class TextCleaner:
    """Clean extracted PDF text without removing meaningful content."""

    @staticmethod
    def clean(text: str) -> str:
        if not text:
            return ""

        # Normalize Unicode characters.
        text = unicodedata.normalize("NFKC", text)

        # Remove null and control characters, preserving newlines and tabs.
        text = "".join(
            char
            for char in text
            if char in "\n\t" or unicodedata.category(char) != "Cc"
        )

        # Normalize line endings.
        text = text.replace("\r\n", "\n").replace("\r", "\n")

        # Remove excessive horizontal whitespace.
        text = re.sub(r"[^\S\n]+", " ", text)

        # Remove spaces around newlines.
        text = re.sub(r" *\n *", "\n", text)

        # Collapse excessive blank lines.
        text = re.sub(r"\n{3,}", "\n\n", text)

        return text.strip()
