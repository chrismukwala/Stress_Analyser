import re
import pronouncing
import spacy
from nltk.tokenize import SyllableTokenizer

# Prefer GPU if cupy is available (RTX 4080 will accelerate inference)
try:
    spacy.prefer_gpu()
except Exception:
    pass

# Transformer-based model: uses RoBERTa for context-aware POS/dependency tagging
nlp = spacy.load("en_core_web_trf")

# NLTK sonority-sequencing syllabifier: linguistically motivated syllable splits
sst = SyllableTokenizer()

# Universal POS tags that carry lexical stress in English prosody.
# AUX, DET, ADP, CCONJ, SCONJ, PART, PRON are function word categories
# and are treated as unstressed unless context overrides.
_CONTENT_POS = {'NOUN', 'PROPN', 'VERB', 'ADJ', 'ADV', 'NUM', 'INTJ'}


def is_word_stressed(token):
    """Return True if the token is prosodically stressed in its sentence context.

    Uses spaCy's transformer-based POS and dependency labels:
    - Content words (nouns, main verbs, adjectives, adverbs) → stressed
    - Auxiliary verbs (dep_ == 'aux'/'auxpass') → unstressed even if pos_=VERB
    - Function words (determiners, prepositions, conjunctions, etc.) → unstressed
    """
    if token.pos_ not in _CONTENT_POS:
        return False
    # Main-verb 'do'/'have'/'be' can appear as VERB but auxiliary in context
    if token.pos_ == 'VERB' and token.dep_ in {'aux', 'auxpass'}:
        return False
    return True


def split_syllables(word):
    """Split a word into syllables using NLTK's SonoritySequencing algorithm.

    SonoritySequencing models phonological syllable boundaries based on
    consonant/vowel sonority peaks, giving more linguistically accurate
    splits than typographic hyphenation.
    """
    syllables = sst.tokenize(word)
    return syllables if syllables else [word]


def analyze_stressed_word(word):
    """Map CMU dict stress digits to the syllables of a stressed word.

    Returns a list of (text, stress_type) tuples where stress_type is one of:
        'primary'    - primary stress (CMU digit 1)
        'secondary'  - secondary stress (CMU digit 2)
        'unstressed' - no stress (CMU digit 0)
        'unknown'    - word not found in CMU dict
    """
    clean = re.sub(r"[^a-zA-Z]", "", word)
    if not clean:
        return [(word, 'unstressed')]

    phones_list = pronouncing.phones_for_word(clean.lower())
    if not phones_list:
        return [(word, 'unknown')]

    phones = phones_list[0]
    stress_str = pronouncing.stresses(phones)

    if not stress_str:
        return [(word, 'unstressed')]

    syllables = split_syllables(clean)

    # Ideal case: NLTK syllable count matches CMU stress digit count
    if len(syllables) == len(stress_str):
        result = []
        for syl, s in zip(syllables, stress_str):
            if s == '1':
                result.append((syl, 'primary'))
            elif s == '2':
                result.append((syl, 'secondary'))
            else:
                result.append((syl, 'unstressed'))
        return result

    # Fallback: counts don't match — highlight whole word by dominant stress
    max_stress = max(stress_str)
    if max_stress == '1':
        return [(clean, 'primary')]
    elif max_stress == '2':
        return [(clean, 'secondary')]
    return [(clean, 'unstressed')]


def wrap_span(text, stress_type):
    """Wrap text in an HTML span with the appropriate stress CSS class."""
    text = text.replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')
    if stress_type == 'primary':
        return f'<span class="stress-primary">{text}</span>'
    elif stress_type == 'secondary':
        return f'<span class="stress-secondary">{text}</span>'
    elif stress_type == 'unknown':
        return f'<span class="unknown">{text}</span>'
    return text


def escape_html(text):
    return text.replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')


def analyze_poem(text):
    """Analyze a poem and return HTML with stressed syllables highlighted.

    Pipeline:
      1. spaCy trf model assigns context-aware POS + dependency labels per line
      2. is_word_stressed() gates whether a word is highlighted at all
      3. analyze_stressed_word() uses CMU dict + NLTK syllabifier to find
         which syllable(s) to highlight and with what strength

    :param text: raw poem text (newlines preserved)
    :returns: HTML string with <span> highlighted syllables and <p> line wrapping
    """
    lines = text.split('\n')
    html_lines = []

    for line in lines:
        if not line.strip():
            html_lines.append('<br>')
            continue

        doc = nlp(line)
        html_parts = []

        for token in doc:
            word = token.text
            ws = token.whitespace_

            if token.pos_ in {'PUNCT', 'SPACE', 'SYM'} or not token.is_alpha:
                # Punctuation, symbols, numbers: pass through plain
                html_parts.append(escape_html(word))
            elif is_word_stressed(token):
                for text_part, stress_type in analyze_stressed_word(word):
                    html_parts.append(wrap_span(text_part, stress_type))
            else:
                html_parts.append(escape_html(word))

            if ws:
                html_parts.append(ws)

        html_lines.append('<p class="poem-line">' + ''.join(html_parts) + '</p>')

    return '\n'.join(html_lines)
