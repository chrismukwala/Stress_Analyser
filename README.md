# Stress Analyser

A Flask web application that analyses the prosodic stress patterns in poetry and lyrics. Paste any poem into the text box and the app highlights stressed syllables — **purple** for primary stress, **green** for secondary stress, and **grey** for words not found in the pronunciation dictionary.

## How It Works

The analysis pipeline has two stages:

1. **Sentence-level stress gating** — [spaCy](https://spacy.io/) with the `en_core_web_trf` transformer model (RoBERTa) assigns context-aware part-of-speech and dependency labels to every word in each line. Content words (nouns, main verbs, adjectives, adverbs) are treated as stressed; function words (articles, prepositions, auxiliary verbs, conjunctions, etc.) are treated as unstressed. This handles contextual cases such as emphatic "do" vs. auxiliary "do".

2. **Syllable-level stress mapping** — For each word identified as stressed, the [CMU Pronouncing Dictionary](http://www.speech.cs.cmu.edu/cgi-bin/cmudict) provides the phoneme string and stress digits (0 = unstressed, 1 = primary, 2 = secondary). [NLTK's SyllableTokenizer](https://www.nltk.org/api/nltk.tokenize.html) (Sonority Sequencing algorithm) splits the word text into syllables. The stress digits are then mapped onto the syllables and rendered as colour-coded HTML spans.

## Attributions

This project builds directly on the following open-source works:

| Project | Author | License | Use in this project |
|---|---|---|---|
| [pronouncing](https://github.com/aparrish/pronouncingpy) | [Allison Parrish](https://www.decontextualize.com/) | MIT | CMU dict interface — `phones_for_word()` and `stresses()` used to retrieve syllable stress patterns |
| [CMU Pronouncing Dictionary](http://www.speech.cs.cmu.edu/cgi-bin/cmudict) | Carnegie Mellon University | BSD-style | Source of all phoneme and stress data |
| [spaCy](https://spacy.io/) | Explosion AI | MIT | Transformer-based POS tagging and dependency parsing for sentence-level stress decisions |
| [en_core_web_trf](https://spacy.io/models/en#en_core_web_trf) | Explosion AI / HuggingFace | MIT | RoBERTa-based English language model providing context-aware linguistic analysis |
| [NLTK SyllableTokenizer](https://www.nltk.org/) | NLTK Project | Apache 2.0 | Sonority Sequencing syllabification for splitting word text into displayable syllables |
| [Metroscope](https://github.com/syvwlch/Metroscope) | Mathieu Glachant | MIT | Prior art — a Flask + pronouncingpy scansion web app that informed the architecture of this project |

## Installation

**Requirements:** Python 3.10+, NVIDIA GPU recommended (RTX series) for fast transformer inference.

```bash
# 1. Clone the repository
git clone https://github.com/chrismukwala/Stress_Analyser.git
cd Stress_Analyser

# 2. Install Python dependencies
pip install -r requirements.txt

# 3. Download the spaCy transformer model (~500 MB)
python -m spacy download en_core_web_trf

# 4. Run the app
python app.py
```

Then open **http://127.0.0.1:5000** in your browser.

## Usage

1. Paste a poem or song lyrics into the text area
2. Click **Analyse Stress**
3. The output renders the poem with syllable-level stress highlights:
   - **Purple** = primary stress
   - **Green** = secondary stress
   - **Grey** = word not found in CMU dictionary

## Project Structure

```
Stress_Analyser/
├── app.py                  # Flask routes
├── stress_analyzer.py      # Core analysis pipeline
├── templates/
│   └── index.html          # Frontend UI
├── pronouncing/            # aparrish/pronouncingpy library (cloned)
└── requirements.txt
```

## License

MIT
