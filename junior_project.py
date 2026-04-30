import os
import json
import pickle
import inflect
import nltk
import warnings

from collections import Counter
from nltk.corpus import stopwords, opinion_lexicon
from nltk.tokenize import treebank
from nltk.tokenize.punkt import PunktSentenceTokenizer, PunktLanguageVars
from dotenv import load_dotenv
from neo4j import GraphDatabase

warnings.filterwarnings("ignore")

print("STARTED")
print("Current working directory:", os.getcwd())
print("Files in this directory:", os.listdir())

nltk.download("punkt")
nltk.download("punkt_tab")
nltk.download("stopwords")
nltk.download("opinion_lexicon")
nltk.download("averaged_perceptron_tagger")
nltk.download("averaged_perceptron_tagger_eng")
nltk.download("wordnet")

load_dotenv(".env", override=True)

NEO4J_URI = os.getenv("NEO4J_URI")
NEO4J_USERNAME = os.getenv("NEO4J_USERNAME")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD")
NEO4J_DATABASE = os.getenv("NEO4J_DATABASE")

driver = None

try:
    driver = GraphDatabase.driver(
        NEO4J_URI,
        auth=(NEO4J_USERNAME, NEO4J_PASSWORD)
    )

    with driver.session(database=NEO4J_DATABASE) as session:
        session.run("RETURN 1")

    print("Neo4j connected successfully!")

except Exception as e:
    print("Neo4j connection failed:", e)
    print("The rest of the code will still run without the knowledge graph.")


def run_query(query, params=None):
    if driver is None:
        return

    with driver.session(database=NEO4J_DATABASE) as session:
        session.run(query, params or {})


with open("reviews1_1000_data.txt", "r", encoding="utf8") as f:
    file_data = json.load(f)

print("File loaded successfully!")
print(file_data[0][0])


class ReviewLangVars(PunktLanguageVars):
    sent_end_chars = (".", "?", "!", "pros:", "cons:")


reviews_final_str = ""

for r in file_data:
    for s in r:
        text = str(s["review_text"]).strip()
        if not text.endswith((".", "!", "?")):
            text += "."
        reviews_final_str += " " + text

sent_tokenizer1 = PunktSentenceTokenizer(lang_vars=ReviewLangVars())
sent_fullreview = sent_tokenizer1.tokenize(reviews_final_str)

stopwords_list = stopwords.words("english")
stemmer = nltk.stem.porter.PorterStemmer()


def stem(word):
    word = word.lower()
    word = word.replace("'", "").replace('"', "").replace(".", "")
    return stemmer.stem(word)


def acceptable_word(word):
    return bool((2 <= len(word) <= 40) and word.lower() not in stopwords_list and word.isalpha())


def is_noun(tag):
    return tag in ["NN", "NNS", "NNP", "NNPS"]


revset = []
all_features = []

for line in sent_fullreview:
    words = nltk.word_tokenize(line)
    nouns = [word for (word, pos) in nltk.pos_tag(words) if is_noun(pos)]

    tempset = []
    for word in nouns:
        if acceptable_word(word):
            w = stem(word)
            tempset.append(w)
            all_features.append(w)

    if len(tempset) > 0:
        revset.append(tempset)

print("\nIntermediate extracted feature sets:")
print(revset[:10])

feature_counter = Counter(all_features)
items = [((word,), count / len(all_features)) for word, count in feature_counter.most_common(10)]

print("\nTop raw extracted features:")
for item, support in items:
    print(item, "support:", round(support, 3))


def custom_liu_hu_lexicon(sentence):
    tokenizer = treebank.TreebankWordTokenizer()
    pos_words = 0
    neg_words = 0
    tokenized_sent = [word.lower() for word in tokenizer.tokenize(sentence)]

    is_negation = False
    negation_words = ["no", "not", "never", "none", "hardly", "rarely", "scarcely"]

    for word in tokenized_sent:
        if word in opinion_lexicon.positive():
            pos_words += 1
        elif word in opinion_lexicon.negative():
            neg_words += 1

        if word in negation_words:
            is_negation = True

    if pos_words > neg_words and is_negation:
        return "neg"
    elif pos_words > neg_words:
        return "pos"
    elif pos_words < neg_words and is_negation:
        return "pos"
    elif pos_words < neg_words:
        return "neg"
    else:
        return "neutral"


neutral_review = []
positive_review = []
negative_review = []

for sentence in sent_fullreview:
    x = custom_liu_hu_lexicon(sentence)
    if x == "pos":
        positive_review.append(sentence)
    elif x == "neg":
        negative_review.append(sentence)
    else:
        neutral_review.append(sentence)

with open("all_pos_rating_op5.txt", "wb") as fp:
    pickle.dump(positive_review, fp)

with open("all_neg_rating_op5.txt", "wb") as fp:
    pickle.dump(negative_review, fp)

with open("all_neutral_rating_op5.txt", "wb") as fp:
    pickle.dump(neutral_review, fp)

with open("all_pos_rating_op5.txt", "rb") as fp:
    pos_sentences = pickle.load(fp)

with open("all_neg_rating_op5.txt", "rb") as fp:
    neg_sentences = pickle.load(fp)

with open("all_neutral_rating_op5.txt", "rb") as fp:
    neutral_sentences = pickle.load(fp)

lem = nltk.WordNetLemmatizer()
stemmer2 = nltk.stem.porter.PorterStemmer()
lem_word_mapping = {}

gram = r"""
        P1:{<JJ><NN|NNS>}
        P2:{<JJ><NN|NNS><NN|NNS>}
        P3:{<RB|RBR|RBS><JJ>}
        P4:{<RB|RBR|RBS><JJ|RB|RBR|RBS><NN|NNS>}
        P5:{<RB|RBR|RBS><VBN|VBD>}
        P6:{<RB|RBR|RBS><RB|RBR|RBS><JJ>}
        P7:{<VBN|VBD><NN|NNS>}
        P8:{<VBN|VBD><RB|RBR|RBS>}
    """


def normalise(word):
    word = word.lower()
    word1 = stemmer2.stem(word)
    word1 = lem.lemmatize(word1)
    if word != word1:
        lem_word_mapping[word1] = word
    return word1


def leaves(tree):
    for subtree in tree.subtrees(filter=lambda t: t.label() in ["P1", "P2", "P3", "P4", "P5", "P6", "P7", "P8"]):
        yield subtree.leaves()


def get_t_norm(tree):
    for leaf in leaves(tree):
        term = [normalise(w) for w, t in leaf if acceptable_word(w)]
        yield term


def normalize_phrase(phrase):
    phrase = phrase.lower()

    phrase = phrase.replace("good", "great")
    phrase = phrase.replace("wonderful", "great")
    phrase = phrase.replace("awesome", "great")
    phrase = phrase.replace("awesom", "great")
    phrase = phrase.replace("excellent", "great")
    phrase = phrase.replace("fantastic", "great")
    phrase = phrase.replace("nice", "great")

    phrase = phrase.replace("battery life", "battery")
    phrase = phrase.replace("camera quality", "camera")
    phrase = phrase.replace("image quality", "camera")
    phrase = phrase.replace("sound quality", "sound")
    phrase = phrase.replace("build quality", "build")
    phrase = phrase.replace("picture quality", "picture")

    return phrase.strip()


def extract_opinion_phrases(sentences):
    output = []

    for sent in sentences:
        tokens = nltk.word_tokenize(sent.lower())
        tagged = nltk.pos_tag(tokens)
        chunk = nltk.RegexpParser(gram)
        tr = chunk.parse(tagged)

        found_phrase = False

        for ter in get_t_norm(tr):
            if len(ter) > 1:
                phrase = " ".join(ter)
                phrase = normalize_phrase(phrase)
                output.append(phrase)
                found_phrase = True

        if not found_phrase:
            for i in range(len(tokens) - 1):
                w1 = tokens[i]
                w2 = tokens[i + 1]

                if not w1.isalpha() or not w2.isalpha():
                    continue

                if w1 in opinion_lexicon.positive() or w1 in opinion_lexicon.negative():
                    if acceptable_word(w2):
                        phrase = normalize_phrase(w1 + " " + w2)
                        output.append(phrase)

    return output


ExtractedWords_pos = extract_opinion_phrases(pos_sentences)
ExtractedWords_neg = extract_opinion_phrases(neg_sentences)

freqdist_pos = Counter(ExtractedWords_pos)
freqdist_neg = Counter(ExtractedWords_neg)

mc_pos = freqdist_pos.most_common(10)
mc_neg = freqdist_neg.most_common(10)

p = inflect.engine()


def replacewords(mc):
    newmc = []

    for phrase, freq in mc:
        newword = ""

        for b in phrase.split():
            found = False
            for x in lem_word_mapping:
                if b == x:
                    found = True
                    sing = lem_word_mapping[x] if p.singular_noun(lem_word_mapping[x]) is False else p.singular_noun(lem_word_mapping[x])
                    if newword == "":
                        newword = sing
                    else:
                        newword += " " + sing

            if not found:
                if newword == "":
                    newword = b
                else:
                    newword += " " + b

        newmc.append((newword, freq))

    return newmc


final_pos = replacewords(mc_pos)
final_neg = replacewords(mc_neg)

positive_words = []
negative_words = []

for sent in pos_sentences:
    for w in nltk.word_tokenize(sent.lower()):
        if w in opinion_lexicon.positive():
            if w in ["good", "wonderful", "awesome", "awesom", "excellent", "fantastic", "nice"]:
                positive_words.append("great")
            else:
                positive_words.append(w)

for sent in neg_sentences:
    for w in nltk.word_tokenize(sent.lower()):
        if w in opinion_lexicon.negative():
            negative_words.append(w)

pos_word_freq = Counter(positive_words).most_common(10)
neg_word_freq = Counter(negative_words).most_common(10)


def extract_features_from_sentence(sentence):
    words = nltk.word_tokenize(sentence)
    nouns = [word for (word, pos) in nltk.pos_tag(words) if is_noun(pos)]

    features = []
    for word in nouns:
        if acceptable_word(word):
            features.append(stem(word))

    return list(set(features))


def extract_opinion_phrases_from_sentence(sentence):
    phrases = extract_opinion_phrases([sentence])

    if len(phrases) == 0:
        tokens = nltk.word_tokenize(sentence.lower())
        for word in tokens:
            if word in opinion_lexicon.positive() or word in opinion_lexicon.negative():
                phrases.append(word)

    return list(set(phrases))


if driver is not None:
    try:
        run_query("MATCH (n) DETACH DELETE n")
        print("Old graph data cleared.")

        for item, support in items:
            feature = item[0]
            run_query(
                """
                MERGE (f:Feature {name: $feature})
                SET f.support = $support
                """,
                {
                    "feature": feature,
                    "support": float(round(support, 3))
                }
            )

        for phrase, freq in final_pos:
            run_query(
                """
                MERGE (o:Opinion {text: $phrase, sentiment: 'positive'})
                SET o.frequency = $freq
                """,
                {
                    "phrase": phrase,
                    "freq": int(freq)
                }
            )

        for phrase, freq in final_neg:
            run_query(
                """
                MERGE (o:Opinion {text: $phrase, sentiment: 'negative'})
                SET o.frequency = $freq
                """,
                {
                    "phrase": phrase,
                    "freq": int(freq)
                }
            )

        for sentence in pos_sentences:
            sent_features = extract_features_from_sentence(sentence)
            sent_opinions = extract_opinion_phrases_from_sentence(sentence)

            if len(sent_features) == 0 or len(sent_opinions) == 0:
                continue

            run_query(
                """
                MERGE (s:Sentence {text: $sentence})
                SET s.sentiment = 'positive'
                """,
                {"sentence": sentence}
            )

            for feature in sent_features:
                run_query(
                    """
                    MERGE (f:Feature {name: $feature})
                    MERGE (s:Sentence {text: $sentence})
                    SET s.sentiment = 'positive'
                    MERGE (s)-[:MENTIONS]->(f)
                    """,
                    {
                        "sentence": sentence,
                        "feature": feature
                    }
                )

            for phrase in sent_opinions:
                run_query(
                    """
                    MERGE (o:Opinion {text: $phrase, sentiment: 'positive'})
                    MERGE (s:Sentence {text: $sentence})
                    SET s.sentiment = 'positive'
                    MERGE (s)-[:EXPRESSES]->(o)
                    """,
                    {
                        "sentence": sentence,
                        "phrase": phrase
                    }
                )

            for feature in sent_features:
                for phrase in sent_opinions:
                    run_query(
                        """
                        MERGE (f:Feature {name: $feature})
                        MERGE (o:Opinion {text: $phrase, sentiment: 'positive'})
                        MERGE (f)-[:HAS_POS_OPINION]->(o)
                        """,
                        {
                            "feature": feature,
                            "phrase": phrase
                        }
                    )

        for sentence in neg_sentences:
            sent_features = extract_features_from_sentence(sentence)
            sent_opinions = extract_opinion_phrases_from_sentence(sentence)

            if len(sent_features) == 0:
                continue

            if len(sent_opinions) == 0:
                sent_opinions = []
                for w in nltk.word_tokenize(sentence.lower()):
                    if w in opinion_lexicon.negative():
                        sent_opinions.append(w)

            if len(sent_opinions) == 0:
                continue

            run_query(
                """
                MERGE (s:Sentence {text: $sentence})
                SET s.sentiment = 'negative'
                """,
                {"sentence": sentence}
            )

            for feature in sent_features:
                run_query(
                    """
                    MERGE (f:Feature {name: $feature})
                    MERGE (s:Sentence {text: $sentence})
                    SET s.sentiment = 'negative'
                    MERGE (s)-[:MENTIONS]->(f)
                    """,
                    {
                        "sentence": sentence,
                        "feature": feature
                    }
                )

            for phrase in sent_opinions:
                run_query(
                    """
                    MERGE (o:Opinion {text: $phrase, sentiment: 'negative'})
                    MERGE (s:Sentence {text: $sentence})
                    SET s.sentiment = 'negative'
                    MERGE (s)-[:EXPRESSES]->(o)
                    """,
                    {
                        "sentence": sentence,
                        "phrase": phrase
                    }
                )

            for feature in sent_features:
                for phrase in sent_opinions:
                    run_query(
                        """
                        MERGE (f:Feature {name: $feature})
                        MERGE (o:Opinion {text: $phrase, sentiment: 'negative'})
                        MERGE (f)-[:HAS_NEG_OPINION]->(o)
                        """,
                        {
                            "feature": feature,
                            "phrase": phrase
                        }
                    )

        print("Knowledge graph created successfully!")

    except Exception as e:
        print("Error while building knowledge graph:", e)

print("\n================ RESULTS ================\n")

print("Top Product Features:")
for item, support in items:
    print(item, "support:", round(support, 3))

print("\nTop Positive Opinion Phrases:")
if len(final_pos) == 0:
    print("No positive opinion phrases found")
else:
    for phrase, freq in final_pos:
        print(phrase, "frequency:", freq)

print("\nTop Negative Opinion Phrases:")
if len(final_neg) == 0:
    print("No negative opinion phrases found")
else:
    for phrase, freq in final_neg:
        print(phrase, "frequency:", freq)

print("\nTop Positive Opinion Words:")
if len(pos_word_freq) == 0:
    print("No positive opinion words found")
else:
    for word, freq in pos_word_freq:
        print(word, "frequency:", freq)

print("\nTop Negative Opinion Words:")
if len(neg_word_freq) == 0:
    print("No negative opinion words found")
else:
    for word, freq in neg_word_freq:
        print(word, "frequency:", freq)

print("\nExample Positive Sentences:")
if len(pos_sentences) == 0:
    print("No positive sentences found")
else:
    for s in pos_sentences[:5]:
        print("-", s)

print("\nExample Negative Sentences:")
if len(neg_sentences) == 0:
    print("No negative sentences found")
else:
    for s in neg_sentences[:5]:
        print("-", s)

print("\nExample Neutral Sentences:")
if len(neutral_sentences) == 0:
    print("No neutral sentences found")
else:
    for s in neutral_sentences[:5]:
        print("-", s)

print("\n=========================================\n")
print("FINISHED")

if driver is not None:
    driver.close()