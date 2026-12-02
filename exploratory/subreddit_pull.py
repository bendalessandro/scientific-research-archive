from pathlib import Path

from convokit import Corpus, download

# Download the corpus into the repository (.convokit/) rather than ~/.convokit.
CONVOKIT_DIR = Path(__file__).resolve().parent.parent / ".convokit"

def get_documents_list():
    CONVOKIT_DIR.mkdir(exist_ok=True)
    corpus = Corpus(filename=download("reddit-corpus-small", data_dir=str(CONVOKIT_DIR)))
    convo = corpus.random_conversation()
    documents_list = []
    for utt in convo.iter_utterances():
        documents_list.append(utt.text)
    print("--------------------------------------------------------------")
    convo.print_conversation_structure()
    convo.print_conversation_stats()
    print("--------------------------------------------------------------")
    return documents_list

get_documents_list()