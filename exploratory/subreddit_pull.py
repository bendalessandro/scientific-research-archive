from convokit import Corpus, download
def get_documents_list():
    corpus = Corpus(filename=download("reddit-corpus-small"))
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