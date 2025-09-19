from langchain.text_splitter import RecursiveCharacterTextSplitter

def get_text_splitter(chunk_size=1500, overlap=200, separators=None, documents=None):
    if separators is None:
        separators = ["\n\n", ".", " ", ""]
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=overlap,
        separators=separators
    )
    return text_splitter.split_documents(documents)