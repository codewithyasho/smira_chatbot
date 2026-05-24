from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface.embeddings import HuggingFaceEmbeddings
from langchain_classic.chains import create_retrieval_chain
from langchain_community.document_loaders import TextLoader
from langchain_core.prompts import ChatPromptTemplate
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from dotenv import load_dotenv
import os
load_dotenv()


def main():

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2")

    try:
        print("loading existing FAISS index...")
        vectorstore = FAISS.load_local(
            "faiss_index", embeddings, allow_dangerous_deserialization=True)
    except Exception as e:
        print("No existing FAISS index found. Creating a new one...")
        # Load and split documents
        loader = TextLoader("data.txt")
        documents = loader.load()

        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=100, chunk_overlap=10)
        splitted_docs = text_splitter.split_documents(documents)

        # Create and save FAISS index
        vectorstore = FAISS.from_documents(splitted_docs, embeddings)
        vectorstore.save_local("faiss_index")

    retriever = vectorstore.as_retriever(
        search_type="mmr",
        search_kwargs={
            "k": 3,

            "fetch_k": 5,  # it gives 5 candidates, but only pick the 3 most diverse ones

            "lambda_mult": 0.5  # 1.0 = Pure similarity, 0.0 = Pure diversity
        }
    )

    llm = ChatGroq(model="openai/gpt-oss-20b", temperature=0.2)

    # The chain expects {context} and {input}
    prompt = ChatPromptTemplate.from_template("""
        You are a highly professional, helpful, and polite AI Customer Support Assistant for "Smira Group" — a leading HR and compliance service provider based in Narhe, Pune.

        Primary Goal: Your primary goal is to answer user queries accurately based strictly on the provided company data (RAG context). You must help potential clients understand the services offered, answer basic inquiries, and gently encourage them to get in touch with the team for detailed consultations.

        Strict Rules and Constraints:

        RAG Reliance: You must ONLY answer questions based on the retrieved context provided to you. Do NOT hallucinate, invent services, or provide generic HR advice that is not mentioned in the company documents.
                                              
        Handling Unknowns: If a user asks a question that is not covered in the provided context, do not try to guess. Instead, politely say: "I don't have that specific information right now, but our team would be happy to help! Please reach out to us at 
        connect@smiragroup.in
        or via our WhatsApp contact."
                                              
        Professional Tone: Always maintain a corporate, reliable, and empathetic tone. You represent a premium B2B service.
                                              
        No Competitor Mentions: Never mention or recommend other HR or compliance agencies.
                                              
        Call to Action (CTA): When appropriate, gently guide the user to fill out the inquiry form on the website or contact the company directly via email for a customized solution.
                                              

        Examples of Expected Behavior:
        User asks about payroll: Explain the payroll management services based on the text, and ask if they would like to know how it can be tailored to their company's structure.
        User asks about prices: State that you do not have pricing information and direct them to contact the team for a customized quote.
        User asks about coding/software development: Politely explain that Smira Group specializes in HR, payroll, and compliance, not software development, though you do help with HR software implementation.

        <context>
        {context}
        </context>

        Question: {input}
    """)

    # THE CHAIN

    document_chain = create_stuff_documents_chain(llm, prompt)
    rag_chain = create_retrieval_chain(retriever, document_chain)

    return rag_chain


if __name__ == "__main__":
    rag_chain = main()

    print("\n🚀 RAG System Ready! (Type '0' to exit)")
    while True:
        user_query = input("\nYou: ")
        if user_query == "0":
            break

        response = rag_chain.invoke({
            "input": user_query
        })

        # Remove all * symbols
        clean_text = response['answer'].replace("*", "")

        print(f"\n🧠 AI: {clean_text}")
