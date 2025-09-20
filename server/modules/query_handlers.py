from logger import logger

def query_chain(chain, user_input:str):
    try:
        logger.debug(f"Running chain for input: {user_input}")
        results = chain({"query": user_input})
        response = {
            "response": results["result"],
            "sources": [doc.metadata.get("sources","") for doc in results["source_documents"]]
        }
        logger.debug(f"Chain response: {response}")
        return response
    except Exception as e:
        logger.exception("Error during query chain ")
        raise