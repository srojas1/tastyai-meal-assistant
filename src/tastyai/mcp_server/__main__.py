from tastyai.data.vectorstore import get_embedder
from tastyai.mcp_server.recipes_server import mcp

if __name__ == "__main__":
    get_embedder()  # load (and on first run download) the embedding model before the first query
    mcp.run(transport="stdio")
