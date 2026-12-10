"""
tp9_mcp_server.py - C.3 : expose deux outils du TP8 (Course_Search, Schedule_Checker) via un serveur MCP.
Installation : pip install mcp        Lancement : python tp9_mcp_server.py   (transport stdio)
ATTENTION : fichier fourni mais NON testé ici (la bibliothèque mcp n'était pas disponible) : à exécuter et à vérifier.
Test possible : npx @modelcontextprotocol/inspector python tp9_mcp_server.py
"""
from mcp.server.fastmcp import FastMCP

import tp8

mcp = FastMCP("tp8-tools")


@mcp.tool()
def course_search(name: str) -> dict:
    """Informations d'un cours (séances, heures par séance, niveau) à partir de son nom ('*' = liste des cours)."""
    return tp8.call_tool("Course_Search", {"name": name})


@mcp.tool()
def schedule_checker(day: str) -> dict:
    """Chevauchements horaires entre les cours d'une journée (ex. 'Monday' ou 'lundi')."""
    return tp8.call_tool("Schedule_Checker", {"day": day})


if __name__ == "__main__":
    mcp.run()
