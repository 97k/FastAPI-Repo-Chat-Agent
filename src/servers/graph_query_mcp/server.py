import os
import json
from mcp.server.fastmcp import FastMCP
import uvicorn
from loguru import logger
from neo4j import AsyncGraphDatabase
from src.shared.logger_setup import configure_logging
from src.shared.config import settings

configure_logging("graph_query")

mcp = FastMCP("graph_query", host="0.0.0.0")

# Neo4j connection
neo4j_uri = "bolt://neo4j:7687"
neo4j_user = settings.neo4j_auth.split("/")[0] if settings.neo4j_auth else "neo4j"
neo4j_pass = settings.neo4j_auth.split("/")[1] if settings.neo4j_auth and "/" in settings.neo4j_auth else "password"

driver = AsyncGraphDatabase.driver(neo4j_uri, auth=(neo4j_user, neo4j_pass))

@mcp.tool()
async def execute_cypher(query: str) -> str:
    """Execute a raw Cypher query against the Neo4j AST graph."""
    logger.info(f"Tool executed: execute_cypher | Args: query={query}")
    try:
        async with driver.session() as session:
            result = await session.run(query)
            records = await result.fetch(100) # limit to 100 to avoid giant responses
            data = [dict(record) for record in records]
            logger.info(f"Tool finished: execute_cypher | Results count: {len(data)}")
            return json.dumps(data, indent=2, default=str)
    except Exception as e:
        logger.error(f"Cypher error: {e}")
        return f"Error: {str(e)}"

@mcp.tool()
async def find_entity(name: str, entity_type: str = "Function") -> str:
    """Find an entity (Class, Function, Module) by its exact name."""
    logger.info(f"Finding entity {name} of type {entity_type}")
    query = f"""
    MATCH (n:{entity_type} {{name: $name}})
    RETURN n
    """
    try:
        async with driver.session() as session:
            result = await session.run(query, name=name)
            records = await result.fetch(10)
            data = [dict(record) for record in records]
            return json.dumps(data, indent=2, default=str)
    except Exception as e:
        return f"Error: {str(e)}"

@mcp.tool()
async def get_dependencies(entity_name: str, entity_type: str = "Function") -> str:
    """Find what an entity depends on or calls."""
    logger.info(f"Getting dependencies for {entity_name}")
    query = f"""
    MATCH (n:{entity_type} {{name: $name}})-[r:CALLS|IMPORTS|DEPENDS_ON|INHERITS_FROM]->(target)
    RETURN type(r) AS relationship, labels(target)[0] AS target_type, target.name AS target_name
    """
    try:
        async with driver.session() as session:
            result = await session.run(query, name=entity_name)
            records = await result.fetch(50)
            data = [dict(record) for record in records]
            return json.dumps(data, indent=2, default=str)
    except Exception as e:
        return f"Error: {str(e)}"

@mcp.tool()
async def trace_imports(entity_name: str) -> str:
    """Find the import chain for an entity. Where does it come from?"""
    logger.info(f"Tracing imports for {entity_name}")
    query = f"""
    MATCH (n)-[r:IMPORTS]->(i {{name: $name}})
    RETURN labels(n)[0] AS source_type, n.name AS source_name, i.name AS imported_entity
    """
    try:
        async with driver.session() as session:
            result = await session.run(query, name=entity_name)
            records = await result.fetch(50)
            data = [dict(record) for record in records]
            return json.dumps(data, indent=2, default=str)
    except Exception as e:
        return f"Error: {str(e)}"

@mcp.tool()
async def find_related(entity_name: str, entity_type: str = "Function") -> str:
    """Find sibling functions or classes in the same module as the given entity."""
    logger.info(f"Finding related entities for {entity_type} {entity_name}")
    query = f"""
    MATCH (n:{entity_type} {{name: $name}})<-[:CONTAINS]-(m:Module)-[:CONTAINS]->(sibling)
    WHERE sibling.name <> $name
    RETURN labels(sibling)[0] AS type, sibling.name AS name
    """
    try:
        async with driver.session() as session:
            result = await session.run(query, name=entity_name)
            records = await result.fetch(50)
            data = [dict(record) for record in records]
            return json.dumps(data, indent=2, default=str)
    except Exception as e:
        return f"Error: {str(e)}"

app = mcp.sse_app()

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8001)
