import os
import json
from mcp.server.fastmcp import FastMCP
import uvicorn
from loguru import logger
from src.shared.logger_setup import configure_logging
from neo4j import AsyncGraphDatabase
from src.shared.config import settings
from src.servers.indexer_mcp.ast_parser import parse_repository

mcp = FastMCP("indexer", host="0.0.0.0")
configure_logging("indexer")

# Neo4j connection string format
neo4j_uri = "bolt://neo4j:7687"
neo4j_user = settings.neo4j_auth.split("/")[0] if settings.neo4j_auth else "neo4j"
neo4j_pass = settings.neo4j_auth.split("/")[1] if settings.neo4j_auth and "/" in settings.neo4j_auth else "password"

driver = AsyncGraphDatabase.driver(neo4j_uri, auth=(neo4j_user, neo4j_pass))

@mcp.tool()
async def index_repository(repo_url: str) -> str:
    """
    Clones a git repository, parses its Python AST, and ingests its structure into the Neo4j knowledge graph.
    Returns a summary of the ingested nodes.
    """
    logger.info(f"Indexing repository: {repo_url}")
    data = parse_repository(repo_url)
    modules = data.get("modules", [])
    
    total_modules = 0
    total_classes = 0
    total_functions = 0
    
    # TODO: Incremental Indexing Node Lifecycle Management
    # Currently, if a node is updated in the Git diff, we use MERGE to safely overwrite / append properties 
    # without creating duplicates. However, if a function/class is DELETED or RENAMED in the diff, 
    # the old node will still exist in Neo4j.
    # Future Implementation:
    # 1. Track the `last_seen_head` commit hash on every Node property.
    # 2. For modified files, run a pre-query to DELETE existing AST nodes associated with that `file_path`.
    # 3. Then recreate the nodes using the parsed AST below.
    # 4. Periodically garbage collect nodes where `last_seen_head` is severely outdated.
    
    async with driver.session() as session:
        total_modules_count = len(modules)
        logger.info(f"Beginning Neo4j ingestion for {total_modules_count} modules...")
        
        for i, mod in enumerate(modules, 1):
            if i % 10 == 0 or i == total_modules_count:
                logger.info(f"Neo4j Ingestion progress: {i}/{total_modules_count} ({(i/total_modules_count)*100:.1f}%)")
                
            total_modules += 1
            mod_path = mod["file_path"]
            
            # Create Module Node
            await session.run(
                "MERGE (m:Module {name: $name})",
                name=mod_path
            )
            
            # Create Imports
            for imp in mod["imports"]:
                await session.run(
                    """
                    MERGE (m:Module {name: $mod_name})
                    MERGE (i:Import {name: $imp_name})
                    MERGE (m)-[:IMPORTS]->(i)
                    """,
                    mod_name=mod_path, imp_name=imp["name"]
                )
            
            # Create Classes and Methods
            for cls in mod["classes"]:
                total_classes += 1
                await session.run(
                    """
                    MERGE (m:Module {name: $mod_name})
                    MERGE (c:Class {name: $cls_name})
                    SET c.docstring = $docstring
                    SET c.file_path = $mod_name
                    MERGE (m)-[:CONTAINS]->(c)
                    """,
                    mod_name=mod_path, cls_name=cls["name"], docstring=cls.get("docstring") or ""
                )
                
                for base in cls.get("bases", []):
                    await session.run(
                        """
                        MERGE (c1:Class {name: $cls_name})
                        MERGE (c2:Class {name: $base_name})
                        MERGE (c1)-[:INHERITS_FROM]->(c2)
                        """,
                        cls_name=cls["name"], base_name=base
                    )
                
                for method in cls["methods"]:
                    total_functions += 1
                    await session.run(
                        """
                        MERGE (c:Class {name: $cls_name})
                        MERGE (f:Method {name: $method_name})
                        SET f.docstring = $docstring
                        SET f.file_path = $mod_name
                        MERGE (c)-[:CONTAINS]->(f)
                        """,
                        cls_name=cls["name"], method_name=method["name"], docstring=method.get("docstring") or "", mod_name=mod_path
                    )
            
            # Create standalone Functions
            for func in mod["functions"]:
                total_functions += 1
                await session.run(
                    """
                    MERGE (m:Module {name: $mod_name})
                    MERGE (f:Function {name: $func_name})
                    SET f.docstring = $docstring
                    SET f.file_path = $mod_name
                    MERGE (m)-[:CONTAINS]->(f)
                    """,
                    mod_name=mod_path, func_name=func["name"], docstring=func.get("docstring") or ""
                )

    return f"Successfully indexed {repo_url}. Created {total_modules} modules, {total_classes} classes, and {total_functions} functions/methods."

@mcp.tool()
async def update_node_profile(node_name: str, node_type: str, rich_profile: str) -> str:
    """
    Updates a specific node in Neo4j with a rich semantic profile (generated by Code Analyst JIT).
    """
    logger.info(f"Updating profile for {node_type} {node_name}")
    query = f"""
    MATCH (n:{node_type} {{name: $name}})
    SET n.rich_profile = $profile
    RETURN n.name AS name
    """
    async with driver.session() as session:
        result = await session.run(query, name=node_name, profile=rich_profile)
        records = await result.fetch(1)
        if records:
            return f"Successfully updated rich_profile for {node_name}."
        else:
            return f"Node {node_name} of type {node_type} not found."

app = mcp.sse_app()

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8003)
