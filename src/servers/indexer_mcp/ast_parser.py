import ast
import os
import shutil
import tempfile
from typing import List, Dict, Any
from git import Repo
from loguru import logger

class ASTExtractor(ast.NodeVisitor):
    def __init__(self, file_path: str):
        self.file_path = file_path
        self.classes = []
        self.functions = []
        self.imports = []
        self.current_class = None

    def visit_Import(self, node):
        for alias in node.names:
            self.imports.append({"name": alias.name, "type": "import"})
        self.generic_visit(node)

    def visit_ImportFrom(self, node):
        module = node.module or ""
        for alias in node.names:
            self.imports.append({"name": f"{module}.{alias.name}", "type": "import_from"})
        self.generic_visit(node)

    def visit_ClassDef(self, node):
        class_info = {
            "name": node.name,
            "docstring": ast.get_docstring(node),
            "methods": [],
            "bases": [b.id for b in node.bases if isinstance(b, ast.Name)]
        }
        self.classes.append(class_info)
        
        # Keep track of current class to append methods
        prev_class = self.current_class
        self.current_class = class_info
        
        self.generic_visit(node)
        
        self.current_class = prev_class

    def visit_FunctionDef(self, node):
        func_info = {
            "name": node.name,
            "docstring": ast.get_docstring(node),
            "args": [arg.arg for arg in node.args.args],
            "decorators": [d.id for d in node.decorator_list if isinstance(d, ast.Name)],
            "type": "method" if self.current_class else "function"
        }
        
        if self.current_class:
            self.current_class["methods"].append(func_info)
        else:
            self.functions.append(func_info)
            
        self.generic_visit(node)

    def visit_AsyncFunctionDef(self, node):
        # Treat async functions identically for our graph
        self.visit_FunctionDef(node)

def parse_repository(repo_url: str) -> Dict[str, Any]:
    """Clones a repository and parses its AST using a persistent volume."""
    target_dir = "/repo_data/fastapi"
    logger.info(f"Cloning/Updating {repo_url} into {target_dir}")
    
    try:
        # Clone or Pull repo
        if os.path.exists(target_dir):
            repo = Repo(target_dir)
            repo.remotes.origin.pull()
        else:
            repo = Repo.clone_from(repo_url, target_dir)
        
        modules = []
        files_to_parse = []
        head_file = "/repo_data/last_index_head.txt"
        
        if os.path.exists(head_file):
            with open(head_file, "r") as f:
                last_head = f.read().strip()
                
            logger.info(f"Incremental indexing from {last_head} to HEAD")
            try:
                diff_files = repo.git.diff(last_head, 'HEAD', name_only=True).split('\n')
                files_to_parse = [f for f in diff_files if f and f.endswith('.py') and os.path.exists(os.path.join(target_dir, f))]
                if not files_to_parse:
                    logger.info("No Python files changed.")
            except Exception as e:
                logger.warning(f"Git diff failed (history might be truncated), falling back to full index: {e}")
                for root, _, files in os.walk(target_dir):
                    for file in files:
                        if file.endswith(".py"):
                            files_to_parse.append(os.path.relpath(os.path.join(root, file), target_dir))
        else:
            logger.info("Full indexing...")
            for root, _, files in os.walk(target_dir):
                for file in files:
                    if file.endswith(".py"):
                        files_to_parse.append(os.path.relpath(os.path.join(root, file), target_dir))
                        
        total_files = len(files_to_parse)
        logger.info(f"Found {total_files} Python files to parse.")
        
        for i, rel_path in enumerate(files_to_parse, 1):
            if i % 10 == 0 or i == total_files:
                logger.info(f"Parsing AST progress: {i}/{total_files} ({(i/total_files)*100:.1f}%) - {rel_path}")
                
            full_path = os.path.join(target_dir, rel_path)
            try:
                with open(full_path, "r", encoding="utf-8") as f:
                    source = f.read()
                    
                tree = ast.parse(source)
                extractor = ASTExtractor(rel_path)
                extractor.visit(tree)
                
                modules.append({
                    "file_path": rel_path,
                    "classes": extractor.classes,
                    "functions": extractor.functions,
                    "imports": extractor.imports
                })
            except SyntaxError as e:
                logger.warning(f"Syntax error in {rel_path}: {e}")
            except Exception as e:
                logger.warning(f"Failed to parse {rel_path}: {e}")
                
        # Update head
        new_head = repo.head.commit.hexsha
        with open(head_file, "w") as f:
            f.write(new_head)
            
        return {"repo_url": repo_url, "modules": modules}
    except Exception as e:
        logger.error(f"Error parsing repository: {e}")
        return {"repo_url": repo_url, "modules": [], "error": str(e)}
