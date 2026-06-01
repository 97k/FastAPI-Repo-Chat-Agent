from typing import List, Dict, Any, TypedDict
from pydantic import BaseModel, Field, model_validator


class TaskStep(BaseModel):
    task_id: str = Field(
        ...,
        description="Unique identifier for the task, e.g., 'task_1', 'task_2'."
    )
    target_agent: str = Field(
        ...,
        description="The target agent namespace to execute the task: 'graph_query' or 'code_analyst'."
    )
    instruction: str = Field(
        ...,
        description="Detailed, isolated prompt explaining exactly what this agent should analyze or query. No history details unless required."
    )
    depends_on: List[str] = Field(
        default_factory=list,
        description="List of task_ids that this task depends on. This task will not start until those dependencies complete."
    )


class ExecutionPlan(BaseModel):
    tasks: List[TaskStep] = Field(
        ...,
        description="A list of task steps defining the execution DAG."
    )

    @model_validator(mode="after")
    def validate_dag(self) -> "ExecutionPlan":
        # Check for cycles and invalid dependencies
        task_ids = {t.task_id for t in self.tasks}
        
        # 1. Check for missing dependencies
        for t in self.tasks:
            for dep in t.depends_on:
                if dep not in task_ids:
                    raise ValueError(f"Task '{t.task_id}' depends on missing task '{dep}'")
        
        # 2. Cycle detection (DFS)
        visited = {}  # task_id -> state (0=unvisited, 1=visiting, 2=visited)
        adj = {t.task_id: t.depends_on for t in self.tasks}
        
        def dfs(task_id: str):
            visited[task_id] = 1  # visiting
            for dep in adj.get(task_id, []):
                if visited.get(dep, 0) == 1:
                    raise ValueError(f"Cycle detected in ExecutionPlan containing task '{task_id}' and '{dep}'")
                elif visited.get(dep, 0) == 0:
                    dfs(dep)
            visited[task_id] = 2  # visited
            
        for t in self.tasks:
            if visited.get(t.task_id, 0) == 0:
                dfs(t.task_id)
                
        return self


class ClarificationRequest(BaseModel):
    question: str = Field(
        ...,
        description="A question asking the user for clarification because the query is too ambiguous."
    )


class ReasoningStep(BaseModel):
    thought: str = Field(
        ...,
        description="A thinking step where the planner reasons about the problem, file structures, or design decisions."
    )


# --- TYPED STATES FOR BURR ---

class MasterState(BaseModel):
    messages: List[Dict[str, Any]] = Field(default_factory=list)
    summarised_messages: List[Dict[str, Any]] = Field(default_factory=list)
    execution_plan: Dict[str, Any] | None = None
    task_results: Dict[str, Any] = Field(default_factory=dict)
    clarification_question: str | None = None
    response: str | None = None
    status: str = "init"


class SubOrchestratorState(BaseModel):
    agent_name: str
    sse_url: str
    system_prompt: str | None = None
    messages: List[Dict[str, Any]] = Field(default_factory=list)
    tools: List[Dict[str, Any]] = Field(default_factory=list)
    tool_calls: List[Dict[str, Any]] = Field(default_factory=list)
    loop_count: int = 0
    response_content: str | None = None
    status: str = "init"

