import gradio as gr

from app.observability import initialize_observability
from app.workflow_orchestrator import WorkflowOrchestrator


initialize_observability()

orchestrator = WorkflowOrchestrator()

gr.ChatInterface(
    orchestrator.chat,
).launch()