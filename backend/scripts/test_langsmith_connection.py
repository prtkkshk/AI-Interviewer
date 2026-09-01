"""Quick diagnostic script to verify LangSmith connectivity and send a test trace."""

import os
import sys
import time
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_DIR))

from app.config import get_settings

settings = get_settings()

print("=" * 60)
print("LangSmith Connectivity Test")
print("=" * 60)

api_key = os.getenv("LANGSMITH_API_KEY")
project = os.getenv("LANGSMITH_PROJECT", "ai-interviewer-v2")
tracing = os.getenv("LANGSMITH_TRACING") or os.getenv("LANGSMITH_TRACING_V2")

print(f"  LangGraph Enabled:   {settings.v2_langgraph_enabled}")
print(f"  Tracing Active:      {tracing}")
print(f"  Target Project:      {project}")
print(f"  API Key Configured:  {bool(api_key)}")

if not api_key:
    print("\n[ERROR] LANGSMITH_API_KEY is not set.")
    print("Please ensure your .env file or environment contains:")
    print("  LANGSMITH_TRACING=true")
    print("  LANGSMITH_API_KEY=lsv2_pt_...")
    print("  LANGSMITH_PROJECT=ai-interviewer")
    sys.exit(1)

try:
    from langsmith import Client, traceable

    client = Client()
    print("  LangSmith SDK:       Initialized OK")

    @traceable(name="initial_setup_ping", project_name=project)
    def ping_langsmith() -> str:
        return "Connection successful!"

    print("\nSending test trace to LangSmith...")
    result = ping_langsmith()
    time.sleep(2)

    print("\n[SUCCESS] Test trace sent successfully!")
    print(f"Open https://smith.langchain.com -> Projects -> '{project}'")

except Exception as err:
    print(f"\n[ERROR] Failed to send trace to LangSmith: {err}")
    sys.exit(1)
