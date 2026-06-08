import uvicorn
import sys
from pathlib import Path

model_dir = Path(__file__).parent      # /app/model  (внутри Docker)
project_root = model_dir.parent        # /app

# /app        — для 'import professions_vector_index', 'import repo', etc.
# /app/model  — для 'from shema import ...', 'from start_llm import ...', etc.
# (model/ использует plain-импорты без префикса пакета)
sys.path.insert(0, str(project_root))
sys.path.insert(0, str(model_dir))

if __name__ == "__main__":
    uvicorn.run("model.main:app", reload=False, loop="asyncio", port=8000, host="0.0.0.0")
