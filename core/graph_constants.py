from tools.registry import TOOL_DEFINITIONS

MAX_REASONING_STEPS = 24

MUTATING_TOOLS = {entry.name for entry in TOOL_DEFINITIONS if entry.mutating}
