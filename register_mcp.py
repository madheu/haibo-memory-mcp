"""Write haibo-memory MCP config to Hermes config.yaml (Desktop or CLI)."""
import os, sys, yaml
from pathlib import Path

_SCRIPT_DIR = Path(__file__).resolve().parent
HAIBO_SERVER = str(_SCRIPT_DIR / "haibo_memory_server.py")
HAIBO_STORAGE = str(_SCRIPT_DIR / "data" / "haibo_memory.json")

desktop_cfg = os.path.expandvars(
    "%LOCALAPPDATA%\\Hermes Agent CN Desktop\\data\\hermes-home\\config.yaml"
)
cli_cfg = os.path.expanduser("~/.hermes/config.yaml")

# Try Desktop CN config first, then CLI config as fallback
if os.path.exists(desktop_cfg):
    with open(desktop_cfg, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f) or {}
    print(f"Loaded Desktop CN config: {desktop_cfg}")
elif os.path.exists(cli_cfg):
    with open(cli_cfg, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f) or {}
    print(f"Loaded CLI config as base: {cli_cfg}")
else:
    config = {}
    print("No existing config, starting fresh")

if "mcp_servers" not in config:
    config["mcp_servers"] = {}

haibo_server = "E:\\intentCloud\\IntCog-R-repo\\IntCog-R\\mcp\\haibo_memory_server.py"
haibo_storage = "E:\\intentCloud\\IntCog-R-repo\\IntCog-R\\data\\haibo_memory.json"

config["mcp_servers"]["haibo-memory"] = {
    "command": sys.executable,
    "args": [haibo_server],
    "env": {
        "HAIBO_MEMORY_PATH": haibo_storage,
        "HAIBO_TIME_DECAY": "0.01",
        "HAIBO_EMOTIONAL_BOOST": "0.1",
    },
    "timeout": 30,
}

os.makedirs(os.path.dirname(desktop_cfg), exist_ok=True)
with open(desktop_cfg, "w", encoding="utf-8") as f:
    yaml.dump(config, f, default_flow_style=False, allow_unicode=True)

print(f"Written to: {desktop_cfg}")
print(f"haibo-memory registered ({len(config['mcp_servers'])} total MCP servers)")
for name in config.get("mcp_servers", {}):
    print(f"  - {name}")
