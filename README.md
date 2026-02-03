pkill -f api_server.py; pkill -f mcp_server/server.py; pkill -f vllm.entrypoints.openai.api_server

pkill -f "python3 api_server.py" && pkill -f "python3 mcp_server/server.py"